import contextlib
import os

import torch
import torch.distributed as dist
from tensorboardX import SummaryWriter
from torch.nn.parallel import DistributedDataParallel
from torchvision.utils import save_image
from tqdm import tqdm

from config.config import get_config
from datasets import create_dataset
from losses import create_loss
from models import create_model
from utils.common import set_seed
from utils.runner import init_ddp, resume_checkpoint, save_checkpoint


def train_epoch(args, epoch, iters, loader, model, loss_fn, optimizer, scaler, device, rank, visual_dir):
    model.train()
    total = 0
    lr = optimizer.param_groups[0]['lr']
    bar = tqdm(loader, disable=rank != 0)
    for step, batch in enumerate(bar, start=1):
        moire = batch['in_img'].to(device, non_blocking=True)
        label = batch['label'].to(device, non_blocking=True)
        update = step % args.ACCUM_STEPS == 0 or step == len(loader)

        with contextlib.nullcontext() if update else model.no_sync():
            with torch.cuda.amp.autocast(enabled=args.AMP):
                outputs = model(moire)
                loss = loss_fn(outputs, label)
            scaler.scale(loss / args.ACCUM_STEPS).backward()
        if update:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        iters += 1
        total += loss.item()
        bar.set_description(f'Epoch {epoch} | lr {lr:.7f} | loss {total / step:.5f}')
        if rank == 0 and iters % args.SAVE_ITER == 0:
            visual = torch.cat([moire, outputs[0].detach(), label], dim=3)
            save_image(visual, os.path.join(visual_dir, f'{iters:08d}.jpg'))
    return iters, lr, total / len(loader)


def main():
    args = get_config()
    device, rank = init_ddp()
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(args.SEED)

    log_dir, checkpoint_dir, visual_dir = (
        os.path.join(args.SAVE_PREFIX, args.EXP_NAME, name) for name in ('logs', 'net_checkpoints', 'train_visual')
    )
    if rank == 0:
        for directory in (log_dir, checkpoint_dir, visual_dir):
            os.makedirs(directory, exist_ok=True)
    writer = SummaryWriter(log_dir) if rank == 0 else None

    loader = create_dataset(args, train=True)
    model = create_model(args).to(device)
    loss_fn = create_loss(args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.BASE_LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=args.T_0, T_mult=args.T_MULT, eta_min=args.ETA_MIN)
    scaler = torch.cuda.amp.GradScaler(enabled=args.AMP)

    epoch, iters = 0, 0
    if args.RESUME:
        epoch, iters = resume_checkpoint(args.RESUME, model, optimizer, scheduler, scaler)
    ddp_model = DistributedDataParallel(model, device_ids=[device.index])

    for epoch in range(epoch + 1, args.EPOCHS + 1):
        if hasattr(loader.sampler, 'set_epoch'):
            loader.sampler.set_epoch(epoch)
        iters, lr, loss = train_epoch(
            args, epoch, iters, loader, ddp_model, loss_fn, optimizer, scaler, device, rank, visual_dir)
        scheduler.step()
        if rank == 0:
            writer.add_scalar('Train/avg_loss', loss, epoch)
            writer.add_scalar('Train/learning_rate', lr, epoch)
            save_checkpoint(checkpoint_dir, epoch, iters, args.SAVE_EVERY, model, optimizer, scheduler, scaler)

    if rank == 0:
        writer.close()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
