import os

import torch
import torch.distributed as dist


def init_ddp():
    dist.init_process_group('nccl')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    return device, dist.get_rank()


def save_checkpoint(directory, epoch, iters, save_every, model, optimizer, scheduler, scaler):
    state = {
        'epoch': epoch,
        'iters': iters,
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'scaler': scaler.state_dict(),
    }
    torch.save(state, os.path.join(directory, 'checkpoint_latest.tar'))
    if epoch % save_every == 0:
        torch.save(state, os.path.join(directory, f'checkpoint_{epoch:06d}.tar'))


def resume_checkpoint(path, model, optimizer, scheduler, scaler):
    state = torch.load(path, map_location='cpu')
    model.load_state_dict(state['state_dict'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    scaler.load_state_dict(state['scaler'])
    return state['epoch'], state['iters']


def load_weights(path, model):
    model.load_state_dict(torch.load(path, map_location='cpu')['state_dict'])
