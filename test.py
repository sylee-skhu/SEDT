import os
import time
from collections import defaultdict

import torch
from torchvision.utils import save_image
from tqdm import tqdm

from config.config import get_config
from datasets import create_dataset
from models import create_model
from utils.common import pad_image
from utils.metric import Metrics
from utils.runner import load_weights

WARMUP = 5


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.no_grad()
def main():
    args = get_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    image_dir = os.path.join(args.SAVE_PREFIX, args.EXP_NAME, 'test_result')

    loader = create_dataset(args, train=False)
    model = create_model(args).to(device).eval()
    load_weights(args.CHECKPOINT, model)
    metrics = Metrics(args.DATA_TYPE).to(device).eval()

    totals = defaultdict(float)
    times = []
    bar = tqdm(loader)
    for count, batch in enumerate(bar, start=1):
        moire, label = batch['in_img'].to(device), batch['label'].to(device)
        height, width = moire.shape[-2:]
        padded, top, left = pad_image(moire)

        synchronize(device)
        start = time.perf_counter()
        output = model(padded)[0]
        synchronize(device)
        times.append(time.perf_counter() - start)
        output = output[:, :, top:top + height, left:left + width]

        for name, value in metrics(output, label).items():
            totals[name] += value
        bar.set_description(' | '.join(f'{name} {total / count:.4f}' for name, total in totals.items()))

        if args.SAVE_IMG:
            os.makedirs(image_dir, exist_ok=True)
            for suffix, image in (('in', moire), ('out', output), ('gt', label)):
                save_image(image, os.path.join(image_dir, f"{batch['name'][0]}_{suffix}.png"))

    print(' | '.join(f'{name} {total / len(loader):.4f}' for name, total in totals.items()))
    times = times[WARMUP:] or times
    print(f'Time {sum(times) / len(times):.4f} s/image')


if __name__ == '__main__':
    main()
