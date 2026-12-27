import os

from torch.utils.data import DataLoader, DistributedSampler

from .tip import TIPDataset
from .uhdm import UHDMDataset

DATASETS = {'TIP': TIPDataset, 'UHDM': UHDMDataset}


def create_dataset(args, train):
    if args.DATA_TYPE not in DATASETS:
        raise ValueError(f'Unknown DATA_TYPE: {args.DATA_TYPE}. Available: {", ".join(DATASETS)}')
    dataset = DATASETS[args.DATA_TYPE](args, train)
    distributed = train and int(os.environ.get('WORLD_SIZE', 1)) > 1
    sampler = DistributedSampler(dataset, shuffle=True, drop_last=True) if distributed else None
    return DataLoader(
        dataset,
        batch_size=args.BATCH_SIZE if train else 1,
        shuffle=train and sampler is None,
        sampler=sampler,
        drop_last=train,
        num_workers=args.WORKER,
        pin_memory=True,
    )
