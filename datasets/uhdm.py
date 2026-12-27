import os
import random
from glob import glob

from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

from .utils import load_image


class UHDMDataset(Dataset):
    def __init__(self, args, train):
        root = args.TRAIN_DATASET if train else args.TEST_DATASET
        self.crop_size = args.CROP_SIZE if train else None
        self.label_paths = sorted(glob(os.path.join(root, '**', '*_gt.jpg'), recursive=True))

    def __len__(self):
        return len(self.label_paths)

    def __getitem__(self, index):
        label_path = self.label_paths[index]
        prefix = label_path[:-len('_gt.jpg')]
        label = load_image(label_path)
        moire = load_image(f'{prefix}_moire.jpg')

        if self.crop_size:
            w, h = label.size
            x = random.randint(0, w - self.crop_size)
            y = random.randint(0, h - self.crop_size)
            box = (x, y, x + self.crop_size, y + self.crop_size)
            moire, label = moire.crop(box), label.crop(box)
        return {'in_img': to_tensor(moire), 'label': to_tensor(label), 'name': os.path.basename(prefix)}
