import os
import random

from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

from .utils import load_image


class TIPDataset(Dataset):
    def __init__(self, args, train):
        self.root = args.TRAIN_DATASET if train else args.TEST_DATASET
        self.max_shift = 6 if train else 0
        self.names = sorted(
            name[:-len('_source.png')]
            for name in os.listdir(os.path.join(self.root, 'source')) if name.endswith('_source.png')
        )

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        label = load_image(os.path.join(self.root, 'target', f'{name}_target.png'))
        moire = load_image(os.path.join(self.root, 'source', f'{name}_source.png'))

        w, h = label.size
        dx = random.randint(-self.max_shift, self.max_shift)
        dy = random.randint(-self.max_shift, self.max_shift)
        box = (int(w / 6) + dx, int(h / 6) + dy, int(w * 5 / 6) + dx, int(h * 5 / 6) + dy)
        moire, label = (
            to_tensor(image.crop(box).resize((256, 256), Image.BILINEAR)) for image in (moire, label)
        )
        return {'in_img': moire, 'label': label, 'name': name}
