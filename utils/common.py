import random

import numpy as np
import torch

PAD_COLOR = (0.3827, 0.4141, 0.3912)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pad_image(x, multiple=128):
    b, c, h, w = x.shape
    pad_h, pad_w = -h % multiple, -w % multiple
    top, left = pad_h // 2, pad_w // 2
    padded = x.new_tensor(PAD_COLOR).view(1, c, 1, 1).repeat(b, 1, h + pad_h, w + pad_w)
    padded[:, :, top:top + h, left:left + w] = x
    return padded, top, left
