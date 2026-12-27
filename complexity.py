import math

import torch
from fvcore.nn import FlopCountAnalysis
from fvcore.nn.jit_handles import get_shape

from config.config import get_config
from models import create_model


def fft2_macs(inputs, outputs):
    *batch, h, w = get_shape(inputs[0])
    return math.prod(batch) * 2.5 * h * w * math.log2(h * w)


def main():
    model = create_model(get_config()).eval()
    analysis = FlopCountAnalysis(model, torch.zeros(1, 3, 256, 256))
    analysis.set_op_handle(**{'aten::fft_fft2': fft2_macs, 'aten::fft_ifft2': fft2_macs})
    analysis.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
    print(f'Params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M')
    print(f'MACs {analysis.total() / 1e9:.1f} G (256x256 input)')


if __name__ == '__main__':
    main()
