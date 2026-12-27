import lpips
import torch
import torch.nn as nn
import torch.nn.functional as F

from .matlab_ssim import MATLABSSIM


def psnr(x, y, peak):
    return 10 * torch.log10(peak ** 2 / torch.mean((x - y) ** 2)).item()


class FastSSIM(nn.Module):
    def __init__(self, window_size=11, sigma=1.5):
        super().__init__()
        offsets = torch.arange(window_size) - window_size // 2
        kernel = torch.exp(-offsets ** 2 / (2 * sigma ** 2))
        kernel = kernel / kernel.sum()
        self.register_buffer('window', torch.outer(kernel, kernel).repeat(3, 1, 1, 1))

    def smooth(self, x):
        return F.conv2d(x, self.window, groups=3)

    def forward(self, x, y):
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        mu_x, mu_y = self.smooth(x), self.smooth(y)
        var_x = self.smooth(x * x) - mu_x ** 2
        var_y = self.smooth(y * y) - mu_y ** 2
        cov = self.smooth(x * y) - mu_x * mu_y
        ssim_map = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2))
        return ssim_map.mean().item()


class Metrics(nn.Module):
    def __init__(self, data_type):
        super().__init__()
        self.quantize = data_type == 'TIP'
        self.ssim = MATLABSSIM() if self.quantize else FastSSIM()
        self.lpips = lpips.LPIPS(net='alex', verbose=False)

    def forward(self, output, label):
        output, label = output.clamp(0, 1), label.clamp(0, 1)
        scores = {'LPIPS': self.lpips(output, label, normalize=True).item()}
        if self.quantize:
            x, y = ((image[0] * 255).round().double() for image in (output, label))
            scores.update(PSNR=psnr(x, y, 255), SSIM=self.ssim(x, y))
        else:
            scores.update(PSNR=psnr(output, label, 1), SSIM=self.ssim(output, label))
        return scores
