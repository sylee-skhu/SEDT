import torch
import torch.nn as nn


class MATLABSSIM(nn.Module):
    def __init__(self):
        super().__init__()
        offsets = torch.arange(11, dtype=torch.float64) - 5
        kernel = torch.exp(-offsets ** 2 / (2 * 1.5 ** 2))
        kernel = kernel / kernel.sum()
        kernel = torch.einsum('i,j,k->ijk', kernel, kernel, kernel)
        self.filter = nn.Conv3d(1, 1, 11, padding=5, padding_mode='replicate', bias=False, dtype=torch.float64)
        self.filter.weight = nn.Parameter(kernel[None, None], requires_grad=False)

    def forward(self, x, y):
        x, y = (image.permute(1, 2, 0)[None, None].double() for image in (x, y))
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

        mu_x, mu_y = self.filter(x), self.filter(y)
        var_x = self.filter(x ** 2) - mu_x ** 2
        var_y = self.filter(y ** 2) - mu_y ** 2
        cov = self.filter(x * y) - mu_x * mu_y

        ssim_map = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2))
        return ssim_map.mean().item()
