import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import VGG16_Weights, vgg16


class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].eval().requires_grad_(False)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def extract(self, x):
        x = (x - self.mean) / self.std
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        return self.features(x)

    def forward(self, output, target):
        return F.l1_loss(self.extract(output), self.extract(target))


class MultiScaleVGGPerceptualLoss(nn.Module):
    def __init__(self, lam=1, lam_p=1):
        super().__init__()
        self.perceptual_loss = VGGPerceptualLoss()
        self.lam = lam
        self.lam_p = lam_p

    def forward(self, outputs, target):
        loss = 0
        for i, output in enumerate(outputs):
            scaled = F.interpolate(target, scale_factor=1 / 2 ** i, mode='bilinear', align_corners=False)
            loss = loss + self.lam_p * self.perceptual_loss(output, scaled) + self.lam * F.l1_loss(output, scaled)
        return loss
