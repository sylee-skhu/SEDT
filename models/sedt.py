import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.layers import DropPath, trunc_normal_


def window_partition(x, win_size):
    return rearrange(x, 'b (h p) (w q) c -> (b h w) (p q) c', p=win_size, q=win_size)


def window_reverse(windows, win_size, size):
    h, w = size[0] // win_size, size[1] // win_size
    return rearrange(windows, '(b h w) (p q) c -> b (h p w q) c', h=h, w=w, p=win_size, q=win_size)


def shifted_window_regions(size, win_size, shift_size, device):
    regions = torch.zeros(1, *size, 1, device=device)
    spans = (slice(0, -win_size), slice(-win_size, -shift_size), slice(-shift_size, None))
    for i, rows in enumerate(spans):
        for j, cols in enumerate(spans):
            regions[:, rows, cols] = 3 * i + j
    return window_partition(regions, win_size).squeeze(-1)


class FrequencyDomainModulator(nn.Module):
    def __init__(self, dim, win_size, use_fft=True):
        super().__init__()
        self.win_size = win_size
        self.use_fft = use_fft

        self.alpha_real = nn.Parameter(torch.zeros(dim))
        self.alpha_imag = nn.Parameter(torch.zeros(dim))

        self.thr_low = nn.Parameter(torch.full((dim,), 0.2))
        self.thr_high = nn.Parameter(torch.full((dim,), 0.6))
        self.temp = nn.Parameter(torch.full((dim,), 8.0))
        self.alpha_low = nn.Parameter(torch.zeros(dim))
        self.alpha_mid = nn.Parameter(torch.zeros(dim))
        self.alpha_high = nn.Parameter(torch.zeros(dim))

        freq = 2 * torch.fft.fftfreq(win_size)
        radius = torch.sqrt(freq[:, None] ** 2 + freq[None, :] ** 2)
        self.register_buffer('radius', radius, persistent=False)

        self.freq_conv = nn.Conv2d(2 * dim, 2 * dim, 1)
        self.freq_act = nn.GELU()
        self.spatial_conv = nn.Conv2d(dim, dim, 1)
        self.norm = nn.LayerNorm(dim)

    def band_gain(self):
        thr_low, thr_high, temp, alpha_low, alpha_mid, alpha_high = (
            p.view(-1, 1, 1) for p in
            (self.thr_low, self.thr_high, self.temp, self.alpha_low, self.alpha_mid, self.alpha_high)
        )
        low = torch.sigmoid(temp * (thr_low - self.radius))
        high = torch.sigmoid(temp * (self.radius - thr_high))
        mid = (1 - low) * (1 - high)
        return 1 + alpha_low * low + alpha_mid * mid + alpha_high * high

    def forward(self, x):
        dtype = x.dtype
        with torch.cuda.amp.autocast(enabled=False):
            x = rearrange(x.float(), 'b (h w) c -> b c h w', h=self.win_size)
            if self.use_fft:
                spectrum = torch.fft.fft2(x, norm='ortho')
                real, imag = spectrum.real, spectrum.imag
            else:
                real, imag = x, torch.zeros_like(x)

            band_gain = self.band_gain()
            real = real * (1 + self.alpha_real.view(-1, 1, 1)) * band_gain
            imag = imag * (1 + self.alpha_imag.view(-1, 1, 1)) * band_gain
            real, imag = self.freq_act(self.freq_conv(torch.cat([real, imag], dim=1))).chunk(2, dim=1)

            if self.use_fft:
                x = torch.fft.ifft2(torch.complex(real, imag), norm='ortho').real
            else:
                x = real

            x = x * torch.sigmoid(self.spatial_conv(x))
            x = self.norm(rearrange(x, 'b c h w -> b (h w) c'))
        return x.to(dtype)


class LinearProjection(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.to_q = nn.Linear(dim, dim)
        self.to_kv = nn.Linear(dim, 2 * dim)

    def forward(self, x):
        q = rearrange(self.to_q(x), 'b n (h d) -> b h n d', h=self.num_heads)
        k, v = rearrange(self.to_kv(x), 'b n (k h d) -> k b h n d', k=2, h=self.num_heads)
        return q, k, v


class WindowAttention(nn.Module):
    def __init__(self, dim, win_size, num_heads):
        super().__init__()
        self.scale = (dim // num_heads) ** -0.5
        self.relative_position_bias_table = nn.Parameter(torch.zeros((2 * win_size - 1) ** 2, num_heads))
        trunc_normal_(self.relative_position_bias_table, std=0.02)

        axis = torch.arange(win_size)
        coords = torch.stack(torch.meshgrid(axis, axis, indexing='ij')).flatten(1)
        offsets = coords[:, :, None] - coords[:, None, :] + win_size - 1
        self.register_buffer('relative_position_index', offsets[0] * (2 * win_size - 1) + offsets[1])

        self.qkv = LinearProjection(dim, num_heads)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, regions=None):
        q, k, v = self.qkv(x)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn + self.relative_position_bias_table[self.relative_position_index].permute(2, 0, 1)
        if regions is not None:
            mask = -100.0 * (regions[:, None, :] != regions[:, :, None])
            attn = attn + mask.unsqueeze(1)
        x = attn.softmax(dim=-1) @ v
        return self.proj(rearrange(x, 'b h n d -> b n (h d)'))


class LeFF(nn.Module):
    def __init__(self, dim, hidden_dim, chunk_rows=0):
        super().__init__()
        self.linear1 = nn.Sequential(nn.Linear(dim, hidden_dim), nn.GELU())
        self.dwconv = nn.Sequential(nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim), nn.GELU())
        self.linear2 = nn.Sequential(nn.Linear(hidden_dim, dim))
        self.chunk_rows = chunk_rows

    def transform(self, x):
        x = rearrange(self.linear1(x), 'b h w c -> b c h w')
        x = rearrange(self.dwconv(x), 'b c h w -> b h w c')
        return self.linear2(x)

    def forward(self, x, size):
        height, width = size
        x = rearrange(x, 'b (h w) c -> b h w c', h=height)
        if self.training or not self.chunk_rows:
            out = self.transform(x)
        else:
            out = torch.empty_like(x)
            for top in range(0, height, self.chunk_rows):
                bottom = min(top + self.chunk_rows, height)
                first, last = max(top - 1, 0), min(bottom + 1, height)
                out[:, top:bottom] = self.transform(x[:, first:last])[:, top - first:bottom - first]
        return rearrange(out, 'b h w c -> b (h w) c')


class SEDTBlock(nn.Module):
    def __init__(self, dim, num_heads, win_size, shift_size, mlp_ratio, drop_path,
                 use_fdm, use_fft, chunk_rows, chunk_windows):
        super().__init__()
        self.win_size = win_size
        self.shift_size = shift_size
        self.chunk_windows = chunk_windows

        self.modulator = nn.Embedding(win_size * win_size, dim)
        self.freq_modulator = FrequencyDomainModulator(dim, win_size, use_fft) if use_fdm else None
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, win_size, num_heads)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = LeFF(dim, int(dim * mlp_ratio), chunk_rows)

    def attend(self, windows, regions=None):
        windows = windows + self.modulator.weight
        if self.freq_modulator is not None:
            windows = windows + self.freq_modulator(windows)
        return self.attn(windows, regions)

    def window_branch(self, x, size):
        x = rearrange(self.norm1(x), 'b (h w) c -> b h w c', h=size[0])
        regions = None
        if self.shift_size:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            regions = shifted_window_regions(size, self.win_size, self.shift_size, x.device).repeat(x.shape[0], 1)
        windows = window_partition(x, self.win_size)

        if self.training or not self.chunk_windows:
            out = self.attend(windows, regions)
        else:
            out = torch.empty_like(windows)
            for start in range(0, windows.shape[0], self.chunk_windows):
                part = slice(start, start + self.chunk_windows)
                out[part] = self.attend(windows[part], None if regions is None else regions[part])

        x = window_reverse(out, self.win_size, size)
        if self.shift_size:
            x = rearrange(x, 'b (h w) c -> b h w c', h=size[0])
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
            x = rearrange(x, 'b h w c -> b (h w) c')
        return x

    def forward(self, x, size):
        x = x + self.drop_path(self.window_branch(x, size))
        return x + self.drop_path(self.mlp(self.norm2(x), size))


class Stage(nn.Module):
    def __init__(self, dim, num_heads, win_size, mlp_ratio, drop_paths, **block_kwargs):
        super().__init__()
        self.blocks = nn.ModuleList([
            SEDTBlock(dim, num_heads, win_size, (i % 2) * (win_size // 2), mlp_ratio, drop_path, **block_kwargs)
            for i, drop_path in enumerate(drop_paths)
        ])

    def forward(self, x, size):
        for block in self.blocks:
            x = block(x, size)
        return x


class InputProj(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.LeakyReLU(inplace=True))

    def forward(self, x):
        return rearrange(self.proj(x), 'b c h w -> b (h w) c')


class OutputProj(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, 3, padding=1)

    def forward(self, x, size):
        return self.proj(rearrange(x, 'b (h w) c -> b c h w', h=size[0]))


class Downsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1)

    def forward(self, x, size):
        x = self.conv(rearrange(x, 'b (h w) c -> b c h w', h=size[0]))
        return rearrange(x, 'b c h w -> b (h w) c')


class Upsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)

    def forward(self, x, size):
        x = self.deconv(rearrange(x, 'b (h w) c -> b c h w', h=size[0]))
        return rearrange(x, 'b c h w -> b (h w) c')


class SEDT(nn.Module):
    def __init__(self, embed_dim=32, depths=(2, 2, 2, 2, 2, 2, 2, 2, 2), num_heads=(1, 2, 4, 8, 16, 16, 8, 4, 2),
                 win_size=8, mlp_ratio=4, drop_path_rate=0.1, use_fdm=True, use_fft=True,
                 infer_chunk_rows=0, infer_chunk_windows=0):
        super().__init__()
        encoder_rates = torch.linspace(0, drop_path_rate, sum(depths[:4])).tolist()
        rates = encoder_rates + [drop_path_rate] * depths[4] + encoder_rates[::-1]

        def stage(index, dim):
            start = sum(depths[:index])
            return Stage(dim, num_heads[index], win_size, mlp_ratio, rates[start:start + depths[index]],
                         use_fdm=use_fdm, use_fft=use_fft,
                         chunk_rows=infer_chunk_rows, chunk_windows=infer_chunk_windows)

        self.input_proj = InputProj(3, embed_dim)
        self.output_proj = OutputProj(embed_dim * 2, 3)
        self.output_proj_half = OutputProj(embed_dim * 4, 3)
        self.output_proj_quarter = OutputProj(embed_dim * 8, 3)

        self.encoderlayer_0 = stage(0, embed_dim)
        self.dowsample_0 = Downsample(embed_dim, embed_dim * 2)
        self.encoderlayer_1 = stage(1, embed_dim * 2)
        self.dowsample_1 = Downsample(embed_dim * 2, embed_dim * 4)
        self.encoderlayer_2 = stage(2, embed_dim * 4)
        self.dowsample_2 = Downsample(embed_dim * 4, embed_dim * 8)
        self.encoderlayer_3 = stage(3, embed_dim * 8)
        self.dowsample_3 = Downsample(embed_dim * 8, embed_dim * 16)

        self.conv = stage(4, embed_dim * 16)

        self.upsample_0 = Upsample(embed_dim * 16, embed_dim * 8)
        self.decoderlayer_0 = stage(5, embed_dim * 16)
        self.upsample_1 = Upsample(embed_dim * 16, embed_dim * 4)
        self.decoderlayer_1 = stage(6, embed_dim * 8)
        self.upsample_2 = Upsample(embed_dim * 8, embed_dim * 2)
        self.decoderlayer_2 = stage(7, embed_dim * 4)
        self.upsample_3 = Upsample(embed_dim * 4, embed_dim)
        self.decoderlayer_3 = stage(8, embed_dim * 2)

        self.apply(self.init_weights)

    @staticmethod
    def init_weights(module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            nn.init.zeros_(module.bias)

    def forward(self, x):
        height, width = x.shape[-2:]
        s0, s1, s2, s3, s4 = [(height >> i, width >> i) for i in range(5)]

        enc0 = self.encoderlayer_0(self.input_proj(x), s0)
        enc1 = self.encoderlayer_1(self.dowsample_0(enc0, s0), s1)
        enc2 = self.encoderlayer_2(self.dowsample_1(enc1, s1), s2)
        enc3 = self.encoderlayer_3(self.dowsample_2(enc2, s2), s3)

        bottleneck = self.conv(self.dowsample_3(enc3, s3), s4)

        dec3 = self.decoderlayer_0(torch.cat([self.upsample_0(bottleneck, s4), enc3], dim=-1), s3)
        dec2 = self.decoderlayer_1(torch.cat([self.upsample_1(dec3, s3), enc2], dim=-1), s2)
        dec1 = self.decoderlayer_2(torch.cat([self.upsample_2(dec2, s2), enc1], dim=-1), s1)
        dec0 = self.decoderlayer_3(torch.cat([self.upsample_3(dec1, s1), enc0], dim=-1), s0)

        half = F.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False)
        quarter = F.interpolate(x, scale_factor=0.25, mode='bilinear', align_corners=False)
        return (
            x + self.output_proj(dec0, s0),
            half + self.output_proj_half(dec1, s1),
            quarter + self.output_proj_quarter(dec2, s2),
        )
