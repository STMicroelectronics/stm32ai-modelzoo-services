# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/

import torch
import torch.nn as nn
import torch.nn.functional as F


class DScaleNorm(nn.Module):
    """Reduction-free norm for BCHW tensors: per-channel affine with a learned, gated dynamic scale."""

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.alpha = nn.Parameter(torch.zeros(1))  # ReZero-style
        self.gate = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=False),
        )
        nn.init.zeros_(self.gate[-1].weight)

    def forward(self, x):
        g = torch.tanh(self.gate(x))
        return x * (1.0 + self.alpha * g) * self.weight + self.bias

    def gate_is_dead(self):
        """True when the dynamic scale is exactly 1, i.e. the norm is a plain per-channel affine."""
        return bool((self.alpha == 0).all()) or bool((self.gate[-1].weight == 0).all())


def _channel_sum(v):
    # Pairwise Slice/Add: unlike MatMul/ReduceSum, torch's ONNX export constant-folds it into the conv bias.
    while v.shape[-1] > 1:
        h = v.shape[-1] // 2
        v = torch.cat([v[..., :h] + v[..., h:2 * h], v[..., 2 * h:]], dim=-1)
    return v[..., 0]


def _conv1x1(conv, x, affine=None):
    """conv(affine(x)); a dead-gate DScaleNorm `affine` is folded into the conv weights (exact)."""
    if affine is None:
        return conv(x)
    w = conv.weight * affine.weight
    b = conv.bias + _channel_sum(conv.weight[:, :, 0, 0] * affine.bias[:, :, 0, 0])
    return F.conv2d(x, w, b)


class CSAFast(nn.Module):
    """Convolutional self-attention substitute with a small learnable layer-scale."""

    def __init__(self, dim, reduction=2, init_scale=1e-2):
        super().__init__()
        hidden = dim // reduction
        self.theta = nn.Conv2d(dim, hidden, 1)
        self.phi = nn.Conv2d(dim, hidden, 1)
        self.g = nn.Conv2d(dim, hidden, 1)
        self.mix = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.Conv2d(hidden, hidden, 1),
        )
        self.out_proj = nn.Conv2d(hidden, dim, 1)
        self.layer_scale = nn.Parameter(init_scale * torch.ones(dim))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, affine=None):
        g = _conv1x1(self.g, x, affine)
        t = _conv1x1(self.theta, x, affine)
        p = _conv1x1(self.phi, x, affine)
        A = self.mix(torch.sigmoid(t) * p)
        y = self.out_proj(g + A)
        return y * self.layer_scale.view(1, -1, 1, 1)


class FFN(nn.Module):
    def __init__(self, dim, hidden_dim=None, drop=0.0, init_scale=1.0):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = dim * 4
        self.fc1 = nn.Conv2d(dim, hidden_dim, 1)
        self.act = nn.SiLU()
        self.fc2 = nn.Conv2d(hidden_dim, dim, 1)
        self.drop = nn.Dropout(drop)
        self.layer_scale = nn.Parameter(init_scale * torch.ones(dim))

        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x, affine=None):
        x = self.fc2(self.drop(self.act(_conv1x1(self.fc1, x, affine))))
        return x * self.layer_scale.view(1, -1, 1, 1)


class NAViTBlock(nn.Module):
    def __init__(self, dim, reduction=2, drop=0.0):
        super().__init__()
        self.norm1 = DScaleNorm(dim)
        self.attn = CSAFast(dim, reduction)
        self.norm2 = DScaleNorm(dim)
        self.ffn = FFN(dim, drop=drop)

    def forward(self, x):
        # Eval/export: a dead-gate norm is folded into the next convs (same output, no gate in the graph).
        if not self.training and self.norm1.gate_is_dead():
            x = x + self.attn(x, affine=self.norm1)
        else:
            x = x + self.attn(self.norm1(x))
        if not self.training and self.norm2.gate_is_dead():
            x = x + self.ffn(x, affine=self.norm2)
        else:
            x = x + self.ffn(self.norm2(x))
        return x


class PatchEmbed(nn.Module):
    def __init__(self, in_chans=3, embed_dim=96, patch_size=16):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x)


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim * 2, 3, stride=2, padding=1)

    def forward(self, x):
        return self.proj(x)


class NAViTStage(nn.Module):
    def __init__(self, in_dim, num_blocks=2, downsample=True):
        super().__init__()
        self.blocks = nn.Sequential(*[NAViTBlock(in_dim) for _ in range(num_blocks)])
        self.downsample = Downsample(in_dim) if downsample else nn.Identity()

    def forward(self, x):
        return self.downsample(self.blocks(x))


class STNAViT(nn.Module):
    """Hierarchical conv-only ViT (patch embed -> 4 stages of NAViTBlocks -> GAP -> linear head)."""

    def __init__(self, img_chans=3, patch_size=16, embed_dim=64, num_blocks=(2, 4, 6, 2), num_classes=1000):
        super().__init__()
        self.patch_embed = PatchEmbed(img_chans, embed_dim, patch_size=patch_size)

        # Stage i>0 runs its blocks at the previous width, then downsamples to dims[i].
        dims = [embed_dim, embed_dim * 2, embed_dim * 4, embed_dim * 8]
        self.stages = nn.ModuleList()
        in_dim = embed_dim
        for i, n in enumerate(num_blocks):
            self.stages.append(NAViTStage(in_dim, n, downsample=(i > 0)))
            in_dim = dims[i]

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(dims[-1], num_classes)

    def forward(self, x):
        x = self.patch_embed(x)
        for stage in self.stages:
            x = stage(x)
        x = torch.flatten(self.global_pool(x), 1)
        return self.head(x)
