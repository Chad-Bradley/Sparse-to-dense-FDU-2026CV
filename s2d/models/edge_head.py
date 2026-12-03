"""E3a：全分辨率边缘感知残差头。

输入：
    RGB       B×3×H×W（模型输入，ImageNet 归一化）
    coarse    B×1×H×W（现有 bilinear 输出）

输出：
    coarse + residual

残差头最后一层零初始化，因此加载旧 checkpoint 后初始输出严格等于 coarse，
不会在 fine-tune 起点破坏已有结果。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sobel_gray(rgb):
    """RGB -> 灰度 -> Sobel 梯度幅值，B×1×H×W。"""
    gray = (0.2989 * rgb[:, 0:1] + 0.5870 * rgb[:, 1:2]
            + 0.1140 * rgb[:, 2:3])
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0],
         [-2.0, 0.0, 2.0],
         [-1.0, 0.0, 1.0]],
        dtype=rgb.dtype, device=rgb.device,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0],
         [0.0, 0.0, 0.0],
         [1.0, 2.0, 1.0]],
        dtype=rgb.dtype, device=rgb.device,
    ).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


class EdgeAwareResidualHead(nn.Module):
    """RGB + coarse + Sobel(RGB) -> full-resolution residual。"""

    def __init__(self, hidden_channels=16):
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        if self.hidden_channels < 1:
            raise ValueError("hidden_channels must be positive")
        self.head = nn.Sequential(
            nn.Conv2d(3 + 1 + 1, self.hidden_channels, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.hidden_channels, 1, 3, padding=1, bias=True),
        )
        # 零初始化最后一层：初始 residual = 0，输出严格等于 coarse。
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, rgb, coarse):
        edge = _sobel_gray(rgb)
        residual = self.head(torch.cat([rgb, coarse, edge], dim=1))
        return coarse + residual
