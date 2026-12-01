"""深度后处理：RGB-guided filter。

E1 用：不重新训练，用 RGB 灰度图作为 guide，对模型输出的深度做
edge-preserving 平滑，观察边界 RMSE 是否下降、全局 RMSE 是否退化。
"""

from __future__ import annotations

import cv2
import numpy as np


def guided_filter(guide, src, radius=8, eps=1e-3):
    """单通道 guided filter（He et al.）。

    参数：
        guide:  H×W float32，取值建议在 [0,1]
        src:    H×W float32，待滤波的深度
        radius: 窗口半径，窗口大小 2r+1
        eps:    正则项，单位与 src² 相同

    返回：
        H×W float32，滤波后的深度。
    """
    guide = np.asarray(guide, dtype=np.float32)
    src = np.asarray(src, dtype=np.float32)
    if guide.shape != src.shape:
        raise ValueError("guide / src 形状必须一致")
    if radius < 1:
        raise ValueError("radius 必须 >= 1")

    ksize = (2 * int(radius) + 1, 2 * int(radius) + 1)
    box = lambda x: cv2.boxFilter(
        x, -1, ksize, normalize=True, borderType=cv2.BORDER_REFLECT)

    mean_i = box(guide)
    mean_p = box(src)
    corr_i = box(guide * guide)
    corr_ip = box(guide * src)

    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p

    a = cov_ip / (var_i + float(eps))
    b = mean_p - a * mean_i

    mean_a = box(a)
    mean_b = box(b)
    return mean_a * guide + mean_b
