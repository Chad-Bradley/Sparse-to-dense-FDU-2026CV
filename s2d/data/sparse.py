"""稀疏深度采样。"""

from __future__ import annotations

import numpy as np


class UniformSampling:
    """严格无放回抽取恰好 num_samples 个点（原有代码保持不变）"""
    name = "uniform"

    def __init__(self, num_samples=500, max_depth=np.inf):
        self.num_samples = int(num_samples)
        self.max_depth = float(max_depth)

    def __repr__(self):
        return "UniformSampling(n={}, max_depth={})".format(self.num_samples, self.max_depth)

    def __call__(self, depth):
        depth = np.asarray(depth)
        valid = depth > 0
        if np.isfinite(self.max_depth):
            valid &= depth <= self.max_depth

        idx = np.flatnonzero(valid)
        mask = np.zeros(depth.shape, dtype=bool)
        if idx.size == 0:
            return mask

        k = min(self.num_samples, idx.size)
        chosen = np.random.choice(idx, size=k, replace=False)
        mask.flat[chosen] = True
        return mask


class ProbabilisticSampling:
    """论文式 Bernoulli 采样：每个有效像素以 p = num_samples / n_valid 被选中。

    与 UniformSampling 的「严格恰好 N 点」不同，实际点数在期望
    num_samples 附近波动（标准差约 sqrt(m(1-p))），对应 Sparse-to-Dense
    论文/上游代码的在线随机采样方式。
    """
    name = "probabilistic"

    def __init__(self, num_samples=500, max_depth=np.inf):
        self.num_samples = int(num_samples)
        self.max_depth = float(max_depth)

    def __repr__(self):
        return "ProbabilisticSampling(n={}, max_depth={})".format(
            self.num_samples, self.max_depth)

    def __call__(self, depth):
        depth = np.asarray(depth)
        valid = depth > 0
        if np.isfinite(self.max_depth):
            valid &= depth <= self.max_depth

        mask = np.zeros(depth.shape, dtype=bool)
        idx = np.flatnonzero(valid)
        if idx.size == 0 or self.num_samples <= 0:
            return mask

        # 目标点数超过有效像素数时退化为全选。
        p = min(1.0, self.num_samples / float(idx.size))
        chosen = idx[np.random.random(idx.size) < p]
        mask.flat[chosen] = True
        return mask


class LuaProbabilisticSampling:
    """Lua 原版的 Bernoulli 采样：每个像素以 p = num_samples / (H*W) 被选中。

    有效像素只占全图约 70%，所以实际有效点数约为 0.7 * num_samples；
    这与 ``ProbabilisticSampling`` 的 p = num_samples / n_valid 不同。
    """
    name = "lua_probabilistic"

    def __init__(self, num_samples=500, max_depth=np.inf):
        self.num_samples = int(num_samples)
        self.max_depth = float(max_depth)

    def __repr__(self):
        return "LuaProbabilisticSampling(n={}, max_depth={})".format(
            self.num_samples, self.max_depth)

    def __call__(self, depth):
        depth = np.asarray(depth)
        valid = depth > 0
        if np.isfinite(self.max_depth):
            valid &= depth <= self.max_depth

        mask = np.zeros(depth.shape, dtype=bool)
        if self.num_samples <= 0:
            return mask

        # Lua: prob = N / (H * W)，而不是 N / n_valid
        p = min(1.0, self.num_samples / float(depth.size))
        if p <= 0:
            return mask
        return np.bitwise_and(valid, np.random.random(depth.shape) < p)


class DynamicUniformSampling:
    """动态随机数量采样：每次随机取 [min_samples, max_samples] 之间的点数。"""
    name = "dynamic_uniform"

    def __init__(self, min_samples=100, max_samples=1000, max_depth=np.inf):
        self.min_samples = int(min_samples)
        self.max_samples = int(max_samples)
        self.max_depth = float(max_depth)

    def __repr__(self):
        return "DynamicUniformSampling(min={}, max={})".format(self.min_samples, self.max_samples)

    def __call__(self, depth):
        depth = np.asarray(depth)
        valid = depth > 0
        if np.isfinite(self.max_depth):
            valid &= depth <= self.max_depth

        idx = np.flatnonzero(valid)
        mask = np.zeros(depth.shape, dtype=bool)
        if idx.size == 0:
            return mask

        k = np.random.randint(self.min_samples, self.max_samples)
        k = min(k, idx.size)
        
        chosen = np.random.choice(idx, size=k, replace=False)
        mask.flat[chosen] = True
        return mask


class GridSampling:
    """网格采样：每隔 step 个像素采一个点。

    注意：这个采样器**忽略 num_samples**。228×304、step=10 时共有
    23×31=713 个网格位置，其中深度 > 0 的位置才会被选中；实际有效点
    通常在 500 左右，但随每张图的有效比例变化，不是严格 500 点。
    它的空间分布是规则网格，和随机均匀采样不是同一个输入分布。
    """
    name = "grid"

    def __init__(self, step=10):
        self.step = step

    def __repr__(self):
        return "GridSampling(step={})".format(self.step)

    def __call__(self, depth):
        depth = np.asarray(depth)
        mask = np.zeros(depth.shape, dtype=bool)
        mask[::self.step, ::self.step] = depth[::self.step, ::self.step] > 0
        return mask