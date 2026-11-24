"""稀疏采样器的合成数据测试（不需要 GPU / 真实数据）。"""

from __future__ import annotations

import unittest

import numpy as np

from s2d.data.sparse import LuaProbabilisticSampling, ProbabilisticSampling


def make_depth(h=100, w=100, zero_frac=0.2):
    depth = np.linspace(0.5, 10.0, h * w, dtype=np.float32).reshape(h, w)
    depth.flat[:int(h * w * zero_frac)] = 0
    return depth


class TestProbabilisticSampling(unittest.TestCase):
    def test_count_near_expected_and_only_valid(self):
        depth = make_depth()
        np.random.seed(0)
        mask = ProbabilisticSampling(num_samples=500)(depth)

        self.assertEqual(mask.shape, depth.shape)
        self.assertEqual(mask.dtype, bool)
        self.assertTrue(np.all(depth[mask] > 0))

        # 期望 500，标准差约 sqrt(500 * (1 - 500/8000)) ≈ 22
        count = int(mask.sum())
        self.assertGreater(count, 300)
        self.assertLess(count, 700)

    def test_zero_valid_pixels(self):
        mask = ProbabilisticSampling(500)(
            np.zeros((8, 8), dtype=np.float32))
        self.assertFalse(mask.any())

    def test_max_depth_filter(self):
        depth = np.full((10, 10), 2.0, dtype=np.float32)
        depth[0, 0] = 20.0
        np.random.seed(1)
        mask = ProbabilisticSampling(500, max_depth=10.0)(depth)
        self.assertFalse(mask[0, 0])
        self.assertTrue(np.all(depth[mask] <= 10.0))

    def test_more_samples_than_valid_selects_all(self):
        depth = np.ones((5, 5), dtype=np.float32)
        mask = ProbabilisticSampling(1000)(depth)
        self.assertTrue(mask.all())

    def test_deterministic_with_seed(self):
        depth = make_depth()
        np.random.seed(42)
        first = ProbabilisticSampling(500)(depth)
        np.random.seed(42)
        second = ProbabilisticSampling(500)(depth)
        self.assertTrue(np.array_equal(first, second))

    def test_lua_probabilistic_uses_full_image_denominator(self):
        # 80% 有效像素、p = 500 / 10000，期望选中 0.05 * 8000 = 400 个有效点
        depth = make_depth(zero_frac=0.2)
        np.random.seed(0)
        mask = LuaProbabilisticSampling(500)(depth)
        self.assertTrue(np.all(depth[mask] > 0))
        count = int(mask.sum())
        self.assertGreater(count, 300)
        self.assertLess(count, 500)


if __name__ == "__main__":
    unittest.main()
