"""guided filter 的单测（不需要 GPU / 真实数据）。"""

from __future__ import annotations

import unittest

import numpy as np

from s2d.postprocess import guided_filter


class TestGuidedFilter(unittest.TestCase):
    def test_constant_source_is_preserved(self):
        guide = np.full((20, 20), 0.5, dtype=np.float32)
        src = np.full((20, 20), 2.0, dtype=np.float32)
        out = guided_filter(guide, src, radius=4, eps=1e-3)
        self.assertTrue(np.allclose(out, 2.0, atol=1e-5))

    def test_step_guide_preserves_flat_regions(self):
        guide = np.zeros((20, 20), dtype=np.float32)
        guide[:, 10:] = 1.0
        src = np.zeros((20, 20), dtype=np.float32)
        src[:, 10:] = 3.0
        out = guided_filter(guide, src, radius=2, eps=1e-4)
        self.assertAlmostEqual(float(out[5, 2]), 0.0, places=4)
        self.assertAlmostEqual(float(out[5, 17]), 3.0, places=4)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            guided_filter(np.zeros((4, 4), dtype=np.float32),
                          np.zeros((5, 4), dtype=np.float32))

    def test_invalid_radius_raises(self):
        with self.assertRaises(ValueError):
            guided_filter(np.zeros((4, 4), dtype=np.float32),
                          np.zeros((4, 4), dtype=np.float32), radius=0)


if __name__ == "__main__":
    unittest.main()
