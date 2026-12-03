"""E3a edge residual head 单测（需要 torch，不需要 GPU/真实数据）。"""

from __future__ import annotations

import unittest

import torch

from s2d.models.edge_head import EdgeAwareResidualHead


class TestEdgeHead(unittest.TestCase):
    def test_zero_init_is_identity(self):
        head = EdgeAwareResidualHead(hidden_channels=8)
        rgb = torch.rand(2, 3, 16, 20)
        coarse = torch.rand(2, 1, 16, 20)
        out = head(rgb, coarse)
        self.assertEqual(out.shape, coarse.shape)
        self.assertTrue(torch.allclose(out, coarse, atol=1e-6))

    def test_nonzero_bias_changes_output(self):
        head = EdgeAwareResidualHead(hidden_channels=8)
        with torch.no_grad():
            head.head[-1].bias.fill_(0.5)
        rgb = torch.rand(1, 3, 8, 8)
        coarse = torch.zeros(1, 1, 8, 8)
        out = head(rgb, coarse)
        self.assertGreater(float(out.abs().mean()), 0.0)


if __name__ == "__main__":
    unittest.main()
