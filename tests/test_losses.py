"""损失函数单元测试（不需要 GPU / 真实数据）。"""

from __future__ import annotations

import unittest

import torch

from s2d.losses import (MaskedBoundaryLoss, MaskedL1Loss, MaskedLogLoss,
                        MaskedMSELoss, MaskedRobustBoundaryLoss,
                        MaskedScaleInvariantLoss, build_criterion)


class TestMaskedLosses(unittest.TestCase):
    def setUp(self):
        # 有效像素：左上 (1) 和右下 (3)；另外两个位置 target=0，应被忽略
        self.target = torch.tensor([[[[1.0, 0.0],
                                      [0.0, 3.0]]]])
        # 有效像素上的 diff：+1 和 -2
        self.pred_a = torch.tensor([[[[2.0, 100.0],
                                      [100.0, 1.0]]]])
        # 无效像素处换一组完全不同的值
        self.pred_b = torch.tensor([[[[2.0, -100.0],
                                      [50.0, 1.0]]]])

    def test_invalid_pixels_ignored(self):
        l1 = MaskedL1Loss()
        mse = MaskedMSELoss()
        self.assertTrue(torch.allclose(l1(self.pred_a, self.target),
                                       l1(self.pred_b, self.target)))
        self.assertTrue(torch.allclose(mse(self.pred_a, self.target),
                                       mse(self.pred_b, self.target)))

    def test_l1_value(self):
        # (|1| + |-2|) / 2 = 1.5
        loss = MaskedL1Loss()(self.pred_a, self.target)
        self.assertAlmostEqual(float(loss), 1.5, places=6)

    def test_mse_value(self):
        # (1^2 + 2^2) / 2 = 2.5
        loss = MaskedMSELoss()(self.pred_a, self.target)
        self.assertAlmostEqual(float(loss), 2.5, places=6)

    def test_perfect_prediction(self):
        self.assertAlmostEqual(
            float(MaskedL1Loss()(self.target, self.target)), 0.0, places=6)
        self.assertAlmostEqual(
            float(MaskedMSELoss()(self.target, self.target)), 0.0, places=6)

    def test_backward_masks_invalid_pixels(self):
        pred = self.pred_a.clone().requires_grad_(True)
        loss = MaskedL1Loss()(pred, self.target)
        loss.backward()

        grad = pred.grad
        # 有效像素：diff 分别为 +1 和 -2，所以梯度是 +1/N 和 -1/N，N=2
        self.assertAlmostEqual(float(grad[0, 0, 0, 0]), 0.5, places=6)
        self.assertAlmostEqual(float(grad[0, 0, 1, 1]), -0.5, places=6)
        # 无效像素：梯度必须严格为 0
        self.assertEqual(float(grad[0, 0, 0, 1]), 0.0)
        self.assertEqual(float(grad[0, 0, 1, 0]), 0.0)

    def test_all_invalid_is_backward_safe(self):
        target = torch.zeros(1, 1, 2, 2)
        pred = torch.ones(1, 1, 2, 2, requires_grad=True)
        loss = MaskedL1Loss()(pred, target)
        self.assertEqual(float(loss), 0.0)
        loss.backward()          # 不应抛 "does not require grad"
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.all(pred.grad == 0))

    def test_boundary_loss_reduces_to_mse_without_weights(self):
        target = torch.ones(1, 1, 4, 4)
        target[:, :, :, 2:] = 3.0
        pred = target + 0.5
        expected = MaskedMSELoss()(pred, target)
        got = MaskedBoundaryLoss(edge_weight=0.0, gradient_weight=0.0)(pred, target)
        self.assertAlmostEqual(float(got), float(expected), places=6)

    def test_boundary_loss_upweights_edges(self):
        target = torch.ones(1, 1, 4, 4)
        target[:, :, :, 2:] = 3.0
        pred = target.clone()
        # 边界列误差 2，平坦列误差 1；边界加权后 loss 应更大
        pred[:, :, :, 2:] += 2.0
        pred[:, :, :, :2] += 1.0
        base = MaskedBoundaryLoss(edge_weight=0.0, gradient_weight=0.0)(pred, target)
        weighted = MaskedBoundaryLoss(edge_weight=2.0, gradient_weight=0.0)(pred, target)
        self.assertGreater(float(weighted), float(base))

    def test_boundary_loss_gradient_term_is_optional(self):
        target = torch.ones(1, 1, 4, 4)
        target[:, :, :, 2:] = 3.0
        pred = target.clone()
        pred[:, :, :, 1] = 2.0
        no_grad = MaskedBoundaryLoss(edge_weight=0.0, gradient_weight=0.0)(pred, target)
        with_grad = MaskedBoundaryLoss(edge_weight=0.0, gradient_weight=0.1)(pred, target)
        self.assertGreater(float(with_grad), float(no_grad))

    def test_boundary_loss_all_invalid_is_safe(self):
        target = torch.zeros(1, 1, 4, 4)
        pred = torch.ones(1, 1, 4, 4, requires_grad=True)
        loss = MaskedBoundaryLoss()(pred, target)
        self.assertEqual(float(loss), 0.0)
        loss.backward()
        self.assertTrue(torch.all(pred.grad == 0))

    def test_robust_boundary_zero_weight_is_mse(self):
        target = torch.ones(1, 1, 4, 4)
        target[:, :, :, 2:] = 3.0
        pred = target + 0.5
        expected = MaskedMSELoss()(pred, target)
        got = MaskedRobustBoundaryLoss(
            robust_mode="berhu", robust_weight=0.0)(pred, target)
        self.assertAlmostEqual(float(got), float(expected), places=6)

    def test_robust_boundary_modes_are_finite(self):
        target = torch.ones(1, 1, 4, 4)
        target[:, :, :, 2:] = 3.0
        pred = target.clone()
        pred[:, :, :, 2:] += 2.0
        for mode in ("berhu", "topk"):
            loss = MaskedRobustBoundaryLoss(
                robust_mode=mode, robust_weight=1.0)(pred, target)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

    def test_robust_boundary_all_invalid_is_safe(self):
        target = torch.zeros(1, 1, 4, 4)
        pred = torch.ones(1, 1, 4, 4, requires_grad=True)
        loss = MaskedRobustBoundaryLoss()(pred, target)
        self.assertEqual(float(loss), 0.0)
        loss.backward()
        self.assertTrue(torch.all(pred.grad == 0))

    def test_build_criterion(self):
        self.assertIsInstance(build_criterion("l1"), MaskedL1Loss)
        self.assertIsInstance(build_criterion("mse"), MaskedMSELoss)
        with self.assertRaises(ValueError):
            build_criterion("l2")      # 与 mse 重复，已移除别名
        with self.assertRaises(ValueError):
            build_criterion("huber")

    def test_log_losses_have_no_gradient_dead_zone(self):
        """pred <= 0 时也要有有限、非零的梯度（hinge 修复项）。"""
        target = torch.full((1, 1, 2, 2), 2.0)
        for cls in (MaskedLogLoss, MaskedScaleInvariantLoss):
            with self.subTest(loss=cls.__name__):
                pred = torch.full((1, 1, 2, 2), -1.0, requires_grad=True)
                loss = cls()(pred, target)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(torch.isfinite(pred.grad).all())
                self.assertGreater(float(pred.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
