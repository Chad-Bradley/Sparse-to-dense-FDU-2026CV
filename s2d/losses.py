"""带无效像素掩码的回归损失。"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6


def _masked_mean(diff, mask):
    if not mask.any():
        return diff.sum() * 0.0
    return diff[mask].mean()


def _positive_for_log(pred, eps=EPS):
    """把 pred 限制为可取 log 的正数，并返回修复零梯度死区的 hinge 项。

    前向：pred >= eps 时原样返回，pred < eps 时截断为 eps。

    反向：`clamp(min=eps)` 在 pred < eps 处梯度为 0，这些像素会形成
    死区，永远学不回来。额外返回的 `relu(eps - pred)` 在该区间提供
    恒为 -1 的梯度，把负预测往正区间推；它是有界的线性项，不会像
    「直通 clamp」那样在 log(eps) 处产生 1/eps 量级的数值爆炸。
    """
    return pred.clamp(min=eps), (eps - pred).clamp(min=0)

class MaskedL1Loss(nn.Module):
    def forward(self, pred, target):
        assert pred.shape == target.shape
        mask = target > 0
        diff = (pred - target).abs()
        return _masked_mean(diff, mask)

class MaskedMSELoss(nn.Module):
    def forward(self, pred, target):
        assert pred.shape == target.shape
        mask = target > 0
        diff = (pred - target) ** 2
        return _masked_mean(diff, mask)

class MaskedBerHuLoss(nn.Module):
    """BerHu Loss (Reverse Huber) 参考论文 Eq.(2)"""
    def forward(self, pred, target):
        assert pred.shape == target.shape
        mask = target > 0
        if not mask.any():
            return pred.sum() * 0.0
        
        diff = (pred - target).abs()
        # 计算 batch 内的最大误差，作为阈值 c
        c = 0.2 * diff[mask].max().detach()
        
        # 避免 c=0 导致除零错误
        c = torch.clamp(c, min=1e-6)
        
        # BerHu 逻辑
        berhu = torch.where(diff <= c, diff, (diff**2 + c**2) / (2 * c))
        return _masked_mean(berhu, mask)

class MaskedGradientLoss(nn.Module):
    """梯度损失：约束深度图的局部平滑性"""
    def forward(self, pred, target):
        mask = target > 0
        if not mask.any():
            return pred.sum() * 0.0

        # 计算 X 和 Y 方向的梯度
        pred_dx = torch.abs(pred[:, :, :, :-1] - pred[:, :, :, 1:])
        pred_dy = torch.abs(pred[:, :, :-1, :] - pred[:, :, 1:, :])
        
        target_dx = torch.abs(target[:, :, :, :-1] - target[:, :, :, 1:])
        target_dy = torch.abs(target[:, :, :-1, :] - target[:, :, 1:, :])
        
        # 对应的 mask 也要缩小尺寸
        mask_dx = mask[:, :, :, :-1] & mask[:, :, :, 1:]
        mask_dy = mask[:, :, :-1, :] & mask[:, :, 1:, :]

        loss_dx = _masked_mean((pred_dx - target_dx).abs(), mask_dx)
        loss_dy = _masked_mean((pred_dy - target_dy).abs(), mask_dy)
        
        return loss_dx + loss_dy

def _sobel_magnitude(target):
    """GT 深度梯度幅值，torch 版；与 analysis.py 的 cv2.Sobel 对齐。"""
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0],
         [-2.0, 0.0, 2.0],
         [-1.0, 0.0, 1.0]],
        dtype=target.dtype, device=target.device,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0],
         [0.0, 0.0, 0.0],
         [1.0, 2.0, 1.0]],
        dtype=target.dtype, device=target.device,
    ).view(1, 1, 3, 3)
    # target: B×1×H×W；padding=1 保持尺寸
    gx = F.conv2d(target, kx, padding=1)
    gy = F.conv2d(target, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + EPS)


class MaskedBoundaryLoss(nn.Module):
    """边界加权 MSE + 梯度辅助项。

    edge = (target > 0) & (Sobel(target) >= edge_threshold)
    w    = 1 + edge_weight * edge
    L    = Σ w·(pred-target)² / Σ w + gradient_weight·L_gradient
    """

    def __init__(self, edge_weight=1.0, gradient_weight=0.1,
                 edge_threshold=0.5):
        super().__init__()
        self.edge_weight = float(edge_weight)
        self.gradient_weight = float(gradient_weight)
        self.edge_threshold = float(edge_threshold)
        self.gradient = MaskedGradientLoss()

    def forward(self, pred, target):
        assert pred.shape == target.shape
        mask = target > 0
        if not mask.any():
            return pred.sum() * 0.0

        score = _sobel_magnitude(target)
        edge = mask & (score >= self.edge_threshold)
        weight = torch.ones_like(target) + self.edge_weight * edge.to(target.dtype)
        diff = (pred - target) ** 2
        weighted = (weight * diff)[mask].sum() / weight[mask].sum()

        loss = weighted
        if self.gradient_weight > 0:
            loss = loss + self.gradient_weight * self.gradient(pred, target)
        return loss


class MaskedRobustBoundaryLoss(nn.Module):
    """MSE 全体 + 边界 robust / hard-example 项。

    robust_mode:
        "berhu": 边界像素用 BerHu，降低极端误差的平方权重
        "topk":  每 batch 取边界误差最大的 top-k 比例，重点优化尾部
    """

    def __init__(self, robust_mode="berhu", robust_weight=1.0,
                 edge_threshold=0.5, berhu_c=0.5, topk_fraction=0.05):
        super().__init__()
        if robust_mode not in ("berhu", "topk"):
            raise ValueError("robust_mode must be berhu/topk")
        self.robust_mode = robust_mode
        self.robust_weight = float(robust_weight)
        self.edge_threshold = float(edge_threshold)
        self.berhu_c = float(berhu_c)
        self.topk_fraction = float(topk_fraction)
        self.base = MaskedMSELoss()

    def forward(self, pred, target):
        assert pred.shape == target.shape
        mask = target > 0
        base = self.base(pred, target)
        if not mask.any():
            return base

        score = _sobel_magnitude(target)
        edge = mask & (score >= self.edge_threshold)
        if not edge.any():
            return base

        diff = (pred - target).abs()
        if self.robust_mode == "berhu":
            c = max(self.berhu_c, 1e-6)
            err = torch.where(
                diff <= c,
                0.5 * diff * diff,
                c * (diff - 0.5 * c),
            )
            robust = err[edge].mean()
        else:
            errors = diff[edge]
            k = max(1, int(round(errors.numel() * self.topk_fraction)))
            # 只对选中的 hard examples 反传；排序本身不产生梯度。
            topk = torch.topk(errors, k=min(k, errors.numel()),
                              largest=True).values
            robust = (topk * topk).mean()
        return base + self.robust_weight * robust


class MaskedNormalLoss(nn.Module):
    """法向损失：约束表面的朝向"""
    def forward(self, pred, target):
        mask = target > 0
        if not mask.any():
            return pred.sum() * 0.0

        # 统一截取到内部区域 (H-1, W-1)，防止梯度计算后尺寸不一致
        pred_inner = pred[:, :, :-1, :-1]
        target_inner = target[:, :, :-1, :-1]
        
        # 计算 X 和 Y 方向的梯度 (前向差分)
        pred_dx = pred_inner - pred[:, :, :-1, 1:]
        pred_dy = pred_inner - pred[:, :, 1:, :-1]
        
        target_dx = target_inner - target[:, :, :-1, 1:]
        target_dy = target_inner - target[:, :, 1:, :-1]
        
        # 构建法向量 (N, C, H-1, W-1, 3) -> [-dx, -dy, 1]
        pred_norm = F.normalize(torch.stack([-pred_dx, -pred_dy, torch.ones_like(pred_dx)], dim=-1), p=2, dim=-1)
        target_norm = F.normalize(torch.stack([-target_dx, -target_dy, torch.ones_like(target_dx)], dim=-1), p=2, dim=-1)
        
        # 计算余弦相似度 (点积)
        cos_sim = (pred_norm * target_norm).sum(dim=-1)
        loss = 1 - cos_sim
        
        # 对应的 mask 必须涵盖 X 和 Y 的相邻像素
        mask_inner = mask[:, :, :-1, :-1] & mask[:, :, :-1, 1:] & mask[:, :, 1:, :-1]
        return _masked_mean(loss, mask_inner)


class MaskedLogLoss(nn.Module):
    """对数深度损失。

    取 log 前用 `_positive_for_log` 保证 pred 为正；pred <= 0 的像素
    通过 hinge 项获得有效梯度，不会停在原地。
    """
    def forward(self, pred, target):
        mask = target > 0
        if not mask.any():
            return pred.sum() * 0.0
        
        safe_pred, push = _positive_for_log(pred)
        diff = torch.abs(torch.log(safe_pred) - torch.log(target))
        return _masked_mean(diff, mask) + _masked_mean(push, mask)


class MaskedScaleInvariantLoss(nn.Module):
    """尺度不变损失 (Scale-Invariant)。

    与 log 损失相同：`_positive_for_log` 在前向截断，反向用 hinge
    项修复 pred <= 0 的零梯度死区。
    """
    def forward(self, pred, target):
        mask = target > 0
        if not mask.any():
            return pred.sum() * 0.0
        
        safe_pred, push = _positive_for_log(pred)

        # 只对有效像素计算 log 差值
        d = torch.log(safe_pred[mask]) - torch.log(target[mask])
        loss = (d ** 2).mean() - 0.5 * (d.mean() ** 2)
        
        # 理论上 loss 可能因为浮点误差略微小于 0，约束一下
        return torch.clamp(loss, min=0.0) + push[mask].mean()

def build_criterion(name):
    name = name.lower()
    if name == "l1":
        return MaskedL1Loss()
    if name == "mse":
        return MaskedMSELoss()
    if name == "berhu":
        return MaskedBerHuLoss()
    if name == "gradient":
        return MaskedGradientLoss()
    if name == "normal":
        return MaskedNormalLoss()
    if name == "log":
        return MaskedLogLoss()
    if name == "scale_inv":
        return MaskedScaleInvariantLoss()
    raise ValueError(f"未知 criterion: {name}")