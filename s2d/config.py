from __future__ import annotations

import os
import math
from dataclasses import asdict, dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# 路径约定
#
# 本目录现在是一个**独立仓库**，结构：
#   <repo>/s2d/config.py                          （本文件）
#   <repo>/data/nyudepthv2/{train,val}/<scene>/*.h5
#
# parents[1] 从 s2d/config.py 往上数：s2d -> 仓库根目录。
#
# 数据不在本仓库里时，用环境变量 S2D_DATA_ROOT 指定，例如：
#   export S2D_DATA_ROOT=/root/DZQ/CV/sparse-to-dense.pytorch-master/data/nyudepthv2
# 或者在仓库根目录创建 data 软链接：
#   ln -s /root/Test/data data
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path(
    os.environ.get("S2D_DATA_ROOT", str(REPO_ROOT / "data" / "nyudepthv2"))
)

# 训练输出默认放在 <repo>/runs；服务器根盘常年 99% 满，
# 因此允许用环境变量 S2D_RUNS 指到 /root/Test 的大盘上。
DEFAULT_RUNS_DIR = Path(
    os.environ.get("S2D_RUNS", str(REPO_ROOT / "runs"))
)


@dataclass
class Config:
    """所有超参数的单一来源，避免上游那种模块级全局 args。"""

    # --- 数据 ---
    data_root: str = str(DEFAULT_DATA_ROOT)
    modality: str = "rgbd"          # rgb | d | rgbd
    # 稀疏深度点数：每张图**严格** 500 个（无放回采样）。
    # 这里不跟上游的概率采样保持一致——实验要求是「包含 500 个有效点」，
    # 概率采样的点数会波动（期望 500，实际约 500±22）。
    num_samples: int = 500
    max_depth: float = -1.0         # 负数表示不限制最大深度
    sparsifier: str = "uniform"
    # 新增：深度噪声强度
    depth_noise_std: float = 0.0    # 稀疏深度的高斯噪声标准差，0 = 关闭
    output_size: tuple = (228, 304)  # (H, W)，NYU 原始 480×640 经增广后的尺寸
    # RGB 预处理（与 Lua 原版对齐）：
    #   rgb_normalize  -> ImageNet mean/std 标准化（训练/验证都做）
    #   lighting_std   -> AlexNet PCA 光照噪声标准差，仅训练；0 = 关闭
    rgb_normalize: bool = True
    lighting_std: float = 0.1
    # 训练时随机平移增广的最大像素数（tx, ty ~ U[-N, N]）；0 = 关闭
    translate_px: int = 20
    # 颜色抖动强度（亮度/对比度/饱和度共用）；0 = 关闭
    color_jitter: float = 0.4
    # 缩放 / 旋转 / 翻转 / 平移等几何增广的总开关
    geometric_aug: bool = True
    # 几何增广参数：第一次 Resize 的参考高度 / 最大旋转角度 / 插值方式
    geo_resize_height: float = 250.0
    geo_rotate_deg: float = 5.0
    resize_interpolation: str = "nearest"  # RGB: nearest | bilinear | bicubic
    depth_resize_interpolation: str = "nearest"  # 深度默认必须 nearest

    # --- 模型（阶段 A 一律用上游仓库设置，不做改进）---
    arch: str = "resnet50"
    # 默认用 Lua 原版的 upproj；想复现 PyTorch baseline 可 --decoder deconv3
    decoder: str = "upproj"
    # 上游对 4 通道 conv1 是整体随机初始化；copy 属于阶段 B 的改进，先不用。
    conv1_init: str = "random"
    # 上游的瓶颈卷积是 1×1、2048→1024、后接 BN 且不加 ReLU。
    bottleneck_kernel: int = 1
    pretrained: bool = True
    learned_upsample: bool = False
    invalid_mode: str = "zero"  # zero | sentinel | mask | sparse
    invalid_value: float = -1.0
    # --- 网络结构消融（network-ablation 分支）---
    multiscale: str = "none"        # none | aspp
    unet_skips: bool = False        # 解码器与编码器 skip 融合
    refiner: str = "none"           # none | cspn-lite
    prop_kernel: int = 3
    prop_steps: int = 3
    preserve_sparse: bool = True
    # E3a：full-resolution 边缘残差头（zero-init）
    edge_residual: bool = False
    edge_residual_hidden: int = 16
    # E3b：在 decoder 后加一级 UpProj，输出 256×320 再 resize 到 228×304
    high_res_head: bool = False

    # --- 优化 ---
    epochs: int = 15
    batch_size: int = 8
    eval_batch_size: int = 1
    lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 1e-4
    lr_step: int = 5
    lr_gamma: float = 0.1
    nesterov: bool = False
    # 梯度裁剪的全局范数上限；0 = 关闭。用于稳定 sparse 前端等新模块。
    clip_grad_norm: float = 0.0
    criterion: str = "l1"
    # E2 边界微调：L = 边界加权 MSE + loss_gradient_weight * GradientLoss
    loss_edge_weight: float = 0.0
    loss_gradient_weight: float = 0.0
    loss_edge_threshold: float = 0.5
    # 指标聚合口径：
    #   image = 每张图先算 RMSE 再平均（原版 Lua / PyTorch 仓库，验证 batch=1）
    #   pixel = 所有有效像素累计后开方（常见论文口径）
    # 与 baseline 的 0.220 对比必须用 image。
    metric_reduction: str = "image"
    workers: int = 10
    seed: int = 0
    val_sampling_seed: int = 0
    init_checkpoint: str = ""
    refiner_only_epochs: int = 3
    refiner_lr: float = 1e-3
    joint_lr: float = 1e-4

    # --- 输出 ---
    out_dir: str = str(DEFAULT_RUNS_DIR)
    run_name: str = ""
    print_freq: int = 50
    save_samples: int = 8

    def __post_init__(self):
        if self.multiscale not in ("none", "aspp"):
            raise ValueError("multiscale must be none/aspp")
        if self.refiner not in ("none", "cspn-lite"):
            raise ValueError("refiner must be none/cspn-lite")
        if self.unet_skips and self.decoder != "upproj":
            raise ValueError("U-Net skips require decoder=upproj")
        if self.edge_residual and self.modality == "d":
            raise ValueError("edge_residual requires rgb or rgbd")
        if self.edge_residual_hidden < 1:
            raise ValueError("edge_residual_hidden must be positive")
        if self.high_res_head and self.learned_upsample:
            raise ValueError("high_res_head and learned_upsample are exclusive")
        if self.prop_kernel < 3 or self.prop_kernel % 2 == 0 or self.prop_steps < 1:
            raise ValueError("Propagation needs an odd kernel >= 3 and positive steps")
        if self.refiner_only_epochs < 0 or self.epochs < 1 or self.lr_step < 1:
            raise ValueError("Invalid epoch/scheduler settings")
        if min(self.lr, self.refiner_lr, self.joint_lr) <= 0:
            raise ValueError("Learning rates must be positive")
        if self.clip_grad_norm < 0:
            raise ValueError("clip_grad_norm must be nonnegative")
        if self.loss_edge_weight < 0 or self.loss_gradient_weight < 0:
            raise ValueError("loss edge/gradient weights must be nonnegative")
        if self.loss_edge_threshold < 0:
            raise ValueError("loss_edge_threshold must be nonnegative")
        if self.resize_interpolation not in ("nearest", "bilinear", "bicubic"):
            raise ValueError(
                "resize_interpolation must be nearest/bilinear/bicubic")
        if self.depth_resize_interpolation not in ("nearest", "bilinear", "bicubic"):
            raise ValueError(
                "depth_resize_interpolation must be nearest/bilinear/bicubic")
        if self.geo_resize_height <= 0 or self.geo_rotate_deg < 0:
            raise ValueError("invalid geo_resize_height/geo_rotate_deg")
        if self.val_sampling_seed < 0:
            raise ValueError("val_sampling_seed must be nonnegative")
        if self.translate_px < 0:
            raise ValueError("translate_px must be nonnegative")
        if self.color_jitter < 0:
            raise ValueError("color_jitter must be nonnegative")
        # JSON 反序列化会把 tuple 变成 list；统一转回 tuple，便于比较和传给模型。
        if not isinstance(self.output_size, tuple):
            self.output_size = tuple(self.output_size)
        if self.invalid_mode not in ("zero", "sentinel", "mask", "sparse"):
            raise ValueError("invalid_mode must be zero/sentinel/mask/sparse")
        if self.invalid_mode != "zero" and self.modality == "rgb":
            raise ValueError("invalid-point experiments require d or rgbd input")
        if not self.invalid_value < 0 or not math.isfinite(self.invalid_value):
            raise ValueError("invalid_value must be finite and negative")

    def model_kwargs(self, pretrained=None):
        """Shared train/evaluate/analyze construction, including old checkpoints."""
        return dict(
            in_channels={"rgb": 3, "d": 1, "rgbd": 4}[self.modality],
            arch=self.arch, decoder=self.decoder, output_size=self.output_size,
            pretrained=self.pretrained if pretrained is None else pretrained,
            conv1_init=self.conv1_init, bottleneck_kernel=self.bottleneck_kernel,
            learned_upsample=self.learned_upsample,
            invalid_mode=self.invalid_mode, invalid_value=self.invalid_value,
            multiscale=self.multiscale, unet_skips=self.unet_skips,
            refiner=self.refiner, prop_kernel=self.prop_kernel,
            prop_steps=self.prop_steps, preserve_sparse=self.preserve_sparse,
            edge_residual=self.edge_residual,
            edge_residual_hidden=self.edge_residual_hidden,
            high_res_head=self.high_res_head,
        )

    def to_dict(self) -> dict:
        """写进 checkpoint / config.json 的快照。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return cls(**d)