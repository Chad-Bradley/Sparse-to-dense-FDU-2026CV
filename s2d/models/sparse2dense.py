"""完整网络组装：ResNet 编码器 + 瓶颈卷积 + 解码器 + 输出头。

本文件对应上游仓库 `models.py:156-230` 的 `ResNet` 类。阶段 A 力求逐层对齐：

    x = encoder(x)        # 2048×8×10（ResNet50）
    x = conv2(x)          # 1×1, 2048→1024, 无 ReLU
    x = bn2(x)
    x = decoder(x)        # 4 级上采样，1024→512→256→128→64
    x = conv3(x)          # 3×3, 64→1
    x = bilinear(x)       # 插值到 228×304

注意顺序：上游是**先卷积再插值**（与本仓库早期笔记里「先插值再卷积」的描述相反），
阶段 A 以代码为准。
"""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from s2d.models.decoder import UpProjModule, choose_decoder
from s2d.models.edge_head import EdgeAwareResidualHead
from s2d.models.encoder import ResNetEncoder, weights_init
from s2d.models.enhancements import MultiScaleContext, SkipFusion, CSPNLite
from s2d.models.invalid_points import InvalidPointAdapter


class SparseToDense(nn.Module):
    """输入 RGB+稀疏深度，输出同尺寸稠密深度图。

    参数：
        in_channels:       4（rgbd）/ 3（rgb）/ 1（d）
        arch:              "resnet50" / "resnet18"
        decoder:           "deconv2" / "deconv3" / "upconv" / "upproj"
                           默认 upproj（Lua 原版）；deconv3 对应 PyTorch baseline
        output_size:       (H, W) = (228, 304)
        pretrained:        是否加载 ImageNet 权重
        conv1_init:        "random"（阶段 A，与上游一致）/ "copy"（阶段 B）
        bottleneck_kernel: 上游用 1；保留参数是为了做阶段 B 的消融
    """

    def __init__(self, in_channels=4, arch="resnet50", decoder="upproj",
                 output_size=(228, 304), pretrained=True,
                 conv1_init="random", bottleneck_kernel=1,
                 learned_upsample=False, invalid_mode="zero", invalid_value=-1.0,
                 multiscale="none", unet_skips=False, refiner="none",
                 prop_kernel=3, prop_steps=3, preserve_sparse=True,
                 edge_residual=False, edge_residual_hidden=16,
                 high_res_head=False):
        super().__init__()
        if multiscale not in ("none", "aspp") or refiner not in ("none", "cspn-lite"):
            raise ValueError("Unknown multiscale/refiner option")
        if unet_skips and decoder != "upproj":
            raise ValueError("U-Net skips currently require decoder=upproj")
        if edge_residual and in_channels == 1:
            raise ValueError("edge_residual requires RGB (rgb or rgbd)")
        if high_res_head and learned_upsample:
            raise ValueError("high_res_head and learned_upsample are exclusive")
        self.in_channels = in_channels
        self._backbone_frozen = False
        self.output_size = tuple(output_size)
        self.input_adapter = InvalidPointAdapter(in_channels, invalid_mode, invalid_value)
        self.learned_upsample = learned_upsample
        self.encoder = ResNetEncoder(
            arch=arch, in_channels=self.input_adapter.out_channels,
            pretrained=pretrained, conv1_init=conv1_init)

        # 上游 conv2：把主干通道压一半。ResNet50: 2048→1024，ResNet18: 512→256。
        mid_channels = self.encoder.out_channels // 2
        self.conv2 = nn.Conv2d(
            self.encoder.out_channels, mid_channels,
            kernel_size=bottleneck_kernel,
            padding=bottleneck_kernel // 2,
            bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        # 注意：上游的 conv2 之后**不加 ReLU**，这里保持一致。

        self.decoder = choose_decoder(decoder, mid_channels)

        # 上游 conv3：3×3，输出单通道。
        # in_channels = 主干通道数 // 32 = 解码器输出通道数
        # （ResNet50: 2048//32 = 64；ResNet18: 512//32 = 16）。
        self.conv3 = nn.Conv2d(
            self.encoder.out_channels // 32, 1,
            kernel_size=3, stride=1, padding=1, bias=False)

        # 最后一步才插值到目标尺寸；align_corners=True 与上游一致。
        self.bilinear = nn.Upsample(size=self.output_size, mode="bilinear",
                                    align_corners=True)

        # 只初始化新增的层。encoder 里除被替换的 conv1/bn1 外都保留预训练权重，
        # 不要再 apply 一次，否则会把 ImageNet 权重覆盖掉。
        self.conv2.apply(weights_init)
        self.bn2.apply(weights_init)
        self.decoder.apply(weights_init)
        self.conv3.apply(weights_init)
        if learned_upsample:
            channels = self.encoder.out_channels // 32
            self.learned_head = nn.Sequential(
                nn.Conv2d(channels, channels // 2, 3, padding=1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels // 2, 1, 3, padding=1, bias=False),
            )
            self.learned_head.apply(weights_init)
            self.conv3 = None

        # E3b：decoder 输出后再加一级 UpProj，得到 256×320 的细粒度特征。
        self.high_res_head = bool(high_res_head)
        self.extra_up = None
        self.conv3_hr = None
        if self.high_res_head:
            base_channels = self.encoder.out_channels // 32
            self.extra_up = UpProjModule(base_channels)
            self.conv3_hr = nn.Conv2d(
                base_channels // 2, 1, kernel_size=3, padding=1, bias=False)
            self.extra_up.apply(weights_init)
            self.conv3_hr.apply(weights_init)

        self.context = MultiScaleContext(mid_channels) if multiscale == "aspp" else None
        self.skip_fusions = (nn.ModuleList([
            SkipFusion(skip_ch, mid_channels // (2 ** (i + 1)))
            for i, skip_ch in enumerate(reversed(self.encoder.feature_channels[:-1]))
        ]) if unet_skips else None)
        self.refiner = (CSPNLite(self.encoder.out_channels // 32, prop_kernel,
                                 prop_steps, preserve_sparse)
                        if refiner == "cspn-lite" else None)
        for module in (self.context, self.skip_fusions, self.refiner):
            if module is not None:
                module.apply(weights_init)
        if self.refiner is not None:
            self.refiner.reset_affinity()

        # E3a：zero-init full-resolution residual head；初始输出等于 coarse。
        self.edge_head = (EdgeAwareResidualHead(edge_residual_hidden)
                          if edge_residual else None)

    def set_backbone_frozen(self, frozen):
        if frozen and self.refiner is None:
            raise ValueError("Cannot freeze backbone without a refiner")
        self._backbone_frozen = frozen
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(not frozen or name.startswith("refiner."))
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if mode and self._backbone_frozen:
            for name, child in self.named_children():
                if name != "refiner":
                    child.eval()
        return self

    def forward_outputs(self, x):
        """Explicit analysis API; normal forward still returns a tensor."""
        # inp 保留原始输入：refiner 的稀疏 anchor 必须取自未经适配的深度通道。
        inp = x
        x = self.input_adapter(x)
        skips = None
        if self.skip_fusions is not None:
            features = self.encoder.forward_features(x)
            x, skips = features[-1], tuple(reversed(features[:-1]))
        else:
            x = self.encoder(x)
        x = self.bn2(self.conv2(x))
        if self.context is not None:
            x = self.context(x)
        if skips is None:
            x = self.decoder(x)
        else:
            for block, fusion, skip in zip(self.decoder.blocks, self.skip_fusions, skips):
                x = fusion(block(x), skip)
        if self.high_res_head:
            # E3b：64×128×160 → 32×256×320 → 1ch → 228×304
            x = self.extra_up(x)
            coarse = self.bilinear(self.conv3_hr(x))
        elif self.learned_upsample:
            # learned_upsample 时 conv3 为 None，走与 forward 一致的学习上采样头。
            coarse = self.learned_head(F.interpolate(
                x, size=self.output_size, mode="bilinear", align_corners=True))
        else:
            coarse = self.bilinear(self.conv3(x))
        if self.edge_head is not None:
            coarse = self.edge_head(inp[:, :3], coarse)
        sparse = inp[:, 3:4] if self.in_channels == 4 else (inp if self.in_channels == 1 else None)
        refined = self.refiner(coarse, x, sparse) if self.refiner is not None else coarse
        return {"coarse": coarse, "refined": refined}

    def forward(self, x):
        if (self.context is not None or self.skip_fusions is not None
                or self.refiner is not None or self.edge_head is not None
                or self.high_res_head):
            # forward_outputs 内部先做 input_adapter，这里不要重复调用。
            return self.forward_outputs(x)["refined"]
        x = self.input_adapter(x)
        x = self.encoder(x)       # B×2048×8×10
        x = self.conv2(x)         # B×1024×8×10
        x = self.bn2(x)
        x = self.decoder(x)       # B×64×128×160
        if self.learned_upsample:
            return self.learned_head(F.interpolate(
                x, size=self.output_size, mode="bilinear", align_corners=True))
        x = self.conv3(x)         # B×1×128×160
        x = self.bilinear(x)      # B×1×228×304
        return x
