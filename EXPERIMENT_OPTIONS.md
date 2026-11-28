# 实验选项汇总

本文件汇总当前代码提供的基线设置、损失函数、数据增强、上采样与无效点消融、
网络结构改进选项，以及对应的命令行开关和约束。所有开关默认值都保持基线行为；
**默认值不等于基线**的地方会单独标注。

---

## 1. 基线设置

### 1.1 基线定义

| 项目 | 设置 |
|---|---|
| 主干 | ResNet50（ImageNet 预训练） |
| 解码器 | `upproj`（Lua 原版） |
| 输入 | RGBD 4 通道，每张图严格 500 个稀疏深度点 |
| RGB 预处理 | `/255` + ImageNet 归一化；**Lighting 关闭** |
| 损失 | **MSE**（代码默认是 `l1`，必须显式指定） |
| 几何增广 | 缩放 / 旋转 / 水平翻转（合并前基线**没有**随机平移） |
| 颜色抖动 | 亮度/对比度/饱和度，强度 0.4 |
| 优化 | SGD，lr 0.01，momentum 0.9，weight decay 1e-4，15 epoch，batch 8 |
| 学习率 | 每 5 epoch × 0.1 |
| 验证 | `Resize(240/480) + CenterCrop(228×304)`，image 指标口径 |

### 1.2 用当前代码复现基线

```bash
python -m scripts.train \
  --arch resnet50 --decoder upproj --modality rgbd --num-samples 500 \
  --criterion mse --lighting-std 0 --translate-px 0 \
  --epochs 15 --batch-size 8 --lr 0.01 --lr-step 5 --lr-gamma 0.1 \
  --metric-reduction image --seed 0 --val-sampling-seed 0
```

或使用脚本：

```bash
LIGHTING_STD=0 TRANSLATE_PX=0 CRITERION=mse bash train.sh
```

注意：

- `--translate-px 0` 必须显式给，否则默认会加 ±20 像素随机平移（这是合并后新增的增广）。
- 验证集稀疏点现在由 `--val-sampling-seed` 和样本索引固定；合并前的基线每轮可能重新随机取点，
  旧指标应使用当前流程统一重评后再比较。
- `--color-jitter` 默认 0.4，与合并前一致；不传 `--no-rgb-normalize` 时归一化默认开启。
- `--clip-grad-norm` 默认 `0`（关闭）；`scripts/ablation` 默认设为 `1.0`。
  `--invalid-mode sparse` 的掩码卷积前端在 lr=0.01 下不加裁剪会很快发散成 NaN。

### 1.3 数据流水线（当前实现）

训练：

```
h5 读取 → NaN/Inf/负深度归 0
→ 几何增广（随机参数只采一次，RGB/深度共用）：
     Resize(250/480) → RandomTranslate(±N) → Rotate(±5°)
     → Resize(s), s~U(1.0,1.5)（深度同时 /s）
     → CenterCrop(228×304) → HorizontalFlip(p=0.5)
→ ColorJitter（uint8，仅 RGB）
→ RGB /255；深度保持米制
→ Lighting（可选，仅训练，空间恒定偏移）
→ ImageNet Normalize（训练/验证都做）
→ 在增广后的 GT 上稀疏采样（只从 depth>0 选点）
→ 按模态拼通道 → HWC→CHW
```

验证：

```
Resize(240/480) → CenterCrop(228×304) → ImageNet Normalize
→ 稀疏采样（固定 seed）→ 拼通道
```

---

## 2. 损失函数

所有损失共用掩码约定：`mask = target > 0`，只在有效像素上求均值；
整个 batch 无有效像素时返回 `diff.sum() * 0`，保证反向安全。
**一次只能选择一个损失，不支持加权组合。**

| `--criterion` | 计算方式 | 说明 |
|---|---|---|
| `l1`（代码默认） | `mean(\|pred - target\|)` | 稳健 |
| `mse` | `mean((pred - target)²)` | 基线使用；`l2` 别名已删除 |
| `berhu` | 阈值 `c = 0.2·max\|e\|`（detach，下限 1e-6）；`\|e\|≤c` 取 `\|e\|`，否则取 `(e²+c²)/(2c)` | Reverse Huber，抗离群值 |
| `gradient` | `mean(\|\|Δx·pred\|-\|Δx·target\|\|) + mean(\|\|Δy·pred\|-\|Δy·target\|\|)` | 梯度幅值匹配；掩码要求相邻像素有效 |
| `normal` | 由深度差分构造法向 `[-dx,-dy,1]` 并归一化，`1-cos_sim` 的均值 | 约束表面朝向；掩码要求三个相邻像素有效 |
| `log` | `mean(\|log(safe_pred) - log(target)\|)` | 对数深度误差 |
| `scale_inv` | `d = log(safe_pred) - log(target)`；`mean(d²) - 0.5·mean(d)²`，再 `clamp(min=0)` | 尺度不变损失 |

`log` / `scale_inv` 的 `safe_pred`：

```text
safe_pred = clamp(pred, min=1e-6)
loss += mean(relu(1e-6 - pred))       # 仅在有效像素上
```

前向对 `pred ≥ eps` 与原实现一致；`pred < eps` 时用线性 hinge 项提供恒为 -1 的梯度，
避免 `ReLU/clamp` 的零梯度死区，同时避免直通 clamp 的 `1/eps` 数值爆炸。

---

## 3. 数据增强

### 3.1 开关一览

| 维度 | 命令行 | `train.sh` 环境变量 | 默认 | 说明 |
|---|---|---|---|---|
| 几何增广总开关 | `--no-geometric-aug` | `GEOMETRIC_AUG=0` | 开启 | 关闭缩放/旋转/翻转/平移，训练回退到确定性 resize+crop |
| 参考缩放高度 | `--geo-resize-height N` | — | `250` | 训练第一次 Resize 的高度；Lua 用 240 |
| 最大旋转角 | `--geo-rotate-deg N` | — | `5` | `angle ~ U[-N, N]`；Lua 用 2.5 |
| RGB Resize 插值 | `--resize-interpolation` | — | `nearest` | `nearest` / `bilinear` / `bicubic`；Lua 用 bicubic |
| 深度 Resize 插值 | `--depth-resize-interpolation` | — | `nearest` | 建议保持 `nearest`，bicubic 会在无效区域产生虚假深度 |
| 随机平移 | `--translate-px N` | `TRANSLATE_PX` | `20` | `tx, ty ~ U[-N, N]`；`0` = 关闭 |
| 颜色抖动 | `--color-jitter N` | `COLOR_JITTER` | `0.4` | 亮度/对比度/饱和度共用强度；`0` = 关闭 |
| Lighting | `--lighting-std N` | `LIGHTING_STD` | `0.1` | AlexNet PCA 光照，空间恒定；`0` = 关闭 |
| 归一化 | `--no-rgb-normalize` | `RGB_NORMALIZE=0` | 开启 | ImageNet mean/std 标准化（训练+验证） |
| 稀疏采样方式 | `--sparsifier` | —（追加 CLI 参数） | `uniform` | `uniform` / `probabilistic` / `lua_probabilistic` / `dynamic_uniform` / `grid` |
| 稀疏点数 | `--num-samples` | `SAMPLES` | `500` | `uniform` / `probabilistic` / `lua_probabilistic` 使用 |
| 深度噪声 | `--depth-noise-std N` | CLI 追加 | `0.0` | 只给被选中的稀疏点加高斯噪声，训练时生效 |
| 验证采样种子 | `--val-sampling-seed` | `VAL_SAMPLING_SEED` | `0` | 固定验证集观测点 |

### 3.2 固定、不可单独调节的部分

- 几何增广（开启时）：缩放 `s~U(1.0,1.5)`、水平翻转 `p=0.5`、中心裁剪 `228×304`；
  参考高度、旋转角、插值方式可通过上面的参数调整。
- 默认插值方式为最近邻。Lua 原版 RGB 用 bicubic；**深度仍建议用 nearest**，
  否则 bicubic 会在无效区域 ringing 出小的正深度，被误当成有效目标，
  导致 AbsRel/δ1 异常（训练日志里 `absrel` 可能到几百）。
- 颜色抖动三个因子共用同一个强度，执行顺序随机。
- 验证集和 `evaluate.py` / `analyze.py` 强制关闭增广。

### 3.3 稀疏输入模拟

| `--sparsifier` | 行为 |
|---|---|
| `uniform` | 有效像素中无放回抽恰好 `N` 点（不足取全部） |
| `probabilistic` | 每个有效像素以 `p = N / n_valid` 独立采样（实际点数在 `N` 附近波动） |
| `lua_probabilistic` | 每个像素以 `p = N / (H·W)` 独立采样（Lua 原版；实际有效点约 0.7N） |
| `dynamic_uniform` | 每张图随机 `k ∈ [100, 1000)`，再按有效像素数截断 |
| `grid` | 每隔 10 像素取一个点；忽略 `num_samples`，228×304 时约 713 个网格位置、有效点约 500 且随图变化 |

> 原论文使用 20 / 50 / 200 三组稀疏点数，采样方式为 Bernoulli；Lua 原版用
> `p=m/(H·W)`（本仓库的 `lua_probabilistic`），实际有效点约 0.7m；
> 500 点常见于后续工作（如 CSPN）把 Sparse-to-Dense 作为 baseline 时的设置。
> 本仓库主实验按课程要求使用严格 500 点。

---

## 4. 上采样与无效点消融

### 4.1 解码器（`--decoder` / `DECODER`）

四种都是 4 级、每级分辨率 ×2、通道 ÷2。参数量为 ResNet50 整体近似值。

| 名称 | 每级操作 | 参数量 |
|---|---|---|
| `deconv2` | `ConvTranspose2d(k=2, s=2)` → BN → ReLU | 约 28M |
| `deconv3` | `ConvTranspose2d(k=3, s=2, p=1, op=1)` → BN → ReLU | 约 32M |
| `upconv` | Unpool → 5×5 Conv → BN → ReLU | 约 43M |
| `upproj`（默认） | Unpool → 双分支 5×5/3×3 → 相加 → ReLU | 约 64M |

### 4.2 可学习最终上采样（`--learned-upsample`）

- 关闭（默认）：`conv3 (3×3, 1 通道) → bilinear`；
- 开启：`conv3` 置为 `None`，改为
  `Conv(C→C/2, 3×3) → ReLU → Conv(C/2→1, 3×3) → bilinear`，
  其中 `C = encoder.out_channels // 32`；
- 可与四种解码器、三种结构改进组合；
- 与 `--unet-skips` 组合时仍要求 `--decoder upproj`。

严格来说，最后一步仍是双线性插值，不是端到端转置卷积上采样。

### 4.3 TASK2 实验矩阵

`scripts/task2.py` 提供 **24 组**：

```
3 种解码器（deconv3 / upconv / upproj）
× 2 种输出头（bilinear / learned）
× 4 种无效点模式（zero / sentinel / mask / sparse）
```

`deconv2` 可通过 `--decoder` 手动运行，但没有进入这个矩阵。

### 4.4 无效点处理（`--invalid-mode`）

数据侧：`depth <= 0` 或非有限值一律视为无效；GT 的 0 不参与损失和指标；
稀疏采样只在 `depth > 0` 的像素中进行。

模型侧 `InvalidPointAdapter`（`s2d/models/invalid_points.py`）：

| 模式 | 做法 | 输出通道（rgbd / d） |
|---|---|---|
| `zero`（默认） | 原样输入，0 保持 0 | 4 / 1 |
| `sentinel` | 无效位置填 `invalid_value`（默认 `-1.0`，有限负数） | 4 / 1 |
| `mask` | 拼 0/1 有效掩码通道 | 5 / 2 |
| `sparse` | 两层掩码卷积 `1→16→1`（ReLU）+ 传播后的掩码 | 5 / 2 |

- `sentinel / mask / sparse` 只允许 `d` 或 `rgbd`；`rgb` 只能用 `zero`。
- `mask / sparse` 会改变编码器输入通道，checkpoint 的 `invalid_mode` 必须一致。
- `sparse` 的卷积按邻域有效像素数归一化，空邻域输出 0；用稠密算子实现，不加速。
- 精炼头的稀疏 anchor 始终取自**原始输入**深度，不受 adapter 变换影响。

---

## 5. 网络结构改进

### 5.1 三个独立开关

| 开关 | 取值 | 默认 | 实现 |
|---|---|---|---|
| `--multiscale` | `none` / `aspp` | `none` | 瓶颈后四分支多尺度上下文（1×1 + 空洞 1/2/3） |
| `--unet-skips` | 开 / 关 | 关 | 解码器四级融合 layer3/layer2/layer1/stem |
| `--refiner` | `none` / `cspn-lite` | `none` | CSPN-lite 空间传播精炼头 |

补充参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--prop-kernel` | `3` | CSPN-lite 邻域核，必须为奇数且 ≥3 |
| `--prop-steps` | `3` | 传播迭代轮数，≥1 |
| `--no-preserve-sparse` | 关闭 | 关闭传播后的观测点回填 |

结构约束：

- `--unet-skips` 只支持 `--decoder upproj`；
- `--refiner cspn-lite` 要求粗输出与输入空间尺寸一致；
- 三个改进全关时，前向和参数名与原始模型完全一致，旧 checkpoint 可严格加载；
- `model(x)` 仍返回深度张量，`model.forward_outputs(x)` 返回 `{"coarse", "refined"}`。

### 5.2 分阶段训练

| 参数 | 默认 | 说明 |
|---|---|---|
| `--init-checkpoint PATH` | 空 | 从主网络 checkpoint 开始新实验，严格检查结构 |
| `--refiner-only-epochs N` | `3` | 冻结主网络、只训精炼头的轮数 |
| `--refiner-lr` | `1e-3` | 冻结阶段学习率 |
| `--joint-lr` | `1e-4` | 联合微调 / 继续训练学习率 |
| `--resume PATH` | 空 | 完整续训，恢复优化器、阶段和 RNG 状态 |

- `--refiner` 开启且 `--refiner-only-epochs > 0` 时必须提供 `--init-checkpoint`，否则报错。
- 每阶段保存 `<stage>_best.pth.tar`；`best.pth.tar` 是整个新实验最优，不保证来自联合阶段。
- `scripts/ablate.py` 生成 12 组：4 组主网络（ms × skip 四种组合）+ 4 组精炼 + 4 组继续训练对照。

---

## 6. 实验目录命名

未显式指定 `--run-name` 时，目录名按顺序拼接：

```
{arch}_{decoder}_{modality}_s{num_samples}_{criterion}
_ms-{multiscale}_skip-{0|1}_ref-{refiner}_k{prop_kernel}_t{prop_steps}
_{invalid_mode}[_learned]
[_sp{sparsifier}][_dn{depth_noise_std}][_tp{translate_px}]
[_ls{lighting_std}][_cj{color_jitter}][_norm0][_geo0]_sd{seed}
```

条件：

- `_learned`：开启 `--learned-upsample`；
- `_sp{...}`：`--sparsifier` 不是 `uniform`；
- `_dn{...}`：`--depth-noise-std > 0`；
- `_tp{...}`：`--translate-px` 不是 20；
- `_ls{...}` / `_cj{...}`：`--lighting-std` / `--color-jitter` 不是默认值；
- `_norm0`：关闭 ImageNet 归一化；
- `_geo0`：关闭几何增广；
- `_sd{seed}`：始终出现。

目录已存在时追加时间戳，不覆盖旧实验；显式 `--run-name` 时完全使用指定名字。

---

## 7. 复现性约定

- 正式实验前先提交代码；`run_info.json` 记录 git commit 和 dirty 标记。
- 增广对比需固定 `--seed`、`--val-sampling-seed` 和 `--workers`。
- 建议每个配置跑 seed 0/1/2，报告均值与标准差；目录名已包含 `_sd{seed}`。
- 验证集稀疏点由样本索引 + `--val-sampling-seed` 固定，不受 epoch 或 worker 数影响。
- `evaluate.py` / `analyze.py` 强制关闭增广，评估结果与训练增广设置无关。

---

## 8. 快速命令索引

```bash
# 基线
LIGHTING_STD=0 TRANSLATE_PX=0 CRITERION=mse bash train.sh

# 数据增强消融
COLOR_JITTER=0 bash train.sh
GEOMETRIC_AUG=0 bash train.sh
LIGHTING_STD=0.1 bash train.sh
TRANSLATE_PX=0 bash train.sh
python -m scripts.train --depth-noise-std 0.05
python -m scripts.train --sparsifier dynamic_uniform
SEED=0 bash scripts/ablation/06_sampling/paper20.sh
SEED=0 bash scripts/ablation/06_sampling/paper50.sh
SEED=0 bash scripts/ablation/06_sampling/paper200.sh

# 损失函数
python -m scripts.train --criterion berhu
python -m scripts.train --criterion gradient
python -m scripts.train --criterion normal
python -m scripts.train --criterion log
python -m scripts.train --criterion scale_inv

# 解码器 / 输出头
python -m scripts.train --decoder deconv3
python -m scripts.train --decoder upconv
python -m scripts.train --decoder upproj
python -m scripts.train --learned-upsample

# 无效点
python -m scripts.train --invalid-mode sentinel --invalid-value -1.0
python -m scripts.train --invalid-mode mask
python -m scripts.train --invalid-mode sparse

# 网络结构
python -m scripts.train --multiscale aspp
python -m scripts.train --unet-skips
python -m scripts.train --refiner cspn-lite --init-checkpoint runs/<backbone>/best.pth.tar

# 实验矩阵
SEED=0 bash scripts/ablation/00_baseline/baseline.sh
SEED=0 bash scripts/ablation/01_loss/berhu.sh
DRY_RUN=1 SEED=0 bash scripts/ablation/03_upsampling/deconv3.sh
for f in scripts/ablation/0*/*.sh; do SEED=0 bash "$f"; done

python -m scripts.task2                        # TASK2 的 24 组上采样/无效点矩阵
python -m scripts.ablate --out-dir runs/ablations   # network-ablation 的 12 组结构矩阵
```
