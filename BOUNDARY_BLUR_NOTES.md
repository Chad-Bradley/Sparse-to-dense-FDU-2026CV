# 边界模糊问题记录与实验计划

> 记录日期：2026-12-01  
> 当前最终方案：**A+B+C（none + sparse + unet-skips），lr=0.02**  
> 状态：**现象已记录，尚未做边界量化实验；下面的实验均未运行。**

---

## 1. 当前基线

### 1.1 模型配置

```text
ResNet50 + upproj + RGBD + 严格 500 点
+ none（无几何增广 / 无 ColorJitter）
+ invalid-mode sparse
+ unet-skips
+ MSE + ImageNet 归一化 + no-Lighting + clip 1.0
+ lr=0.02, batch=8, 15 epoch
```

### 1.2 当前指标

| 项目 | 数值 |
|---|---:|
| 三 seed 训练 best（seed 0/1/2） | **0.1336 ± 0.0010** |
| seed 1 正式 evaluate（image） | **0.1331** |
| image AbsRel | 0.0243 |
| image δ1 | 0.9909 |
| pixel RMSE | 0.1569 |
| 课程 baseline（seed 0） | 0.1880 |
| 相对 baseline | 降低约 29.2% |

### 1.3 现有可视化文件

```text
results/ab_sens_lr02_sd1/eval/val/best.pth_refined/sample_000.png ... sample_007.png
results/ab_sens_lr02_sd1/eval/val/best.pth_refined/error_000.png ... error_007.png
results/ab_sens_lr02_sd1/eval/val/best.pth_refined/metrics.json
```

---

## 2. 现象描述

在最终模型的验证集可视化中，观察到：

- **物体交界处（桌沿、椅背、门框、物体轮廓）预测深度过渡偏平滑**；
- 前景/背景的深度边界没有 GT 那么锐利；
- 平坦区域整体正常，主要问题集中在深度不连续处；
- 目前是**视觉观察**，还没有用边界指标量化。

需要区分三种情况：

1. 真正的边界深度模糊；
2. 无纹理区域的块状/飞点伪影；
3. 只是 colormap 或双线性放大造成的视觉模糊。

在定量之前，不直接把原因归到某一个模块。

`[待填]` 选 2–3 张典型图，记录文件名和现象：

| 样例 | 文件 | 现象 | 备注 |
|---|---|---|---|
| 1 | `[待填]` | 边界模糊 / 飞点 / 无纹理 | |
| 2 | `[待填]` | | |
| 3 | `[待填]` | | |

---

## 3. 评价指标

后续所有边界实验统一报告：

| 指标 | 定义 | 用途 |
|---|---|---|
| 全局 image RMSE | 现有 evaluate 口径 | 防止整体退化 |
| 边界 RMSE | GT 深度梯度大于阈值的像素上的 RMSE | 主指标 |
| 平坦区域 RMSE | 非边界有效像素 RMSE | 辅助 |
| 边界 F1 / edge accuracy | 预测梯度与 GT 梯度的一致性 | 辅助 |
| 飞点率 | 预测值与局部中位数偏差过大的像素比例 | 防止 guided filter 产生飞点 |
| δ1 | 现有指标 | 全局稳定性 |

### 3.1 边界定义

建议用 GT 深度的 Sobel/差分梯度：

```text
boundary = |∇GT| > threshold
```

阈值需要固定并写入实验记录；不要每个实验单独调阈值。

### 3.2 现有工具

```bash
# 全局指标
python -m scripts.evaluate \
  --checkpoint runs/ablations/<run>/best.pth.tar

# 逐图诊断
python -u -m scripts.diagnose_val \
  --checkpoint runs/ablations/<run>/best.pth.tar \
  --topk 10 \
  --csv runs/ablations/<run>/per_image_best.csv

# 边界/纹理分桶
python -m scripts.analyze \
  --checkpoint runs/ablations/<run>/best.pth.tar
```

`analyze.py` 会输出 `boundary.csv` 和 `texture.csv`，是边界 RMSE 曲线的数据源。

---

## 4. 可能原因

按“可能性 × 改动成本”排序：

1. **最终输出分辨率低**：conv3 在 `128×160`，最后 bilinear 到 `228×304`，固定双线性会抹平边缘；
2. **MSE 对边界不敏感**：边界像素数量少，平坦区域主导 loss；
3. **没有显式梯度/法向约束**：模型只被要求深度值接近，没有被要求深度梯度接近；
4. **SkipFusion 也会平滑**：skip 特征先 1×1 投影再 bilinear，边界高频有损失；
5. **边界像素在训练中占比低**：随机 crop 经常落在平坦区域；
6. **深度 target 使用 nearest**：边界本身是阶梯状，模型可能倾向于平滑；
7. **训练预算**：15 epoch，best 有时在 12–14，可能没有完全收敛。

不是主要原因的：

- `none` 去掉几何增广：它提升了全局指标，不是边界模糊的直接原因；
- sparse adapter：它处理无效点，不直接平滑边界。

---

## 5. 实验计划

> 所有实验使用新的 run 前缀 `ab_edge_*`，不改动现有最终方案。  
> 每个实验只改一个因素，先量化再决定是否保留。

| ID | 优先级 | 实验 | 核心改动 | 预期 | 风险 | 状态 |
|---|---|---|---|---|---|---|
| E0 | P0 | 边界量化 | 用 `analyze.py` 统计边界/平坦 RMSE | 确认问题 | 无 | **已完成** |
| E1 | P0 | RGB guided filter | 后处理，不重训 | 快速改善边缘 | 可能产生 halo/飞点 | **已完成，未通过** |
| E2 | P1 | 边界加权 + 梯度辅助损失 | MSE + λ_g·Gradient + λ_e·EdgeWeighted | 边界更锐利 | 权重过大会伤全局 | **已完成，未通过** |
| R1 | P1 | robust BerHu boundary | MSE + λ·BerHu(boundary) | 降低尾部影响 | 可能忽略难边界 | **已完成，未通过** |
| R2 | P1 | top-k hard boundary | MSE + λ·top5% boundary MSE | 直接优化尾部 | 可能追 GT 噪声 | **已完成，未通过** |
| E3 | P1 | 边缘感知上采样 | 替换最后 bilinear 或加 edge-aware head | 输出更锐利 | 可能全局变差 | E3a/E3b 3ep 未通过 |
| E4 | P2 | Edge-gated SkipFusion | RGB 边缘 gate 控制 skip 融合 | 边界特征更强 | 结构改动较大 | 待做 |
| E5 | P2 | 轻量 CSPN/guided refiner | coarse depth + RGB 边界精炼 | 边界传播更好 | 额外参数/训练 | **E5a 完成，未通过** |
| E6 | P2 | 高分辨率 fine-tune | 256×320 或更高，短时间微调 | 细边界提升 | 显存/时间 | 待做 |
| E7 | P2 | 边界-focused crop | 提高边界 patch 采样比例 | 难例更多 | 改变数据分布 | 待做 |

### E0：边界量化（先做，代码已实现）

`scripts/analyze.py` 已增加固定阈值版本：

```bash
python -m scripts.analyze \
  --checkpoint runs/ablations/ab_sens_lr02_sd1/best.pth.tar \
  --boundary-threshold 0.05 \
  --boundary-thresholds 0.01,0.02,0.05,0.1,0.2
```

输出（在 checkpoint 目录下）：

```text
analysis/val/best.pth/boundary.csv              # 原分位数分桶
analysis/val/best.pth/texture.csv               # 原纹理分桶
analysis/val/best.pth/boundary_thresholds.csv   # 阈值扫描：边界/平坦 RMSE
analysis/val/best.pth/boundary_per_image.csv    # 默认阈值下 654 张逐图指标
analysis/val/best.pth/boundary_summary.json     # 默认阈值汇总
```

`boundary_thresholds.csv` 关键列：

```text
threshold, boundary_ratio,
boundary_rmse, boundary_absrel, boundary_mae,
flat_rmse, flat_absrel, flat_mae,
global_rmse, global_absrel,
image_boundary_rmse_mean/std, image_flat_rmse_mean/std
```

默认阈值 0.05 是 Sobel 深度梯度（米/像素量级）；扫描 0.01–0.2 是为了避免
阈值选择影响结论。若边界 RMSE 明显高于 flat RMSE，再选最合适的阈值写入报告。

### E0.1 结果（2026-12-01，`ab_sens_lr02_sd1`，已定稿）

全局 pixel RMSE **0.1569**，image RMSE **0.1331**。

**主定义：GT 梯度的 top 10%**（`boundary.csv` 第 9 桶，10 bins）：

| 定义 | 边界像素占比 | boundary RMSE | flat/bottom RMSE | boundary/flat | boundary AbsRel |
|---|---:|---:|---:|---:|---:|
| **top 10% 梯度** | 10.00% | **0.3950** | 0.1002（bottom 90%） | **3.94×** | 0.0696 |
| 固定阈值 0.3 | 13.98% | 0.3484 | 0.0943 | 3.70× | 0.0583 |
| 固定阈值 0.5 | 8.24% | 0.4239 | 0.1034 | 4.10× | 0.0768 |
| 固定阈值 1.0 | 4.16% | 0.5346 | 0.1152 | 4.64× | 0.1055 |

逐图（threshold=0.5，n=654）：

```text
boundary RMSE: mean 0.3226 ± 0.1554, median 0.2869, p90 0.5280, max 1.1359
flat RMSE:     mean 0.0944 ± 0.0503, median 0.0798
boundary 占比: mean 8.24%, median 6.66%, p90 15.66%
```

单图最差（0-based validation index）：

```text
342: boundary RMSE 1.136, global 0.552
380: 1.026, 0.325
10:  1.020, 0.406
184: 1.005, 0.457
217: 0.912, 0.258
```

结论：

- 边界 RMSE 是平坦区域的 **3.9–4.6 倍**，边界误差非常明显；
- 之前 threshold=0.05 覆盖 66% 像素，定义过宽，**不用于报告**；
- top 10% 是主定义，固定阈值 0.5 作为敏感性；两者结论一致；
- 全局 image RMSE 0.1331 被 90% 的平坦像素稀释，单看全局指标会低估边界问题。

**决策**：E0 完成。报告里同时给“全局 RMSE + 边界 top 10% RMSE”。
下一步做 E1（guided filter，零训练）和 E2（边界损失微调）。

### E0.2 边界误差分布 / 尾部贡献（已完成）

结果文件：

```text
runs/results/ab_sens_lr02_sd1/val/best.pth/boundary_error_distribution.json
```

boundary threshold=0.5，n=3,733,379 个边界像素：

```text
mean_abs 0.2513
RMSE     0.4239
max_abs  7.3709

p50   0.1413
p90   0.5895
p95   0.8657
p99   1.6927
p99.9 3.1431

top 0.1% 平方误差贡献  8.5%
top 0.5%              22.5%
top 1%                32.3%
top 5%                63.0%

|error| > 0.05m: 79.4%
|error| > 0.10m: 61.6%
|error| > 0.20m: 37.8%
|error| > 0.50m: 12.9%
```

结论：

- **明显是尾部主导**：top 1% 贡献 32%，top 5% 贡献 63%；
- p99 已经到 1.69m，max 7.37m，RMSE 被少数极端边界像素拉高；
- 普通边界加权 MSE 改不动这个尾部，这与 E2 的结果一致；
- 下一步值得做 **robust boundary loss / top-k hard-example loss**，
  但要注意极端像素可能本身就是不可学的 GT 噪声，不能只追 RMSE。

建议第一轮：

```text
R1: MSE(flat+all) + λ_b · BerHu(boundary)
R2: MSE(all) + λ_b · top-5% boundary MSE
```

### E0.3 robust boundary loss（代码已实现，待运行）

`MaskedRobustBoundaryLoss` 已加入 `s2d/losses.py`：

- `berhu`：边界像素用 BerHu，`c=0.5m`；
- `topk`：取每 batch 边界误差最大的 5%，只对这部分算平方损失。

运行：

```bash
export S2D_RUNS=/root/DZQ/CV/s2d_baseline/runs_big
export CKPT="$S2D_RUNS/ablations/ab_sens_lr02_sd1/best.pth.tar"

SEED=0 bash scripts/ablation/10_robust/berhu.sh
SEED=0 bash scripts/ablation/10_robust/topk.sh
```

默认：

```text
EPOCHS=3
LR=1e-4
BerHu:  WEIGHT=0.05, C=0.5
Top-k:  WEIGHT=0.01, TOPK=0.05
```

控制组仍是 `ab_edge_ft_control_sd0`（image 0.1325 / boundary 0.4223）。

验收和 E2 一样：boundary RMSE 降 ≥5%，image 退化 ≤0.002，
flat/outlier 不变差。如果一阶权重没有效果，再扫：

```text
BerHu WEIGHT: 0.02 / 0.1 / 0.2
Top-k WEIGHT: 0.005 / 0.02 / 0.05
```

对照仍是 E2 的 `ab_edge_ft_control_sd0`。

### E0.3.1 结果（2026-12-04，R1/R2）

| run | image RMSE | boundary RMSE | Δ boundary | flat RMSE | outlier |
|---|---:|---:|---:|---:|---:|
| control | **0.1325** | **0.4223** | — | **0.1028** | 0.6140 |
| BerHu w=0.05 | 0.1325 | 0.4221 | −0.05% | 0.1028 | 0.6140 |
| top-k w=0.01 | 0.1333 | 0.4207 | −0.38% | 0.1048 | 0.6193 |

结论：

- **BerHu 几乎完全没变化**：boundary −0.05%，image/flat 持平；
- **top-k 只把 boundary 降 0.38%**，但 image +0.0008、flat +2.0%、
  outlier 变差；
- 远低于 5% 验收，**R1/R2 都拒绝**；
- 这说明 E0.2 的尾部不是简单“损失权重”能修的：
  极端边界像素可能对应 GT 噪声、遮挡歧义或不可见区域，
  top-k 会让模型去追这些不可学目标，反而伤平坦区域。

**结论：损失函数方向到此为止**，不再扫 BerHu/top-k 权重。
下一步应转向 E5 refiner、E3b 长训练或 E6 高分辨率训练。

### E1：RGB guided filter（已完成，未通过）

- 用 RGB 灰度图作为 guide，对预测深度做 guided filter；
- 不重训，直接对验证集输出做后处理；
- 扫 radius = 4/8/16，eps = 1e-4/1e-3/1e-2；
- 报告 image/pixel 指标、boundary/flat RMSE、边界 outlier 率、负值率。

**为什么**：输出最后一步是 bilinear，RGB 边缘可以提供高频引导；这是最低成本验证。

**风险**：在深度边界与 RGB 边缘不一致处（透明/反光/无纹理）可能产生 halo
或新的飞点，所以同时看 `boundary_outlier_rate` 和 `negative_rate`。

运行：

```bash
python -m scripts.eval_guided_filter \
  --checkpoint runs/ablations/ab_sens_lr02_sd1/best.pth.tar \
  --radii 4,8,16 \
  --eps 1e-4,1e-3,1e-2 \
  --boundary-threshold 0.5
```

输出：

```text
guided_filter/val/best.pth/guided_filter_sweep.csv
guided_filter/val/best.pth/guided_filter_summary.json
```

`guided_filter_sweep.csv` 字段：

```text
name, radius, eps,
image_rmse, image_absrel, image_mae, image_lg10,
image_delta1/2/3,
pixel_rmse, pixel_absrel,
boundary_ratio, boundary_rmse, boundary_absrel, boundary_mae,
flat_rmse, flat_absrel, flat_mae,
image_boundary_rmse_mean/std,
boundary_outlier_rate, negative_rate
```

验收标准：`boundary_rmse` 至少下降 5%，`image_rmse` 不退化超过 0.002，
`boundary_outlier_rate` / `negative_rate` 不变差。若满足，E1 保留；否则进入 E2。

### E1.1 结果（2026-12-01，`ab_sens_lr02_sd1`）

threshold=0.5；baseline 与 E0 完全一致。

| 方案 | image RMSE | Δ image | boundary RMSE | Δ boundary | flat RMSE | outlier rate |
|---|---:|---:|---:|---:|---:|---:|
| baseline | **0.1331** | — | **0.4239** | — | **0.1034** | 0.6161 |
| gf r=4, eps=1e-4 | 0.1353 | +0.0021 | 0.4170 | −1.6% | 0.1101 | 0.6192 |
| gf r=4, eps=1e-3 | 0.1358 | +0.0026 | 0.4179 | −1.4% | 0.1106 | 0.6226 |
| gf r=8, eps=1e-4 | 0.1546 | +0.0215 | 0.4530 | +6.9% | 0.1328 | 0.6601 |
| gf r=16, eps=1e-4 | 0.2069 | +0.0737 | 0.5460 | +28.8% | 0.1934 | 0.7306 |

结论：

- 最好的一组（r=4, eps=1e-4）只把 boundary RMSE 降低 **1.6%**，
  同时 image RMSE 退化 **+0.0021**、flat RMSE 退化 **+6.5%**；
- 所有 r=8/16 都明显变差；
- `boundary_outlier_rate` 没有改善（0.616 → 0.619）；
- 不满足“boundary −5%、image +≤0.002”的验收标准，**E1 拒绝**；
- 说明边界误差不是简单的“输出高频不足”，guided filter 这种后处理无法解决，
  需要从训练信号/结构入手。

另外，baseline 在 threshold=0.5 的边界像素里有 **61.6%** 的绝对误差 > 0.1m，
边界问题比全局 RMSE 看起来严重得多。

### E2：边界加权 + 梯度辅助损失（代码已实现，待运行）

损失：

```text
score = Sobel(GT)
edge  = (GT > 0) & (score >= 0.5)

w = 1 + λ_e · 1[edge]
L = Σ w·(pred-GT)² / Σ w + λ_g · |∇pred - ∇GT|₁
```

- `λ_e`：边界像素额外权重；
- `λ_g`：梯度辅助项权重；
- 除以 `Σw` 保持 loss 量级，避免 λ_e 同时改变学习率效果；
- 只微调 3–5 epoch，从 `ab_sens_lr02_sd1/best.pth.tar` 出发，lr=1e-4。

第一轮四个 run：

```bash
SEED=0 bash scripts/ablation/08_boundary/control.sh
SEED=0 bash scripts/ablation/08_boundary/edge.sh
SEED=0 bash scripts/ablation/08_boundary/gradient.sh
SEED=0 bash scripts/ablation/08_boundary/edge_gradient.sh
```

对应：

| 脚本 | λ_e | λ_g | run |
|---|---:|---:|---|
| `control.sh` | 0 | 0 | `ab_edge_ft_control_sd0` |
| `edge.sh` | 1.0 | 0 | `ab_edge_ft_e1_g0_sd0` |
| `gradient.sh` | 0 | 0.1 | `ab_edge_ft_e0_g0.1_sd0` |
| `edge_gradient.sh` | 1.0 | 0.1 | `ab_edge_ft_e1_g0.1_sd0` |

可用环境变量覆盖：

```bash
SEED=0 EPOCHS=3 LR=1e-4 EDGE_WEIGHT=2.0 GRAD_WEIGHT=0.1 \
  bash scripts/ablation/08_boundary/edge_gradient.sh
```

输出：

```text
runs/ablations/ab_edge_ft_*/
├── config.json
├── boundary_loss.json
├── run_info.json
├── metrics.csv
├── summary.json
├── last.pth.tar
├── best.pth.tar           # 按 image RMSE
└── best_boundary.pth.tar  # 按 boundary RMSE
```

`metrics.csv` 每个 epoch 同时记录：

```text
train_loss / train_rmse / train_absrel
val_rmse / val_absrel / val_mae / val_lg10 / val_delta1/2/3
boundary_rmse / boundary_absrel / boundary_mae
flat_rmse / boundary_ratio / boundary_outlier_rate
```

**为什么**：之前 `gradient` / `normal` 单独作为 criterion 会塌缩（RMSE 2.95、δ1≈0），
但它们作为辅助项可以补充边界监督；MSE 仍负责绝对深度。

**验收**：相对 `control`，boundary RMSE 下降 ≥5%，image RMSE 退化 ≤0.002，
flat RMSE 不退化超过 5%，outlier rate 不变差；通过后再补 seed 1/2。

### E2.1 结果（2026-12-02，四个 run 已完成）

参考：原始最终方案 image 0.1331 / boundary 0.4239；control 是
plain MSE 微调 3 epoch。

| run | λ_e | λ_g | image RMSE | Δ image | boundary RMSE | Δ boundary | flat RMSE | outlier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 0 | 0 | **0.1325** | — | **0.4223** | — | **0.1028** | 0.6140 |
| edge | 1.0 | 0 | 0.1328 | +0.0003 | 0.4208 | −0.36% | 0.1037 | 0.6158 |
| gradient | 0 | 0.1 | 0.1326 | +0.0001 | 0.4225 | +0.05% | 0.1028 | 0.6150 |
| edge + gradient | 1.0 | 0.1 | 0.1328 | +0.0003 | 0.4210 | −0.32% | 0.1037 | 0.6167 |

结论：

- **E2 不通过**：最好的 edge 组也只把 boundary RMSE 降 **0.36%**，
  远低于验收要求的 5%；
- image RMSE 相对 control 退化约 +0.0003，虽在 0.002 容差内，
  但换来的边界收益可以忽略；
- flat RMSE 反而 +0.9%，outlier 也略差；
- 四个 run 的 best epoch 都是 3（最后一轮），说明 3 epoch 还没完全收敛；
  但 control 与 edge 的差距只有 0.0003，延长训练不太可能补到 5%；
- 说明“边界加权 MSE + 小梯度项”在 3 epoch / λ_e=1 下**不足以改变边界**。

如果还要继续 E2，建议只做一个小规模二轮：

```text
λ_e=2.0，λ_g=0.1，5 epoch；对照 control 5 epoch
```

但优先级应低于 E3（边缘感知上采样）或 E5（refiner），因为 E1/E2 都表明
后处理和小损失权重改不动这个边界误差。

### E3a：边缘感知全分辨率残差头（已实现，待运行）

在现有 `coarse → bilinear` 之后加一个 zero-init 残差头：

```text
D0 = bilinear(conv3(decoder))       # 228×304
E  = Sobel(gray(RGB))
R  = Conv([RGB, D0, E])             # 3→16→1
D  = D0 + R
```

- 最后一层零初始化，初始输出严格等于 D0，不破坏 0.1331；
- 只有约几万参数；
- 输入是 RGB、coarse depth、RGB 边缘；
- 先训 head 1 epoch，再联合微调 2 epoch。

代码：

```text
s2d/models/edge_head.py
s2d/models/sparse2dense.py       # 新增 edge_head 分支
s2d/config.py                    # edge_residual / edge_residual_hidden
scripts/finetune_edge.py
scripts/ablation/09_edge/e3a.sh
```

运行：

```bash
export S2D_RUNS=/mnt/sdc18t/dzq/runs
export CKPT=/root/DZQ/CV/s2d_baseline/runs/ablations/ab_sens_lr02_sd1/best.pth.tar

SEED=0 bash scripts/ablation/09_edge/e3a.sh
```

默认：

```text
EPOCHS=3
HEAD_ONLY_EPOCHS=1
LR=1e-4
HIDDEN=16
```

控制组沿用 E2 的：

```text
ab_edge_ft_control_sd0
```

因为 E2 control 也是同样的 3 epoch / lr=1e-4 / plain MSE，只是没有 edge head。
如果觉得不够严格，可以再跑一次：

```bash
python -u -m scripts.finetune_edge \
  --checkpoint "$CKPT" \
  --out-dir "$S2D_RUNS/ablations" \
  --no-edge-residual \
  --epochs 3 --lr 1e-4 --seed 0 \
  --run-name ab_edge_ft_control_e3_sd0
```

输出：

```text
$S2D_RUNS/ablations/ab_edge_head_e3a_sd0/
├── config.json
├── metrics.csv
├── summary.json
├── best.pth.tar
├── best_boundary.pth.tar
└── last.pth.tar
```

验收和 E2 一样：相对 control，boundary RMSE 降 ≥5%，image 退化 ≤0.002，
flat/outlier 不变差。

### E3a.1 结果（2026-12-03，`ab_edge_head_e3a_sd0`）

control 是 E2 的 `ab_edge_ft_control_sd0`（3 epoch plain MSE）。

| run/epoch | image RMSE | Δ image | boundary RMSE | Δ boundary | flat RMSE | outlier |
|---|---:|---:|---:|---:|---:|---:|
| control | 0.1325 | — | 0.4223 | — | 0.1028 | 0.6140 |
| E3a epoch 1（head-only） | **0.1314** | **−0.0011** | **0.4217** | **−0.15%** | **0.1017** | 0.6058 |
| E3a epoch 2（joint） | 0.1378 | +0.0053 | 0.4270 | +1.1% | 0.1090 | 0.6370 |
| E3a epoch 3（joint） | 0.1325 | 0.0000 | 0.4218 | −0.12% | 0.1028 | 0.6130 |
| **E3a head-only 5ep（best ep5）** | **0.1314** | **−0.0011** | **0.4215** | **−0.20%** | **0.1017** | **0.6055** |

结论：

- **head-only 5 epoch 是最好的一组**：image 0.1314，boundary 0.4215，
  flat 0.1017，outlier 0.6055；
- 但 boundary 只降 **0.20%**，远低于 5% 验收；
- 第 1 epoch 已经接近饱和，后面只降 0.05%；联合微调还会变差；
- E3a 对全局有一点点帮助（image −0.0011），但**没有解决边界问题**；
- 停止 E3a，不再扫 head-only / joint 组合。

下一步转 **E3b（多一级 decoder 到 256×320）** 或 **E5（refiner）**。

### E3b：高分辨率 decoder（已完成，3-epoch 未通过）

在现有 decoder 后加一级 `UpProjModule(64→32)`：

```text
decoder: 64×128×160
extra_up: 32×256×320
conv3_hr: 32→1
bilinear: 1×228×304
```

- 从最终 checkpoint 出发；
- 新模块随机初始化；
- `HEAD_ONLY_EPOCHS=0`，全模型低 lr 联合微调 3 epoch；
- 控制组仍是 `ab_edge_ft_control_sd0`。

运行：

```bash
export S2D_RUNS=/root/DZQ/CV/s2d_baseline/runs_big
export CKPT="$S2D_RUNS/ablations/ab_sens_lr02_sd1/best.pth.tar"

SEED=0 bash scripts/ablation/09_edge/e3b.sh
```

### E3b.1 结果（2026-12-04，`ab_edge_highres_e3b_sd0`）

| run/epoch | image RMSE | boundary RMSE | flat RMSE | outlier |
|---|---:|---:|---:|---:|
| control | **0.1325** | **0.4223** | **0.1028** | 0.6140 |
| E3b epoch 1 | 0.2138 | 0.4989 | 0.1876 | 0.7368 |
| E3b epoch 2 | 0.1727 | 0.4595 | 0.1448 | 0.6921 |
| E3b epoch 3 | **0.1567** | **0.4442** | **0.1276** | **0.6654** |

结论：

- E3b 3 epoch 全面差于 control（image +0.024，boundary +5.2%），
  **不通过**；
- 但 best epoch 是 3（最后一轮），训练 loss 从 3.99 快速降到 0.036，
  说明 **新 decoder 还在收敛，3 epoch 不足**；
- 这不是“高分辨率 decoder 无效”的证据，而是“随机初始化新 decoder +
  3 epoch 微调”这个协议不成立；
- 若继续 E3b，需要：
  1. 10–15 epoch 训练；
  2. 对应同长度的 control；
  3. 或者先冻结 base、只训 `extra_up/conv3_hr` 若干 epoch，再联合。
- 当前优先级建议低于 E5：E3a 已证明小残差头不够，E3b 需要更长训练才能判断。

验收（如果继续）：相对 control，boundary RMSE 降 ≥5%，image 退化 ≤0.002，
flat/outlier 不变差。

### E4：Edge-gated SkipFusion

### E4：Edge-gated SkipFusion

- 用 RGB 梯度或浅层特征生成 edge gate；
- gate 控制 skip 特征与 decoder 特征的融合权重；
- 边界处更依赖高分辨率 skip，平坦区域更依赖深层语义。

**为什么**：当前 SkipFusion 的 skip 也经过 bilinear，边界高频有损失；gate 可以让融合更有选择性。

### E5a：CSPN-lite refiner（代码已实现，待运行）

在最终 A+B+C 的 coarse depth 后接现有 CSPN-lite：

```text
coarse depth + decoder feature + sparse + sparse mask
→ 3×3 邻域 8 个 affinity
→ 3 步传播
→ refined depth
```

训练分两阶段：

```text
3 epoch refiner-only（冻结 backbone，refiner_lr=1e-3）
5 epoch joint（joint_lr=1e-4）
```

控制组：从同一最终 checkpoint 多训 5 epoch，不加 refiner。

运行：

```bash
export S2D_RUNS=/root/DZQ/CV/s2d_baseline/runs_big
export INIT_CKPT="$S2D_RUNS/ablations/ab_sens_lr02_sd1/best.pth.tar"

SEED=0 bash scripts/ablation/11_refiner/e5_refiner.sh
SEED=0 bash scripts/ablation/11_refiner/e5_control.sh
```

输出：

```text
$S2D_RUNS/ablations/ab_edge_refiner_e5_sd0/
$S2D_RUNS/ablations/ab_edge_refiner_e5_control_sd0/
```

验收：相对 control，boundary RMSE 降 ≥5%，image 退化 ≤0.002，
flat/outlier 不变差。

**为什么**：CSPN 的本质是用邻域/稀疏 anchor 传播深度；之前 CSPN-lite 从 baseline
出发全局只提升 0.0027，但这次从最终方案出发，并且专门看 boundary RMSE。

### E5a.1 结果（2026-12-07，image 部分）

| run | best epoch | image RMSE | AbsRel | δ1 |
|---|---:|---:|---:|---:|
| control | 4 | 0.132384 | 0.02410 | 0.99091 |
| CSPN-lite refiner | 4 | **0.131696** | 0.02372 | 0.99100 |

boundary 分析（threshold=0.5）：

| 指标 | control | CSPN-lite | Δ |
|---|---:|---:|---:|
| image RMSE | 0.1324 | **0.1317** | −0.52% |
| boundary RMSE | 0.4228 | **0.4216** | −0.28% |
| flat RMSE | 0.1027 | **0.1021** | −0.66% |
| boundary AbsRel | 0.07674 | 0.07614 | −0.8% |

- refiner 的 image/boundary/flat 都略好，但 **boundary 只降 0.28%**；
- 远低于 5% 验收，**E5a 拒绝**；
- refiner-only 3 epoch 从 0.13278 到 0.13250；joint epoch4 到 0.13170，
  之后回升；best epoch 4；
- E5a 和 E3a 的收益都在 0.3–0.5% 量级，说明这些轻量边界模块只能微调，
  不能解决边界尾部。

### E6：高分辨率 fine-tune

- 从当前 best checkpoint 出发，在 256×320 或 240×320 上短时间微调；
- 不从头训练。

**为什么**：当前最细预测是 128×160，边界定位精度天然受限；提高分辨率是最直接的办法。

### E7：边界-focused crop

- 训练时提高包含强深度梯度的 patch 比例；
- 或对边界像素给更高采样权重。

**为什么**：边界像素占比低，随机 crop 经常采到平坦区域；难例采样比全局加权更直接。

---

## 6. 实验记录模板

每个实验复制下面模板：

```text
### E? 名称

- 日期：
- run 名：
- 起点 checkpoint：
- 改动：
- 训练配置：
- 全局 image RMSE：
- 边界 RMSE：
- 平坦 RMSE：
- 飞点率：
- δ1：
- 结论：保留 / 放弃 / 继续调
- 备注：
```

### 6.1 结果汇总表

| ID | run | 全局 RMSE | 边界 RMSE | 平坦 RMSE | 飞点率 | δ1 | 结论 |
|---|---|---|---:|---:|---:|---:|---:|---|
| E0 | `ab_sens_lr02_sd1` | 0.1569 pixel / 0.1331 image | 0.3950（top10%）；0.4239 @0.5 | 0.1002（bottom90%）；0.1034 @0.5 | — | 0.9909 | 边界/平坦 3.9–4.6×，边界误差确认 |
| E1 | `ab_sens_lr02_sd1`（gf r4/e1e-4） | 0.1353 | 0.4170 | 0.1101 | 0.6192 | 0.9904 | boundary 仅 −1.6%，全局 +0.0021，拒绝 |
| E2 | `ab_edge_ft_e1.0_g0_sd0`（best edge） | 0.1328 | 0.4208 | 0.1037 | 0.6158 | 0.9909 | boundary 仅 −0.36%，未达 5%，拒绝 |
| R1 | `ab_edge_ft_robust_berhu_w0.05_sd0` | 0.1325 | 0.4221 | 0.1028 | 0.6140 | 0.9910 | boundary −0.05%，拒绝 |
| R2 | `ab_edge_ft_robust_topk_w0.01_sd0` | 0.1333 | 0.4207 | 0.1048 | 0.6193 | 0.9907 | boundary −0.38%，flat/outlier 变差，拒绝 |
| E3a | `ab_edge_head_e3a_sd0_1`（head-only 5ep） | 0.1314 | 0.4215 | 0.1017 | 0.6055 | 0.9909 | boundary 仅 −0.20%，未达 5%，拒绝 |
| E3b | `ab_edge_highres_e3b_sd0`（3ep） | 0.1567 | 0.4442 | 0.1276 | 0.6654 | 0.9867 | 新 decoder 未收敛，3ep 全面变差 |
| E5a | `ab_edge_refiner_e5_sd0` | 0.1317 | 0.4216 | 0.1021 | — | 0.9910 | boundary −0.28%，未达 5%，拒绝 |
| E4 | 待做 | | | | | | |
| E6 | 待做 | | | | | | |
| E7 | 待做 | | | | | | |

---

## 7. 接受/放弃规则

一个边界改进只有在满足下面条件时才考虑替换最终方案：

1. **边界 RMSE 明显下降**（建议至少 5%）；
2. **全局 image RMSE 不退化**，或退化不超过 0.002；
3. **δ1 不下降**；
4. **飞点率不变差**；
5. 在至少 2 个 seed 上方向一致（如果只做单 seed，报告里注明）。

否则只作为“探索性实验”写入报告，不进入最终方案。

---

## 8. 进度日志

### 2026-12-01

- 最终方案确认为 A+B+C + lr=0.02；
- 三 seed 训练 best：0.1336 ± 0.0010；
- seed 1 正式 evaluate：image RMSE 0.1331 / AbsRel 0.0243 / δ1 0.9909；
- 观察：验证集可视化中物体交界处偏模糊；
- 建立本记录，E1–E7 尚未开始；
- E0 代码已实现并完成：`scripts/analyze.py` 增加
  `--boundary-threshold` / `--boundary-thresholds`，输出
  `boundary_thresholds.csv`、`boundary_per_image.csv`、`boundary_summary.json`；
- E0 最终定义：GT 梯度 top 10% 为边界；
  boundary RMSE **0.3950** vs bottom 90% **0.1002（3.94×）**；
  固定阈值 0.5 下 boundary RMSE 0.4239、占比 8.24%、约为 flat 的 4.10×；
- 结论：边界误差确认，全局 image RMSE 0.1331 被平坦区域稀释；
- E1 代码已实现并跑完：`s2d/postprocess.py` + `scripts/eval_guided_filter.py`，
  输出 `guided_filter_sweep.csv`、`guided_filter_summary.json`；
- E1 最好组 r=4/eps=1e-4：boundary RMSE 0.4239→0.4170（−1.6%），
  image RMSE 0.1331→0.1353（+0.0021），flat +6.5%，outlier 未改善；
  不满足验收标准，**E1 拒绝**；
- E2 代码已实现：`MaskedBoundaryLoss` + `scripts/finetune_boundary.py`
  + `scripts/ablation/08_boundary/{control,edge,gradient,edge_gradient}.sh`；
  每个 epoch 记录 boundary/flat/outlier，支持 `best_boundary.pth.tar`；
- E2 四个 run 已完成：
  control 0.1325 / boundary 0.4223；
  edge 0.1328 / 0.4208（−0.36%）；
  gradient 0.1326 / 0.4225（+0.05%）；
  edge+gradient 0.1328 / 0.4210（−0.32%）；
- 最好 edge 组 boundary 只降 0.36%，flat +0.9%，outlier 变差；
  远低于 5% 验收，**E2 拒绝**；
- 下一步：如果继续边界方向，优先 E3（边缘感知上采样）或 E5（refiner）；
  E2 的二轮（λ_e=2、5 epoch）优先级较低；
- E3a 代码已实现并跑完 seed 0：`ab_edge_head_e3a_sd0`；
- E3a 3 epoch：最好的是 epoch 1（head-only），image 0.1314，boundary 0.4217；
- E3a head-only 5 epoch（`ab_edge_head_e3a_sd0_1`）：image 0.1314，
  boundary 0.4215（−0.20%），flat 0.1017，outlier 0.6055；
- 联合微调反而变差；head-only 第 1 epoch 后基本饱和；
- 结论：E3a 对全局略有帮助（image −0.0011），但**没有解决边界问题**，
  boundary 只降 0.20%，远低于 5%；
- 停止 E3a，下一步转 E3b（高分辨率 decoder）或 E5（refiner）；
- E3b 代码已实现并跑完 3 epoch：`ab_edge_highres_e3b_sd0`；
- 结果：image 0.1567，boundary 0.4442，flat 0.1276，outlier 0.6654，
  全面差于 control（0.1325 / 0.4223）；
- 但 best epoch=3（最后一轮），训练 loss 从 3.99 快速下降，
  说明新 decoder 还在收敛，3 epoch 不足以判断架构；
- 若继续 E3b，需要 10–15 epoch + 同长度 control；
  否则优先转 E5（refiner）。
- E0.2 代码已实现并跑完：`boundary_error_distribution.json`；
- 结果：top 1% 边界像素贡献 32.3% 平方误差，top 5% 贡献 63.0%；
  p99=1.69m，max=7.37m，说明 RMSE 被尾部主导；
- 这是 E2 平均加权失效的解释；下一步测试 robust boundary loss /
  top-5% hard-example loss；
- R1/R2 已完成：
  BerHu w=0.05：image 0.1325，boundary 0.4221（−0.05%），flat 持平；
  top-k w=0.01：image 0.1333，boundary 0.4207（−0.38%），flat +2%，outlier 变差；
- 两组都未达 5%，**R1/R2 拒绝**；
- 结论：尾部不是简单损失加权能修的，top-k 可能在追 GT 噪声；
- 损失函数方向停止，下一步转 E5 refiner / E3b 长训练 / E6 高分辨率；
- E5a 已完成：control 0.1324 / boundary 0.4228；
  CSPN-lite 0.1317 / 0.4216（image −0.52%，boundary −0.28%）；
- boundary 远低于 5%，**E5a 拒绝**；
- E1/E2/E3a/E5 都只带来 <1% 的边界改善，轻量后处理/小模块方向结束。

### 2026-11-30

- lr=0.02 三个 seed 完成：0.1348 / 0.1331 / 0.1330；
- 确认 lr=0.02 优于 lr=0.01 的 0.1450。

### 2026-11-24

- P3 论文协议 20/50/200 完成：0.3583 / 0.2870 / 0.2214；
- 与论文 0.351 / 0.281 / 0.230 的差距为 +2.1% / +2.1% / −3.7%。

---

## 9. 相关文件

- 实验报告大纲：`EXPERIMENT_REPORT_OUTLINE.md`
- 结果汇总：`RESULTS_SUMMARY.md`
- 评估脚本：`scripts/evaluate.py`
- 诊断脚本：`scripts/diagnose_val.py`
- 边界/纹理分析：`scripts/analyze.py`
- 最终模型可视化：
  `results/ab_sens_lr02_sd1/eval/val/best.pth_refined/`
- 最终模型配置：
  `results/ab_sens_lr02_sd1/config.json`
