# 实验报告写作建议

这份指南针对本仓库的 Sparse-to-Dense 课程项目，重点解决一个常见困惑：

> 我的 baseline、PyTorch 原版、论文三方配置都不一样，结果对不上怎么办？

结论：**不要把三套协议混在一张表里比。** 先说明每套协议各自的用途，
再分别报告“实现正确性”“课程 baseline 消融”“论文协议参考”。

---

## 1. 先区分四套协议

| 编号 | 用途 | 典型配置 | 参考数值 |
|---|---|---|---|
| P0 | 证明实现和 PyTorch 原版一致 | resnet50 + deconv3 + rgbd + 500 Bernoulli，无归一化/Lighting，l1，15/8，lr ×0.1，无裁剪 | 上游 500 点约 **RMSE 0.220** |
| P1 | 证明和 `s2d_repro` 前身一致 | resnet50 + upproj + rgbd + 严格 500，归一化 + Lighting，l1，15/8，lr ×0.1 | `s2d_repro` **RMSE 0.2159 / AbsRel 0.0448 / δ1 0.9749** |
| P2 | 课程主 baseline，所有消融的参照 | resnet50 + upproj + rgbd + 严格 500，归一化 + **no-Lighting**，**MSE**，clip 1.0，15/8，lr ×0.1 | 不作为论文复现，只做同协议对照 |
| P3 | 和论文表格对照 | 20/50/200 点，Lua 采样 `p=N/(H·W)`，Lighting，Nesterov，lr ×0.2，20/16，RGB bicubic、深度 nearest | 论文 RGBd 20/50/200：0.351 / 0.281 / 0.230 |

说明：

- P0 的“500 点”来自 `s2d_repro` 记录的上游对照实验；
  原版仓库的默认值是 resnet18 + deconv2 + rgb + 0 点，
  **不能拿默认值去对 0.220**。
- P1 是 `s2d_repro` 自己的 baseline，和 P0 不是同一套预处理/解码器。
- P2 是课程要求，和 P0/P1/P3 都不同，**不要求和论文数字一致**。
- P3 才是最接近论文表格的配置，但仍可能因数据版本、ColorJitter、
  评估细节和随机性产生差异。

---

## 2. 推荐报告结构

### 第 1 章 任务与数据

- NYU Depth V2：训练 47,584 张同步帧，测试/验证 654 张官方标注图；
- 输入 RGB + 稀疏深度，输出 228×304 稠密深度；
- 深度 0 = 无效，不参与损失/指标；
- 指标：RMSE、AbsRel、MAE、lg10、δ1/δ2/δ3；
- 聚合口径：默认 `image`（先按图算再平均，与原始 Lua baseline 对齐）；
  可同时报告 `pixel`，但不要混用。

### 第 2 章 实验协议

放一张“协议对比表”，明确每一项设置：

| 项目 | P0 PyTorch 原版 | P1 s2d_repro | P2 课程 baseline | P3 论文/Lua |
|---|---|---|---|---|
| 主干 | resnet50 | resnet50 | resnet50 | resnet50 |
| 解码器 | deconv3 | upproj | upproj | upproj |
| 模态 | rgbd | rgbd | rgbd | rgbd |
| 稀疏点 | 500，Bernoulli | 500，严格 | 500，严格 | 20/50/200，Bernoulli `N/(H·W)` |
| RGB 预处理 | 仅 `/255` | 归一化 + Lighting | 归一化，no-Lighting | 归一化 + Lighting |
| 缩放/旋转 | 250·s，±5° | 250·s，±5° | 250·s，±5° | 240·s，±2.5° |
| Resize 插值 | nearest | nearest | nearest | RGB bicubic，深度 nearest |
| 优化器 | SGD，无 Nesterov | SGD，无 Nesterov | SGD，无 Nesterov | SGD + Nesterov |
| lr 衰减 | ×0.1 / 5 epoch | ×0.1 / 5 epoch | ×0.1 / 5 epoch | ×0.2 / 5 epoch |
| epoch / batch | 15 / 8 | 15 / 8 | 15 / 8 | 20 / 16 |
| 损失 | l1 | l1 | MSE | MSE |
| 梯度裁剪 | 无 | 无 | 1.0 | 1.0（原版无，防 NaN） |

这一章的目的不是“证明谁对”，而是让读者知道**后面每张表用的是哪套协议**。

### 第 3 章 实现正确性验证（P0 或 P1）

二选一作为主验证：

- **P0：和 PyTorch 原版同配置对比**
  - 用原版仓库和本仓库各跑一遍同一配置；
  - 比较 RMSE / AbsRel / δ1，不比较原版的 `Lg10`（原版对负预测不裁剪，容易出现 NaN）；
  - 差距在随机波动内即可说明实现一致。
- **P1：和 `s2d_repro` 对比**
  - 你的代码由 `s2d_repro` 演进，配置更容易逐项对齐；
  - 对照 0.2159 / 0.0448 / 0.9749。

建议写清：

```text
同一数据、同一 seed、同一指标口径下，本实现与参考实现的 RMSE 差异为 X%，
主要来自随机增广、worker 随机流和硬件非确定性。
```

### 第 4 章 课程 baseline 与消融（P2）

这一章是报告主体：

- 先给 P2 baseline 的完整配置和最终指标；
- 再按组报告消融：损失、数据增强、上采样、无效点、网络结构、采样密度；
- 每组只相对 P2 baseline 解释**相对变化**，不引用论文绝对数字。

推荐表头：

| 组 | 配置 | best epoch | val RMSE | AbsRel | δ1 | ΔRMSE vs baseline |
|---|---|---|---|---|---|---|
| baseline | P2 | | | | | — |
| loss | berhu | | | | | |
| upsampling | deconv3 | | | | | |
| ... | | | | | | |

补充：

- 同一组实验保持同一 seed、`val_sampling_seed`、worker 数；
- 如果跑了多 seed，报告 mean ± std；
- 精炼实验要分别列 `refiner_only_best`、`joint_best` 和继续训练对照。

### 第 5 章 论文协议参考（P3，可选）

如果课程要求或报告篇幅允许，单独列 20/50/200：

| Problem | #Samples | 本实现 RMSE | 论文 RMSE |
|---|---:|---:|---:|
| RGBd | 20 | | 0.351 |
| RGBd | 50 | | 0.281 |
| RGBd | 200 | | 0.230 |

写法：

```text
P3 用于和论文趋势对照，但由于数据版本、ColorJitter 实现、
训练随机性和评估细节差异，绝对数值不要求逐位一致。
```

不要用 P2 的 500 点结果去填这张表。

### 第 6 章 结果分析与异常

建议包含：

- 训练/验证曲线（用 `scripts/plot_curves.py`）；
- 边界/纹理分桶（`scripts/analyze.py`）；
- 失败案例：例如负值预测、极端深度、少数图拉爆 RMSE；
- 如果使用了梯度裁剪，说明这是数值稳定措施，并注明原版没有。

### 第 7 章 结论与局限

- 明确哪些结论来自同协议对照；
- 明确哪些数字不能和论文直接比较；
- 说明只跑了 NYU、没有 KITTI；
- 说明随机性、数据版本和评估口径的限制。

---

## 3. 可直接复制的表格模板

### 3.1 实现正确性

| 配置 | 参考实现 | 本实现 best RMSE | 参考 RMSE | 相对差异 | 结论 |
|---|---|---:|---:|---:|---|
| P0 | PyTorch 原版 | | 0.220 | | |
| P1 | s2d_repro | | 0.2159 | | |

### 3.2 课程 baseline

| 项目 | 值 |
|---|---|
| 主干 / 解码器 | resnet50 / upproj |
| 模态 / 点数 | rgbd / 严格 500 |
| 预处理 | ImageNet 归一化，no-Lighting |
| 损失 | MSE |
| epoch / batch / lr | 15 / 8 / 0.01，×0.1 每 5 轮 |
| 梯度裁剪 | 1.0 |
| best epoch / RMSE / AbsRel / δ1 | |

### 3.3 消融

| 组 | 实验 | best RMSE | AbsRel | δ1 | Δ vs baseline |
|---|---|---:|---:|---:|---:|
| loss | l1 | | | | |
| loss | berhu | | | | |
| aug | no_color | | | | |
| up | deconv3 | | | | |
| inv | mask | | | | |
| struct | multiscale | | | | |

---

## 4. 建议的措辞

推荐：

```text
所有消融均在课程 baseline（P2）下进行，使用同一数据划分、同一随机种子
和同一评估口径；表中 Δ 均为相对 P2 的变化。
```

```text
P0/P1 仅用于验证实现正确性；P3 仅用于和论文趋势对照。
三套协议在预处理、采样方式和优化器上不同，绝对数值不可直接比较。
```

避免：

```text
我们复现了论文的 0.230。
```

除非确实用了 P3 且数字接近，否则应写“在同一协议下相对提升 X%”。

---

## 5. 命令附录

### P0：PyTorch 原版 500 点对照

```bash
python -u -m scripts.train \
  --data-root /root/Test/data/nyudepthv2 \
  --out-dir runs/ablations --run-name parity_pytorch_sd0 \
  --arch resnet50 --decoder deconv3 --modality rgbd \
  --num-samples 500 --sparsifier probabilistic \
  --no-rgb-normalize --lighting-std 0 --translate-px 0 \
  --criterion l1 --epochs 15 --batch-size 8 \
  --lr 0.01 --lr-step 5 --lr-gamma 0.1 --weight-decay 1e-4 \
  --resize-interpolation nearest --depth-resize-interpolation nearest \
  --clip-grad-norm 0 --metric-reduction image \
  --seed 0 --workers 10
```

如果要对齐原版 README 风格的 200 点命令（resnet50/upproj/rgbd/200、20 epoch、batch 16、MSE），
直接用：

```bash
SEED=0 bash scripts/ablation/parity/pytorch200.sh
```

### P1：s2d_repro baseline

```bash
python -u -m scripts.train \
  --data-root /root/Test/data/nyudepthv2 \
  --out-dir runs/ablations --run-name parity_s2d_repro_sd0 \
  --arch resnet50 --decoder upproj --modality rgbd \
  --num-samples 500 --sparsifier uniform \
  --lighting-std 0.1 --criterion l1 --epochs 15 --batch-size 8 \
  --lr 0.01 --lr-step 5 --lr-gamma 0.1 --weight-decay 1e-4 \
  --translate-px 0 --clip-grad-norm 0 \
  --resize-interpolation nearest --depth-resize-interpolation nearest \
  --metric-reduction image --seed 0 --workers 10
```

### P2：课程 baseline

```bash
SEED=0 bash scripts/ablation/00_baseline/baseline.sh
```

### P3：论文/Lua 20/50/200

```bash
SEED=0 bash scripts/ablation/06_sampling/paper20.sh
SEED=0 bash scripts/ablation/06_sampling/paper50.sh
SEED=0 bash scripts/ablation/06_sampling/paper200.sh
```

### 汇总与曲线

```bash
python -m scripts.summarize_runs
python -m scripts.plot_curves
```

---

## 6. 提交前检查清单

- [ ] 每个 run 都有 `config.json`、`summary.json`、`metrics.csv`；
- [ ] 正式实验用的是 completed 的 run，不是中断的；
- [ ] 报告里的数字来自 `best.pth.tar`，并注明 best epoch；
- [ ] 同一张表使用同一指标口径（image 或 pixel，不混用）；
- [ ] 同一组实验使用同一 seed、`val_sampling_seed`、worker 数；
- [ ] P0/P1/P2/P3 在表格里有明确标注；
- [ ] 没有把 P2 的 500 点结果填进论文 20/50/200 的表；
- [ ] 使用了梯度裁剪、深度 nearest 等偏离原版的地方已注明；
- [ ] 异常图（负值预测、极端目标）已用 `diagnose_val.py` 检查过；
- [ ] 代码 commit、数据版本和环境写在附录。
