# 边界实验总结（2026-12-07）

> 目标模型：A+B+C + lr=0.02（最终方案）  
> 基准：`ab_sens_lr02_sd1/best.pth.tar`，image RMSE **0.1331**  / pixel RMSE 0.1569  
> 边界定义：GT 深度 Sobel 梯度 `>= 0.5`（约 8.24% 有效像素）；主指标另看 top 10%。

---

## 0. 一句话结论

边界误差真实存在（top 10% 梯度 RMSE 是其余区域的 **3.94×**），
但 **E1/E2/R1/R2/E3a/E5 这些轻量方法只带来 0.05–1.6% 的边界改善**，
全部未达到 5% 验收；边界问题不是简单后处理或小损失权重能修的。

最终方案保持不变。

---

## 0.1 各方案的具体实现

### E0：边界定义与误差诊断

**边界像素定义**：

```text
gx = Sobel(depth, dx=1, dy=0, ksize=3)
gy = Sobel(depth, dx=0, dy=1, ksize=3)
score = sqrt(gx² + gy²)

valid    = depth > 0
boundary = valid & (score >= threshold)
flat     = valid & ~boundary
```

主结果用 `threshold=0.5`；同时看 GT 梯度 **top 10%** 作为分位数定义。

**统计内容**：

- boundary / flat 的 RMSE、AbsRel、MAE；
- 边界像素占有效像素比例；
- 边界平方误差占总平方误差比例：

```text
share_boundary = n_boundary · RMSE_boundary²
               / (n_valid · RMSE_global²)
```

- 逐图 boundary RMSE：mean / median / p90 / max；
- 边界绝对误差分位数与 top-k 平方误差贡献；
- `|error| > 0.05/0.1/0.2/0.5m` 的比例。

**脚本**：

```bash
python -m scripts.analyze \
  --checkpoint <checkpoint> \
  --boundary-threshold 0.5 \
  --error-percentiles 50,90,95,99,99.9 \
  --error-topk 0.001,0.005,0.01,0.05
```

输出：

```text
analysis/val/best.pth/
├── boundary_summary.json
├── boundary_thresholds.csv
├── boundary_per_image.csv
└── boundary_error_distribution.json
```

---

### E1：RGB guided filter 后处理

**输入**：

```text
guide = gray(RGB)       # ImageNet 反归一化后，[0,1]
src   = pred depth
```

**guided filter**（单通道，逐图）：

```text
mean_I  = box(guide)
mean_p  = box(src)
var_I   = box(guide²) - mean_I²
cov_Ip  = box(guide·src) - mean_I·mean_p

a = cov_Ip / (var_I + eps)
b = mean_p - a·mean_I

q = box(a)·guide + box(b)
```

**扫描**：

```text
radius = 4 / 8 / 16
eps    = 1e-4 / 1e-3 / 1e-2
```

**评估**：

- 不重训，直接对验证集预测做滤波；
- 同时算 image/pixel、boundary/flat RMSE、outlier rate、negative rate；
- 负值在指标前裁剪到 0，但 negative_rate 统计裁剪前。

**脚本**：

```bash
python -m scripts.eval_guided_filter \
  --checkpoint <checkpoint> \
  --radii 4,8,16 --eps 1e-4,1e-3,1e-2 \
  --boundary-threshold 0.5
```

---

### E2：边界加权 MSE + 梯度辅助损失

**边界 mask**：

```text
edge = (target > 0) & (Sobel(target) >= 0.5)
```

**边界加权 MSE**：

```text
w = 1 + λ_e · 1[edge]

L_edge = Σ w·(pred-target)² / Σ w
```

除以 `Σw` 是为了保持 loss 量级，避免 λ_e 同时改变有效学习率。

**梯度辅助项**：

```text
L_grad = mean( |∇pred - ∇GT|₁ )
```

总损失：

```text
L = L_edge + λ_g · L_grad
```

**第一轮配置**：

```text
control:  λ_e=0, λ_g=0
edge:     λ_e=1.0, λ_g=0
gradient: λ_e=0, λ_g=0.1
combo:    λ_e=1.0, λ_g=0.1
```

从最终 checkpoint 微调 3 epoch，lr=1e-4，batch=8；
control 是同长度 plain MSE，用于区分“多训 3 epoch”和“损失项”的收益。

**脚本**：

```text
scripts/finetune_boundary.py
scripts/ablation/08_boundary/{control,edge,gradient,edge_gradient}.sh
```

---

### R1/R2：robust / hard-example boundary loss

**R1 BerHu**：

```text
L = MSE(all) + λ · mean(BerHu(pred-target)[edge])
```

BerHu：

```text
|d| <= c:  0.5·d²
|d| >  c:  c·(|d| - 0.5c)
```

默认 `c=0.5m`，`λ=0.05`。

**R2 top-k**：

```text
L = MSE(all) + λ · mean( top-5% boundary (pred-target)² )
```

每个 batch 只对边界误差最大的 5% 反传；默认 `λ=0.01`。

代码：

```text
s2d/losses.py: MaskedRobustBoundaryLoss
scripts/ablation/10_robust/{berhu,topk}.sh
```

---

### E3a：全分辨率边缘残差头

**结构**：

```text
D0 = 现有 coarse 输出（bilinear 到 228×304）
E  = Sobel(gray(RGB))
R  = Conv3x3( [RGB(3), D0(1), E(1)] → 16 → 1 )
D  = D0 + R
```

**初始化**：

- 最后一层 Conv 的 weight/bias 全部置 0；
- 因此加载 checkpoint 后初始 `D = D0`，不会破坏原模型。

**训练**：

```text
HEAD_ONLY_EPOCHS=1：冻结 backbone，只训 edge_head
之后 2 epoch：head + backbone 联合微调
lr=1e-4，batch=8
```

另跑 head-only 5 epoch，确认是否只是训练不足。

代码：

```text
s2d/models/edge_head.py
s2d/models/sparse2dense.py  # edge_head 分支
scripts/finetune_edge.py
scripts/ablation/09_edge/e3a.sh
```

---

### E3b：高分辨率 decoder

**结构**：

```text
decoder 输出 64×128×160
→ extra_up = UpProjModule(64→32)
→ 32×256×320
→ conv3_hr 3×3 (32→1)
→ bilinear 到 228×304
```

**初始化 / 训练**：

- `extra_up` / `conv3_hr` 随机初始化；
- 从最终 checkpoint 加载时只允许这两个前缀缺失；
- `HEAD_ONLY_EPOCHS=0`，全模型低 lr 联合微调 3 epoch；
- 结果 best epoch 是最后一轮，**没有收敛**。

代码：

```text
s2d/models/sparse2dense.py  # high_res_head 分支
s2d/config.py               # high_res_head
scripts/finetune_edge.py    # --high-res-head
scripts/ablation/09_edge/e3b.sh
```

---

### E5a：CSPN-lite refiner

**结构**：

```text
coarse depth
+ decoder feature（1×1 → 16）
+ sparse depth
+ sparse mask
→ guidance 19→32→8 个邻域 affinity
→ 3 步 3×3 传播
→ refined depth
```

`preserve_sparse=True`，稀疏点作为 anchor；affinity 零初始化，初始接近 identity。

**训练**：

```text
3 epoch refiner-only（冻结 backbone，refiner_lr=1e-3）
5 epoch joint（joint_lr=1e-4）
```

control：同一最终 checkpoint 多训 5 epoch，不加 refiner。

代码：

```text
s2d/models/enhancements.py: CSPNLite
scripts/ablation/11_refiner/e5_refiner.sh
scripts/ablation/11_refiner/e5_control.sh
```

---

### 统一评价方式

```text
image RMSE       每图 RMSE 再平均
boundary RMSE    GT Sobel 梯度 >= 0.5
flat RMSE        其余有效像素
outlier rate     边界像素 |pred-gt| > 0.1m 的比例
```

“5%”是工程验收阈值，不是领域标准：最终方案 3 seed std 约 0.0010，
5% boundary 约 0.021，明显大于 seed 波动；即使放宽到 1–2%，
E2/E3a/E5 仍不达标。

---

## 1. E0：边界确实更差

### 1.1 top 10% vs 其余

| 区域 | RMSE | AbsRel |
|---|---:|---:|
| top 10% 梯度 | **0.3950** | 0.0696 |
| bottom 90% | 0.1002 | 0.0194 |
| 倍数 | **3.94×** | 3.59× |

### 1.2 固定阈值 0.5

| 区域 | 占比 | RMSE | AbsRel |
|---|---:|---:|---:|
| boundary | 8.24% | 0.4239 | 0.0768 |
| flat | 91.76% | 0.1034 | 0.0196 |
| 倍数 | — | **4.10×** | 3.92× |

边界像素只占 **8.24%**，但贡献了约 **60.1%** 的总平方误差；
平坦像素占 91.76%，只贡献约 39.9%。

逐图（threshold=0.5）：

```text
boundary RMSE mean 0.3226 ± 0.1554, median 0.2869, p90 0.5280, max 1.1359
flat RMSE     mean 0.0944 ± 0.0503, median 0.0798
```

### 1.3 误差分布 / 尾部

| 统计 | 值 |
|---|---:|
| n boundary | 3,733,379 |
| mean abs | 0.2513 |
| p50 | 0.1413 |
| p90 | 0.5895 |
| p95 | 0.8657 |
| p99 | 1.6927 |
| p99.9 | 3.1431 |
| max | 7.3709 |

平方误差贡献：

```text
top 0.1%   8.5%
top 0.5%  22.5%
top 1%    32.3%
top 5%    63.0%
```

误差 >0.1m 的边界像素占 **61.6%**，>0.5m 占 12.9%。

**结论**：边界 RMSE 被少数极端像素主导，这也解释了为什么平均边界加权无效。

---

## 2. E1：guided filter（后处理）

| 方案 | image RMSE | Δ image | boundary RMSE | Δ boundary | flat RMSE | outlier |
|---|---:|---:|---:|---:|---:|---:|
| baseline | **0.1331** | — | **0.4239** | — | **0.1034** | 0.6161 |
| gf r=4, eps=1e-4（最好） | 0.1353 | +0.0021 | 0.4170 | −1.6% | 0.1101 | 0.6192 |
| gf r=8, eps=1e-4 | 0.1546 | +0.0215 | 0.4530 | +6.9% | 0.1328 | 0.6601 |
| gf r=16, eps=1e-4 | 0.2069 | +0.0737 | 0.5460 | +28.8% | 0.1934 | 0.7306 |

结论：boundary −1.6% 但 image 退化 0.0021、flat +6.5%，**拒绝**。
guided filter 无法恢复模型没有学到的边界跳变。

---

## 3. E2：边界加权 MSE + 梯度辅助损失

从最终 checkpoint 微调 3 epoch，lr=1e-4；control 是同长度 plain MSE。

| run | λ_e | λ_g | image RMSE | boundary RMSE | Δ boundary | flat RMSE | outlier |
|---|---:|---:|---:|---:|---:|---:|---:|
| control | 0 | 0 | **0.1325** | **0.4223** | — | **0.1028** | 0.6140 |
| edge | 1.0 | 0 | 0.1328 | 0.4208 | −0.36% | 0.1037 | 0.6158 |
| gradient | 0 | 0.1 | 0.1326 | 0.4225 | +0.05% | 0.1028 | 0.6150 |
| edge + gradient | 1.0 | 0.1 | 0.1328 | 0.4210 | −0.32% | 0.1037 | 0.6167 |

结论：最好的 edge 只降 0.36%，flat/outlier 变差；**拒绝**。

---

## 4. R1/R2：robust boundary loss

| run | image RMSE | boundary RMSE | Δ boundary | flat RMSE | outlier |
|---|---:|---:|---:|---:|---:|
| control | **0.1325** | **0.4223** | — | **0.1028** | 0.6140 |
| BerHu w=0.05 | 0.1325 | 0.4221 | −0.05% | 0.1028 | 0.6140 |
| top-k w=0.01 | 0.1333 | 0.4207 | −0.38% | 0.1048 | 0.6193 |

结论：BerHu 几乎无变化；top-k 只在牺牲 flat/outlier 的情况下降 0.38%。
尾部不是简单重加权能修的，top-k 可能在追 GT 噪声；**拒绝**。

---

## 5. E3a：全分辨率边缘残差头

zero-init residual head，输入 RGB + coarse + Sobel(RGB)。

| run | 训练 | image RMSE | boundary RMSE | flat RMSE | outlier |
|---|---|---|---:|---:|---:|---:|
| control | plain MSE 3ep | 0.1325 | 0.4223 | 0.1028 | 0.6140 |
| E3a | head-only 1ep + joint 2ep | 0.1314 | 0.4217 | 0.1017 | 0.6058 |
| E3a | head-only 5ep | **0.1314** | **0.4215** | **0.1017** | **0.6055** |

结论：image −0.0011，boundary 只降 0.20%；head-only 第 1 epoch 后基本饱和，
joint 反而变差。**拒绝**。

---

## 6. E3b：高分辨率 decoder（3 epoch，未收敛）

在 decoder 后加一级 UpProj，输出 256×320，再 resize 到 228×304。

| run/epoch | image RMSE | boundary RMSE | flat RMSE | outlier |
|---|---:|---:|---:|---:|
| control | **0.1325** | **0.4223** | **0.1028** | 0.6140 |
| E3b epoch 1 | 0.2138 | 0.4989 | 0.1876 | 0.7368 |
| E3b epoch 2 | 0.1727 | 0.4595 | 0.1448 | 0.6921 |
| E3b epoch 3 | **0.1567** | **0.4442** | **0.1276** | **0.6654** |

结论：3 epoch 全面变差，但 best epoch=3（最后一轮），train loss 从 3.99
快速下降，**新 decoder 还没收敛**。这不是“高分辨率 decoder 无效”的证据，
需要 10–15 epoch + 同长度 control 才能判断。

---

## 7. E5a：CSPN-lite refiner

从最终 checkpoint 出发，3 epoch refiner-only + 5 epoch joint；control 多训 5 epoch。

| 指标 | control | CSPN-lite | Δ |
|---|---:|---:|---:|
| image RMSE | 0.1324 | **0.1317** | −0.52% |
| boundary RMSE | 0.4228 | **0.4216** | −0.28% |
| flat RMSE | 0.1027 | **0.1021** | −0.66% |
| boundary AbsRel | 0.07674 | 0.07614 | −0.8% |

结论：image/boundary/flat 都略好，但 boundary 只降 0.28%；**拒绝**。

---

## 8. 总表：所有边界方法的收益

| 方法 | image Δ | boundary Δ | flat Δ | 结论 |
|---|---:|---:|---:|---|
| E1 guided filter | +0.0021 | **−1.6%** | +6.5% | 拒绝 |
| E2 edge | +0.0003 | −0.36% | +0.9% | 拒绝 |
| E2 gradient | +0.0001 | +0.05% | 0 | 拒绝 |
| E2 edge+grad | +0.0003 | −0.32% | +0.9% | 拒绝 |
| R1 BerHu | 0 | −0.05% | 0 | 拒绝 |
| R2 top-k | +0.0008 | −0.38% | +2.0% | 拒绝 |
| E3a edge head | −0.0011 | −0.20% | −1.1% | 拒绝 |
| E5a CSPN | −0.0007 | −0.28% | −0.7% | 拒绝 |
| E3b high-res 3ep | +0.0242 | +5.2% | +24% | 未收敛，不可判定 |

**没有一种轻量方法达到 5% 的 boundary 改善。**

---

## 9. 解释

1. **边界误差是尾部主导**：top 5% 贡献 63% 平方误差；
2. **平均加权不够**：E2 只有 0.36%；
3. **robust/top-k 也不够**：BerHu 无效，top-k 牺牲 flat；
4. **小模块容量不够**：E3a/E5 都在 0.2–0.3%；
5. **guided filter 受 RGB-深度边缘不一致限制**；
6. **E3b 需要长训练**，当前 3 epoch 不能判断。

边界尾部的极端像素很可能包含 GT 噪声、遮挡歧义、不可见区域；
继续追 RMSE 可能只是拟合噪声。

---

## 10. 剩余选项

1. **E3b 长训练**：10–15 epoch + 同长度 control（成本约 4 h）；
2. **E6 高分辨率训练/微调**：直接在 256×320 上训练，而不只是改输出；
3. **接受负结果**：把 E0–E5 写成“边界问题系统分析”，
   报告里强调全局指标会稀释边界误差，这本身是有效贡献。

当前最终方案仍是 **A+B+C + lr=0.02，0.1336 ± 0.0010**，
没有因为边界实验回退或修改。

---

## 11. 相关文件

```text
BOUNDARY_BLUR_NOTES.md                 # 过程记录
MASTER_RESULTS_2026-12-07.md           # 全量主表
runs/results/ab_sens_lr02_sd1/analysis/val/best.pth/
  boundary_summary.json
  boundary_thresholds.csv
  boundary_per_image.csv
  boundary_error_distribution.json
```
