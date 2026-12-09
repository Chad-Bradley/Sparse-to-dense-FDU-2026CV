# 具体方案说明（2026-12-08）

> 本文解释仓库里**实际实现并跑过**的方案，不重复完整结果表。  
> 结果汇总见 `MASTER_RESULTS_2026-12-07.md`，边界实验见
> `BOUNDARY_EXPERIMENTS_SUMMARY_2026-12-07.md`。

---

## 1. 任务与基线

### 1.1 任务

NYU Depth V2 稀疏深度 + RGB → 稠密深度：

```text
输入：RGB 3 通道 + 稀疏深度 1 通道（4×H×W）
输出：1×H×W 稠密深度
H×W = 228×304
```

有效深度 `depth > 0`，0 表示无效。

### 1.2 baseline 网络

```text
RGBD 4ch
→ InvalidPointAdapter
→ ResNet50 encoder
→ conv2 1×1 (2048→1024) + BN，无 ReLU
→ UpProj decoder ×4
   1024→512→256→128→64
   8×10→16×20→32×40→64×80→128×160
→ conv3 3×3 (64→1)
→ bilinear 到 228×304
```

训练：

```text
500 uniform 稀疏点
MSE
lr=0.01，batch=8，15 epoch
lr ×0.1 / 5 epoch
clip_grad_norm=1.0
```

### 1.3 评价口径

- `image`：每张图先算 RMSE，再对 654 张图平均（主口径，和 Lua/PyTorch 对齐）；
- `pixel`：所有有效像素累计；
- best checkpoint：验证集 image RMSE 最小；
- 指标：RMSE / AbsRel / MAE / lg10 / δ1 / δ2 / δ3。

---

## 2. 数据与采样方案

### 2.1 数据管线

`NYUDataset` 从 h5 读取：

```text
rgb: H×W×3 uint8
depth: H×W float32，0 = invalid
```

训练几何增广：

```text
scale 1.0–1.5
rotate ±5°（默认基线）
random flip 0.5
random crop 228×304
```

RGB 和深度分开插值：

```text
RGB: nearest / bilinear / bicubic（P3 用 bicubic）
depth: nearest（避免 bicubic 产生虚假有效点）
```

### 2.2 稀疏采样

| 采样器 | 规则 | 实际有效点 |
|---|---|---:|
| `uniform` | 从有效像素无放回抽 N | 严格 N |
| `probabilistic` | `p=N/n_valid` | 约 N |
| `lua_probabilistic` | `p=N/(H×W)` | 约 0.7N |
| `dynamic_uniform` | 每图随机 100–1000 | 100–1000 |
| `grid` | 每 10 像素取一个 | 约 713 网格位置、有效点约 500 |

课程主实验：

```text
uniform，严格 500 个有效点
```

P3 论文协议：

```text
lua_probabilistic，m=20/50/200，实际有效点约 14/35/140
```

### 2.3 归一化 / 光照

```text
RGB /255 → ImageNet mean/std
Lighting：默认关；P3 用 0.1
ColorJitter：baseline 0.4；最终方案 0
translate：baseline 0；最终方案 0
depth noise：0
```

---

## 3. 损失函数方案

统一掩码：

```text
mask = target > 0
L = mean(error[mask])
```

| 损失 | 做法 |
|---|---|
| MSE | `(pred-target)²` |
| L1 | `|pred-target|` |
| BerHu | `|d|<=c` 用 L1；否则 `(d²+c²)/(2c)`，`c=0.2 max|d|` |
| Gradient | 预测梯度幅值与 GT 梯度幅值的 L1 |
| Normal | 深度差分法向，`1-cos` |
| Log | `|log(pred)-log(target)|`，正数裁剪 |
| Scale-Inv | log 差值的方差形式 |

结论：

- MSE 最好；
- Gradient/Normal 单独作为 criterion 会塌缩（RMSE≈2.95，δ1≈0）；
- Log/Scale-Inv 后程不稳定。

---

## 4. 上采样方案

| decoder | 做法 |
|---|---|
| `deconv2` | ConvTranspose2d k=2 |
| `deconv3` | ConvTranspose2d k=3 |
| `upconv` | Unpool + 5×5 conv |
| `upproj` | Unpool + 双分支 5×5/3×3 + 残差 |
| `learned` | upproj + 可学习输出头替代 conv3+bilinear |

基线 / 最终方案都用 **upproj**。四种 decoder 差异很小，upproj 没有劣势。

---

## 5. 无效点处理方案

`InvalidPointAdapter` 在 encoder 前处理稀疏深度：

| 模式 | 做法 | 通道 |
|---|---|---:|
| `zero` | 无效保持 0 | 4 |
| `sentinel` | 无效填 -1 | 4 |
| `mask` | 追加 0/1 有效 mask | 5 |
| `sparse` | 两层掩码卷积 1→16→1，再拼回 RGB 和传播 mask | 5 |

掩码卷积只在有效深度上聚合，空邻域输出 0，避免把“无观测”当成 0 米。

最终方案采用 `sparse`。

---

## 6. 网络结构改进方案

### 6.1 MultiScaleContext（ASPP-lite）

在 conv2/BN 后：

```text
1×1 + 空洞 1、2、3 四个分支
concat → 1×1 project + BN
x = x + project(...)
```

作用：低分辨率（8×10）上的多尺度上下文。

结论：单独有约 0.005 收益，但与 U-Net skips 叠加没有额外收益。

### 6.2 U-Net SkipFusion

decoder 四级分别融合 encoder：

```text
layer3 1024×15×19
layer2 512×29×38
layer1 256×57×76
stem   64×57×76
```

每个 SkipFusion：

```text
skip → 1×1 投影到 decoder 通道
     → bilinear 到 decoder 尺寸
     → 与 decoder 特征 concat
     → 3×3 conv + BN + ReLU
```

作用：把高分辨率边界/纹理特征直接送进 decoder。

结论：**单因素最大收益**，也是最终方案核心组件。

### 6.3 CSPN-lite refiner

在 coarse depth 后：

```text
feature 1×1 → 16
guidance: [feature, coarse, sparse, mask] 19→32→8
3×3 邻域 8 个 affinity
3 步传播
preserve_sparse=True
```

初始 affinity 零初始化，所以起点接近 identity。
训练方式：3 epoch refiner-only（冻结 backbone）+ 5 epoch joint。

结论：全局只提升约 0.0027；边界 E5a 只降 0.28%。

---

## 7. 最终方案 A+B+C

```text
A：none（关闭几何增广 + ColorJitter）
B：invalid-mode sparse
C：unet-skips
500 uniform
MSE
lr=0.02
batch=8，15 epoch
clip_grad_norm=1.0
```

结果：

```text
image RMSE 0.1336 ± 0.0010（seed 0/1/2）
seed1 evaluate 0.1331 / AbsRel 0.0243 / δ1 0.9909
```

矩阵结论：

- A、B、C 单独都有收益；
- B/A+B 在无 skips 时不稳定（seed 崩溃）；
- A+B+C 稳定，是最终方案。

---

## 8. 论文协议 P3

对齐 Lua：

```text
lua_probabilistic
Lighting 0.1
Nesterov
geo 240·s / ±2.5°
RGB bicubic / depth nearest
lr=0.01 ×0.2 / 5 epoch
batch=16，20 epoch
clip=1.0
```

20/50/200 点：

```text
0.3583 / 0.2870 / 0.2214
```

与论文 0.351 / 0.281 / 0.230 差 +2.1% / +2.1% / −3.7%。

---

## 9. 边界实验方案

### 9.1 E0：边界定义与诊断

GT 深度 Sobel：

```text
gx = Sobel(d, dx=1, dy=0)
gy = Sobel(d, dx=0, dy=1)
score = sqrt(gx²+gy²)
boundary = (d>0) & (score>=0.5)
```

约 8.24% 有效像素。

结果：

```text
boundary RMSE 0.4239
flat RMSE     0.1034
boundary/flat 4.10×
```

边界像素占 8.24%，但贡献约 **60.1%** 的总平方误差。

误差分布（边界内部）：

```text
top 1% 边界像素 → 32.3% 平方误差
top 5%          → 63.0%
p99=1.69m，max=7.37m
```

### 9.2 E1：guided filter 后处理

RGB 灰度作为 guide，对预测深度做 guided filter：

```text
mean_I = box(I)
mean_p = box(p)
var_I  = box(I²)-mean_I²
cov_Ip = box(I·p)-mean_I·mean_p
a = cov_Ip/(var_I+eps)
b = mean_p-a·mean_I
q = box(a)·I + box(b)
```

扫 radius 4/8/16，eps 1e-4/1e-3/1e-2；不重训。

结果：最好 r4/e1e-4 boundary −1.6%，但 image +0.0021、flat +6.5%。

### 9.3 E2：边界加权 MSE + 梯度辅助

```text
edge = (target>0) & (Sobel(target)>=0.5)
w = 1 + λ_e · edge
L = Σ w(pred-target)² / Σ w + λ_g·GradientLoss
```

λ_e=1，λ_g=0.1；从最终 checkpoint 微调 3 epoch，lr=1e-4。

结果：boundary 只降 0.36%。

### 9.4 R1/R2：robust / hard-example loss

R1 BerHu：

```text
L = MSE + λ·BerHu(boundary)
```

R2 top-k：

```text
L = MSE + λ·mean(top-5% boundary (pred-target)²)
```

结果：

```text
BerHu  boundary −0.05%
top-k  boundary −0.38%，但 flat +2%、outlier 变差
```

### 9.5 E3a：全分辨率边缘残差头

```text
D0 = bilinear(conv3(decoder))         # 228×304
E  = Sobel(gray(RGB))
R  = Conv([RGB, D0, E])              # 5→16→1
D  = D0 + R
```

最后一层零初始化，初始输出严格等于 D0。

训练：head-only 1 epoch + joint 2 epoch；另跑 head-only 5 epoch。

结果：image 0.1314，boundary 只降 0.20%。

### 9.6 E3b：高分辨率 decoder

```text
decoder 64×128×160
→ extra UpProj(64→32)
→ 32×256×320
→ conv3_hr 32→1
→ bilinear 228×304
```

新模块随机初始化；3 epoch 全模型微调。

结果：3 epoch 未收敛（image 0.1567），不能据此判定架构。

### 9.7 E5a：CSPN-lite refiner

从最终 checkpoint 出发：

```text
3 epoch refiner-only（冻结 backbone，refiner_lr=1e-3）
5 epoch joint（joint_lr=1e-4）
```

control：同 checkpoint 多训 5 epoch，不加 refiner。

结果：

```text
control  image 0.1324 / boundary 0.4228 / flat 0.1027
refiner  image 0.1317 / boundary 0.4216 / flat 0.1021
```

boundary 只降 0.28%。

---

## 10. 方案结论

1. **有效**：U-Net skips、sparse invalid、none augmentation、lr=0.02；
2. **无效/不稳定**：B/A+B 单独 sparse、multiscale+sparse+skips、guided filter、
   边界损失、robust/top-k、E3a/E5；
3. **未判定**：E3b 高分辨率 decoder（3 epoch 未收敛）；
4. **最终方案**：A+B+C lr=0.02，0.1336 ± 0.0010。

---

## 11. 代码与脚本索引

```text
s2d/config.py                     超参与模型开关
s2d/data/dataset.py               数据/增广
s2d/data/sparse.py                采样器
s2d/models/sparse2dense.py        网络组装
s2d/models/decoder.py             UpProj 等
s2d/models/enhancements.py        ASPP / SkipFusion / CSPN
s2d/models/invalid_points.py      无效点 adapter
s2d/models/edge_head.py           E3a 残差头
s2d/losses.py                     损失函数
s2d/engine.py                     train/evaluate
s2d/analysis.py                   边界/纹理指标
s2d/postprocess.py                E1 guided filter

scripts/train.py                  训练入口
scripts/evaluate.py               指标 + 可视化
scripts/analyze.py                边界/纹理分析
scripts/finetune_boundary.py      E2/R1/R2
scripts/finetune_edge.py          E3a/E3b
scripts/eval_guided_filter.py     E1
scripts/ablation/                 bash 实验入口
```

---

## 12. 未实现 / 未完成

- E4（Edge-gated SkipFusion）：未实现；
- E6（高分辨率训练/微调）：未实现；
- E7（边界-focused crop）：未实现；
- E3b 长训练（10–15 epoch + control）：未跑；
- E5b（edge-aware CSPN）：未实现。
