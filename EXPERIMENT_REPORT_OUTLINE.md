# 实验报告大纲

> 用途：把仓库里的代码、消融结果和最终方案组织成一份课程实验报告。
> 带 `[待填]` 的地方需要补图、补数或按课程要求补实验；带 `[建议]` 的是写作提示。
> 最终方案：**A+B+C（none + sparse + U-Net skips），lr=0.02**。
> 三 seed 训练验证集 best：**0.1336 ± 0.0010**；
> seed 1 正式 evaluate：**image RMSE 0.1331 / AbsRel 0.0243 / δ1 0.9909**。

---

## 摘要

建议 300 字左右，包含：

- 任务：NYU Depth V2 稀疏深度 + RGB 的深度补全；
- 方法：ResNet50 + UpProj 基线，数据增强、损失、无效点、U-Net skips 等消融；
- 最终方案：A+B+C，500 点，none + sparse + skips，lr=0.02；
- 结果：三 seed 训练验证集 best **0.1336 ± 0.0010**；
  seed 1 正式 evaluate 为 image RMSE **0.1331** / AbsRel 0.0243 / δ1 0.9909；
  相对课程 baseline 0.1880 降低约 29.2%；
- 说明与论文协议不同，绝对数值不直接可比。

---

## 1. 引言

### 1.1 任务背景

- 单目深度估计的**尺度模糊**：从单张 RGB 预测绝对深度是病态的；
- 稀疏深度（LiDAR / Kinect / 采样点）能提供绝对尺度，但**非常稀疏、缺乏纹理**；
- Sparse-to-Dense 的目标：把稀疏深度与 RGB 融合成稠密深度图。

### 1.2 原论文

- Ma & Karaman, *Sparse-to-Dense: Depth Prediction from Sparse Depth Samples and a Single Image*, ICRA 2018；
- NYU Depth V2：ResNet50 编码器 + 上采样解码器；
- 论文表：RGBd 20/50/200 点 RMSE 0.351 / 0.281 / 0.230；
- 原版采样是 Bernoulli `p = m/n`，不是严格 N 点。

### 1.3 本报告工作

- 按 PyTorch 版重构数据、模型、损失、指标与训练流程；
- 合并并复现四部分工作：TASK2 上采样/无效点、dev3 损失/数据增强、network-ablation 结构改进；
- 设计 2×2×2 最终组合矩阵，选出 A+B+C；
- 所有结论都在同一课程 baseline 下比较，并单独说明与论文协议的差异。

### 1.4 主要贡献

1. 完整、可复现的 PyTorch Sparse-to-Dense 实验管线（数据、训练、评估、日志、汇总）；
2. 对损失、增强、上采样、无效点、网络结构做了受控消融；
3. 发现 U-Net skips 是单因素最大收益，none + sparse + skips 组合最好；
4. 记录并解决了若干工程问题：sparse 前端 NaN、bicubic 深度虚假目标、负值预测拉爆指标等。

---

## 2. 实验环境与配置

### 2.1 硬件与软件

| 项目 | 最终方案运行环境 | 说明 |
|---|---|---|
| GPU | NVIDIA GeForce RTX 4090 | 24GB|
| 其他实验 | 部分早期 run 在 NVIDIA A100 80GB 上 | 性能指标不受影响，但运行时间不同 |
| OS | Linux 5.15, glibc 2.27 | |
| Python | 3.11.13 | 早期 run 使用 3.10.22 |
| PyTorch | 2.5.1+cu121 | 早期 run 使用 2.1.0+cu121 |
| CUDA / cuDNN | 12.1 / 9.1 | |
| 训练框架 | 自写 `s2d/` 模块 | 不依赖上游 `main.py` |

### 2.2 数据集与划分

| 项目 | 数值 |
|---|---|
| 数据集 | NYU Depth V2 |
| 训练集 | 47,584 张同步帧 |
| 验证/测试集 | 654 张官方标注图 |
| 输入尺寸 | 228×304（480×640 增广/裁剪后） |
| 深度单位 | 米；0 = 无效 |
| 稀疏点 | **严格 500 点**（课程要求） |

### 2.3 指标

- RMSE、AbsRel、MAE、lg10、δ1/δ2/δ3；
- `image` 口径：每张图先算指标再平均，与原版 Lua/PyTorch 一致；
  - PyTorch 原版 `main.py:63-64` 把验证 DataLoader 固定为 `batch_size=1`；
  - `main.py:246-248` 每个 batch（即每张图）调用一次 `Result.evaluate`，
    `AverageMeter.update(..., input.size(0))` 的权重为 1；
  - 原始 Lua `main.lua:32-35` 在 NYU 验证时同样强制 batch=1
    （记录见 `s2d_repro/DESIGN.md`）；
- `pixel` 口径：所有有效像素累计；仅作补充；
- 主表统一使用 **image**，best checkpoint 按验证集 image RMSE 选择；
- 报告结果时注明 best epoch。

### 2.4 与论文/PyTorch 原版的协议差异

| 项目 | 本报告课程 baseline | 论文 / Lua | PyTorch 原版仓库默认 |
|---|---|---|---|
| 稀疏点 | 严格 500 | 20/50/200，Bernoulli | 0，Bernoulli |
| 损失 | MSE | 论文表格未逐项说明 | L1 |
| 归一化 | ImageNet 归一化 | 归一化 + Lighting | 仅 /255 |
| 解码器 | upproj | upproj | deconv2（默认）/ deconv3（示例） |
| epoch/batch | 15 / 8 | 20 / 16 | 15 / 8 |
| lr 衰减 | ×0.1 / 5 epoch | ×0.2 / 5 epoch | ×0.1 / 5 epoch |
| 梯度裁剪 | 1.0 | 无 | 无 |

`[建议]` 这一段直接引用 `REPORT_GUIDE.md` 的 P0/P1/P2/P3 表；
明确写出“绝对数值不与论文表格直接比较，只比较同协议下的相对变化”。

---

## 3. 方法设计

### 3.1 网络结构主图

`[建议]` 用 draw.io / PPT 画一张图，标题：

```text
图 3-1  Sparse-to-Dense 基线结构与可选改进模块
```

图中应包含：

```mermaid
flowchart LR
    A["RGB + sparse depth<br/>4×228×304"] --> B["InvalidPointAdapter<br/>zero / sentinel / mask / sparse"]
    B --> C["ResNet50 encoder<br/>conv1→layer4"]
    C --> D["1×1 bottleneck conv + BN<br/>1024×8×10"]
    D --> E["UpProj decoder<br/>4 级上采样"]
    E --> F["conv3 3×3 + bilinear<br/>1×228×304"]
    F --> G["dense depth"]

    C -. "U-Net skips: layer3/2/1/stem" .-> E
    D -. "ASPP-lite multi-scale" .-> E
    F -. "CSPN-lite refiner" .-> G
```

- 实线：课程 baseline 路径；
- 虚线：可选改进；
- 最终方案 A+B+C 使用 **sparse adapter + U-Net skips**，不用 multiscale/refiner。

#### 张量尺寸表

| 阶段 | 输出尺寸（ResNet50, 输入 228×304） |
|---|---|
| 输入 | 4×228×304（RGB 3 + sparse 1；sparse 模式为 5 通道） |
| conv1 (7×7, s2) | 64×114×152 |
| maxpool (3×3, s2) | 64×57×76 |
| layer1 | 256×57×76 |
| layer2 | 512×29×38 |
| layer3 | 1024×15×19 |
| layer4 | 2048×8×10 |
| conv2 (1×1) + BN | 1024×8×10（ResNet18 为 256×8×10） |
| UpProj 4 级 | 64×128×160（ResNet18 为 16×128×160） |
| conv3 (3×3) + bilinear | 1×228×304 |

`[建议]` 如果空间足够，主图旁边放这张表；如果没有，正文写“输入 4×228×304，输出 1×228×304”。

### 3.2 数据管线

- h5 读取：`rgb` CHW uint8、`depth` H×W float32，0 = 无效；
- 训练几何增广：缩放 1–1.5、旋转 ±5°、水平翻转 0.5、中心裁剪 228×304；
- ColorJitter 0.4；默认 no-Lighting；ImageNet 归一化；
- 稀疏化：只在 `depth > 0` 的有效像素里严格抽 500 点；
- 验证：Resize 240/480 + 中心裁剪，确定性；
- 最终方案：关闭几何增广和 ColorJitter（`none`）。

### 3.3 损失函数

统一掩码约定：

```text
mask = target > 0
loss = mean( error[mask] )
```

| 损失 | 公式 / 做法 | 报告中的结论 |
|---|---|---|
| MSE | `mean((pred-target)²)` | 主基线，最好 |
| L1 | `mean(|pred-target|)` | 比 MSE 差 |
| BerHu | 小误差 L1，大误差 L2 | 略差 |
| Gradient | pred/target 梯度幅值 L1 匹配 | 单独不可用 |
| Normal | 深度差分法向，`1-cos` | 单独不可用 |
| Log | `|log(pred)-log(target)|`，正数裁剪 | 训练不稳定 |
| Scale-Inv | log 差值方差形式 | 对尺度不敏感 |

`[建议]` 贴 15–25 行 `s2d/losses.py` 的核心 `_masked_mean` + 一个损失实现作为伪代码。

### 3.4 数据增强

- 几何增广：缩放/旋转/翻转；
- ColorJitter 0.4；
- Lighting（可选，PCA 光照）；
- 随机平移 ±20（可选）；
- 稀疏深度噪声（可选）；
- 采样方式：严格 500 / Bernoulli / grid / dynamic。

`[建议]` 只列最终报告中实际使用的开关，不必把全部组合展开。

### 3.5 上采样方式

| 解码器 | 做法 |
|---|---|
| deconv2 | ConvTranspose2d k=2 |
| deconv3 | ConvTranspose2d k=3 |
| upconv | Unpool + 5×5 Conv |
| upproj | Unpool + 双分支 5×5/3×3 + 残差 |
| learned | upproj + 可学习输出头替代 conv3+bilinear |

### 3.6 无效点处理

| 模式 | 做法 | 输入通道 |
|---|---|---|
| zero | 无效深度保持 0 | 不变 |
| sentinel | 无效填 -1 | 不变 |
| mask | 追加 0/1 有效掩码 | +1 |
| sparse | 两层掩码卷积 1→16→1 + mask | +1 |

### 3.7 网络结构改进

- **U-Net skips**：解码器四级融合 layer3/layer2/layer1/stem；
- **ASPP-lite**：瓶颈后 1×1 + 空洞 1/2/3 四分支残差融合；
- **CSPN-lite**：末级特征 + coarse + sparse + mask 预测邻域权重，迭代传播；
- **分阶段训练**：3 epoch 冻结主网络只训 refiner + 5 epoch 联合微调；
- **continued control**：同样初始化、多训 5 轮但不加 refiner。

### 3.8 最终方案 A+B+C + lr=0.02

```text
输入：RGBd + 严格 500 点
A：关闭几何增广和 ColorJitter
B：invalid-mode sparse
C：unet-skips
损失：MSE
训练：15 epoch, batch 8, lr 0.02, ×0.1/5 epoch, clip 1.0
```

前向伪代码：

```python
x = input_adapter(x)              # sparse: 4 -> 5 通道
features = encoder.forward_features(x)
x, skips = features[-1], reversed(features[:-1])
x = bn2(conv2(x))
for block, skip in zip(decoder.blocks, skips):
    x = SkipFusion(block(x), skip)
coarse = bilinear(conv3(x))
return coarse
```

#### 最终方案结构图

标题建议：

```text
图 3-2  A+B+C 最终方案网络结构
```

```mermaid
flowchart LR
    RGB["RGB<br/>3×228×304"] --> CAT
    DEPTH["sparse depth<br/>1×228×304"] --> ADAPT["sparse adapter<br/>masked conv 1→16→1<br/>+ propagated mask"]
    ADAPT --> CAT["concat<br/>5×228×304"]
    CAT --> E1["ResNet stem<br/>64×57×76"]
    E1 --> E2["layer1<br/>256×57×76"]
    E2 --> E3["layer2<br/>512×29×38"]
    E3 --> E4["layer3<br/>1024×15×19"]
    E4 --> E5["layer4<br/>2048×8×10"]
    E5 --> BN["conv2 1×1 + BN<br/>1024×8×10"]
    BN --> D1["UpProj block1<br/>512×16×20"]
    D1 --> SF1["SkipFusion"]
    E4 -.->|layer3 1024×15×19| SF1
    SF1 --> D2["UpProj block2<br/>256×32×40"]
    D2 --> SF2["SkipFusion"]
    E3 -.->|layer2 512×29×38| SF2
    SF2 --> D3["UpProj block3<br/>128×64×80"]
    D3 --> SF3["SkipFusion"]
    E2 -.->|layer1 256×57×76| SF3
    SF3 --> D4["UpProj block4<br/>64×128×160"]
    D4 --> SF4["SkipFusion"]
    E1 -.->|stem 64×57×76| SF4
    SF4 --> C3["conv3 3×3<br/>64→1"]
    C3 --> UP["bilinear<br/>1×228×304"]
```

如果 Word 不能渲染 Mermaid，可以用下面的文字版：

```text
RGB 3ch ─┐
         ├─ concat 5ch ─ ResNet50 ─ conv2+BN ─ UpProj×4 ─ conv3 ─ bilinear ─ dense depth
sparse 1ch ─ sparse adapter ─┘
                    │
                    ├─ layer3 ─ SkipFusion ─┐
                    ├─ layer2 ─ SkipFusion ─┤
                    ├─ layer1 ─ SkipFusion ─┤
                    └─ stem   ─ SkipFusion ─┘
```

#### 逐段说明

1. **输入与 sparse adapter（B）**
   - 输入是 RGB 3 通道 + 稀疏深度 1 通道；
   - `sparse` 模式先把深度做两层掩码卷积 `1→16→1`，再拼回 RGB 和
     传播后的 0/1 mask，得到 5 通道；
   - 掩码卷积只在有效深度上聚合，空邻域输出 0，避免把 0 当成观测。

2. **ResNet50 编码器**
   - conv1 改为 5 通道（随机初始化），其余 layer 使用 ImageNet 预训练；
   - `forward_features` 返回 stem、layer1–4；
   - 空间尺寸从 228×304 降到 8×10，通道到 2048。

3. **瓶颈**
   - `conv2: 1×1, 2048→1024` + BN，无 ReLU，与上游一致。

4. **UpProj 解码器 + U-Net skips（C）**
   - 4 个 UpProj block：1024→512→256→128→64，空间 8×10→16×20→32×40→64×80→128×160；
   - 每个 block 后接一个 `SkipFusion`，对应编码器特征：

| 解码层 | 解码输出 | 编码器 skip | skip 投影后 |
|---|---|---|---|
| block1 | 512×16×20 | layer3 1024×15×19 | 512×16×20 |
| block2 | 256×32×40 | layer2 512×29×38 | 256×32×40 |
| block3 | 128×64×80 | layer1 256×57×76 | 128×64×80 |
| block4 | 64×128×160 | stem 64×57×76 | 64×128×160 |

   - `SkipFusion` 内部：skip 先 1×1 投影到解码通道，再 bilinear 到解码尺寸，
     与解码特征 concat，最后 3×3 conv + BN + ReLU。

5. **输出头**
   - `conv3: 3×3, 64→1`，再 bilinear 到 228×304；
   - 最终方案不使用 learned head、multiscale 或 CSPN-lite refiner。

6. **训练与损失**
   - 损失：只在有效像素上计算 MSE；
   - 不做几何增广、不做 ColorJitter；ImageNet 归一化开，Lighting 关；
   - 500 点严格采样，15 epoch，batch 8，lr=0.02，clip 1.0。

`[建议]` 说明为什么选它：U-Net skips 是单因素最大收益，sparse 在组合里继续有效；
none 去掉增广后泛化更好；multiscale/refiner 没有额外收益。
skip 分支的作用是把编码器的高分辨率细节（边界、物体轮廓）直接送到解码器，
弥补纯 encoder-decoder 在 8×10 特征上损失的空间细节。

---

## 4. 实验结果与分析

### 4.1 实验设置说明

- 单因素消融：**seed 0**；
- 最终 A+B+C、B+C：**seed 0/1/2**；
- 所有 run 训练 15 epoch，报告 best checkpoint；
- 主指标 image RMSE / AbsRel / δ1；
- 不同 run 来自不同 GPU/commit 的，单独注明；
- **不要在没有 seed 1/2 的表里写 seed 1/2**，可留空或标 `[待补]`。

### 4.2 Baseline 与损失函数

| 实验 | seed | best epoch | RMSE | AbsRel | δ1 |
|---|---:|---:|---:|---:|---:|
| MSE（baseline） | 0 | 11 | 0.1880 | 0.0414 | 0.9821 |
| BerHu | 0 | 11 | 0.1979 | 0.0404 | 0.9793 |
| L1 | 0 | 11 | 0.2242 | 0.0415 | 0.9744 |
| Scale-Invariant | 0 | 11 | 0.2360 | 0.0482 | 0.9748 |
| Log | 0 | 9 | 0.3701 | 0.0594 | 0.9676 |
| Gradient | 0 | 12 | 2.9538 | 1.0001 | 0.0000 |
| Normal | 0 | 9 | 2.9537 | 1.0003 | 0.0000 |

结论：

- MSE 最好；
- gradient/normal 不约束绝对深度，单独训练塌缩，只能做辅助项；
- log 后程退化；scale-inv 对尺度不敏感。

`[待填]` 如果课程要求 seed 0/1/2，需要补 L1/BerHu/深度噪声等组的 seed 1/2；
目前只有 seed 0。

### 4.3 数据增强

| 实验 | seed | RMSE | AbsRel | δ1 | 备注 |
|---|---:|---:|---:|---:|---|
| baseline | 0 | 0.1880 | 0.0414 | 0.9821 | |
| no_geometry | 0 | 0.1738 | 0.0368 | 0.9834 | 最好之一 |
| none | 0 | 0.1739 | 0.0368 | 0.9840 | 几何+颜色都关 |
| no_color | 0 | 0.1789 | 0.0386 | 0.9820 | |
| lighting | 0 | 0.1831 | 0.0409 | 0.9807 | 小收益 |
| depth_noise | 0 | 0.1861 | 0.0405 | 0.9821 | 几乎不变 |
| translate20 | 0 | 0.1854 | 0.0410 | 0.9811 | |
| no_norm | 0 | 0.1905 | 0.0410 | 0.9821 | 略差 |
| dynamic | 0 | 0.1933 | 0.0421 | 0.9803 | 点数分布不同 |
| grid | 0 | **0.1622** | 0.0348 | 0.9873 | 约 713 网格位置、非严格 500 点 |

结论：当前增广偏强；去掉几何/颜色更好；grid 不可直接和严格 500 比较。

### 4.4 上采样

| 实验 | seed | RMSE | Δ vs baseline `_1` | AbsRel | δ1 |
|---|---:|---:|---:|---:|---:|
| upproj（baseline `_1`） | 0 | 0.1833 | — | 0.0392 | 0.9816 |
| deconv2 | 0 | 0.1858 | +0.0025 | 0.0410 | 0.9809 |
| deconv3 | 0 | 0.1858 | +0.0025 | 0.0401 | 0.9822 |
| upconv | 0 | 0.1844 | +0.0011 | 0.0394 | 0.9817 |
| learned | 0 | 0.1875 | +0.0043 | 0.0408 | 0.9812 |

结论：差异在噪声内，upproj 没有劣势。

### 4.5 无效点处理

| 实验 | seed | RMSE | AbsRel | δ1 |
|---|---:|---:|---:|---:|
| zero（baseline） | 0 | 0.1880 | 0.0414 | 0.9821 |
| sparse | 0 | **0.1730** | 0.0362 | 0.9842 |
| sentinel | 0 | 0.1768 | 0.0370 | 0.9833 |
| mask | 0 | 0.1888 | 0.0416 | 0.9814 |

结论：sparse 和 sentinel 有效，mask 没有收益。

### 4.6 网络结构

| 实验 | seed | RMSE | AbsRel | δ1 | 说明 |
|---|---:|---:|---:|---:|---|
| baseline | 0 | 0.1880 | 0.0414 | 0.9821 | |
| multiscale | 0 | 0.1826 | 0.0398 | 0.9813 | 基本无收益 |
| **U-Net skips** | 0 | **0.1668** | 0.0348 | 0.9854 | 单结构最佳 |
| multiscale + skips | 0 | 0.1682 | 0.0345 | 0.9849 | 无叠加收益 |
| continued control | 0 | 0.1824 | 0.0397 | 0.9817 | 从 baseline 多训 5 轮 |
| CSPN-lite refiner | 0 | 0.1797 | 0.0385 | 0.9822 | 相对 control 仅好 0.0027 |

### 4.7 最终组合矩阵

| cell | 配置 | seed 0 RMSE | AbsRel | δ1 | 结论 |
|---|---|---:|---:|---:|---|
| baseline | aug + zero + 无 skips | 0.1880 | 0.0414 | 0.9821 | 参照 |
| A | none + zero | 0.1739 | 0.0368 | 0.9840 | 有效 |
| B | aug + sparse | 0.1730 | 0.0362 | 0.9842 | 有效 |
| C | aug + skips | 0.1668 | 0.0348 | 0.9854 | 有效 |
| A+B | none + sparse，无 skips | 0.5863 | 0.1729 | 0.7495 | **异常/过拟合** |
| A+C | none + skips | 0.1562 | 0.0316 | 0.9876 | 强 |
| B+C | aug + sparse + skips | 0.1496 | 0.0283 | 0.9880 | 很强 |
| **A+B+C** | none + sparse + skips | **0.1452** | 0.0277 | 0.9889 | **最佳** |
| A+B'+C | none + sentinel + skips | 0.1570 | 0.0317 | 0.9872 | 不如 sparse |

多 seed：

| 方案 | seed 0 | seed 1 | seed 2 | mean ± std |
|---|---:|---:|---:|---:|
| **A+B+C（lr 0.01）** | 0.1452 | 0.1450 | 0.1448 | **0.1450 ± 0.0002** |
| B+C | 0.1496 | 0.1505 | 0.1532 | **0.1511 ± 0.0019** |

> 上表是 lr=0.01 的矩阵；敏感性分析后最终方案把 lr 改为 **0.02**，
> 见 4.8。

### 4.8 参数敏感性

| 参数 | 取值 | seed | RMSE | 结论 |
|---|---|---:|---:|---|
| lr | 0.005 | 1 | 0.1677 | 更差 |
| lr | 0.01 | 1 | 0.1450 | 原配置 |
| lr | 0.01（3 seed） | 0/1/2 | 0.1450 ± 0.0002 | 原最终方案 |
| **lr** | **0.02（3 seed）** | **0/1/2** | **0.1336 ± 0.0010** | **新最终方案** |
| batch | 8（最终） | 1 | 0.1450 | 基准 |
| batch | 16 | 1 | 0.1664 | 更差 |
| epochs | 15（最终） | 1 | 0.1450 | 基准 |
| epochs | 20 | 1 | 0.1446 | 无收益 |

结论：

- **lr=0.02 在 seed 0/1/2 上稳定在 0.1336 ± 0.0010**，比 lr=0.01 的
  0.1450 低 0.0114，最终方案改用 lr=0.02；
- lr=0.005 和 batch=16 明显更差，保持 lr=0.02 / batch=8；
- epochs=20 没有收益，15 epoch 足够；
- seed 1 的正式 evaluate（`ab_sens_lr02_sd1/best.pth.tar`，epoch 12）：

| 口径 | RMSE | AbsRel | MAE | lg10 | δ1 | δ2 | δ3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| image | **0.1331** | 0.0243 | 0.0663 | 0.0105 | 0.9909 | 0.9986 | 0.9997 |
| pixel | 0.1569 | 0.0243 | 0.0663 | 0.0105 | 0.9909 | 0.9986 | 0.9997 |

`diagnose_val.py` 的 per-image CSV 还没保存，建议补一次确认无负值/极端图。

### 4.9 定性分析

需要插入的图：

1. **深度可视化四联图**：
   `RGB | SPARSE | GT | PRED`
   在图中圈出：
   - 物体边界（桌沿、椅背、门框）；
   - 无纹理区域（白墙、桌面）；
   - 稀疏点稀少区域。
2. **误差图**：`|PRED - GT|`，观察误差集中在哪些区域。
3. **边界/纹理分桶**：`analyze.py` 输出的 `boundary.csv`、`texture.csv`；
   画 RMSE vs 梯度/局部方差曲线。

写作提示：

- 边界：模型是否把前景深度“抹”到背景；
- 无纹理：是否出现飞点/块状伪影；
- 稀疏点：点数少时是否更依赖 RGB 先验；
- A+B 异常组可以放一张失败图，解释“无增广 + sparse 无 skips”的泛化崩溃。

生成命令：

```bash
python -m scripts.evaluate --checkpoint runs/ablations/ab_final_none_sparse_skip_sd1/best.pth.tar --save-samples 8
python -m scripts.analyze  --checkpoint runs/ablations/ab_final_none_sparse_skip_sd1/best.pth.tar
```

### 4.10 与论文协议对照（P3，已完成）

P3 使用 Lua 对齐配置：

```text
lua_probabilistic + Lighting 0.1 + Nesterov
+ geo 240·s / ±2.5° + RGB bicubic / 深度 nearest
+ lr 0.01 ×0.2 / 5 epoch + batch 16 / 20 epoch + clip 1.0
+ seed 0
```

| 点数 | 论文 RMSE | P3 RMSE | RMSE gap | 论文 REL | P3 REL | 论文 δ1 | P3 δ1 | best epoch |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.351 | **0.3583** | +2.1% | 0.078 | 0.0872 | 92.8 | 91.81 | 20 |
| 50 | 0.281 | **0.2870** | +2.1% | 0.059 | 0.0663 | 95.5 | 95.08 | 20 |
| 200 | 0.230 | **0.2214** | **−3.7%** | 0.044 | 0.0491 | 97.1 | 97.11 | 20 |

结论：

1. **RMSE 趋势和数值都对得很好**：20/50 只差约 2.1%，200 点甚至略好于论文；
2. **AbsRel 约高 12%**，δ1 接近；可能来自 `depth_resize_interpolation=nearest`、
   `clip_grad_norm=1.0`、验证集固定采样、数据版本；
3. 三个配置的 **best epoch 都是 20（最后一轮）**，说明 20 epoch 还没完全饱和；
   可以补 25/30 epoch 看是否还能提升，但当前差距已经很小；
4. 注意：**不要拿课程最终方案 0.1331 和论文 0.230 直接比**，两者协议不同。
   论文对照只看 P3 这张表。

`[建议]` 报告里写：

```text
P3 在 20/50/200 点上的 RMSE 与论文分别相差 +2.1% / +2.1% / −3.7%，
趋势一致；绝对差异主要来自数据版本、采样细节和训练随机性。
```

### 4.11 模型新颖性与问题分析

可以写：

1. **组合收益**：U-Net skips + sparse + none 的交互；
   A+B 无 skips 时泛化崩溃，说明结构/训练稳定性对组合很关键；
2. **出乎意料的结果**：
   - 去掉增广反而更好；
   - multiscale 单独和与 skips 组合都没有收益；
   - refiner 相对“多训 5 轮”的 control 只提升 0.0027；
   - lr=0.02 在 seed 0/1/2 上稳定在 0.1336 ± 0.0010，
     比原 lr=0.01 的 0.1450 明显更好；
3. **踩坑与解决**：
   - sparse 前端 + lr 0.01 早期 NaN → 梯度裁剪 + NaN 守卫；
   - bicubic 同时作用于深度 → ringing 产生虚假有效点，train absrel 200+ → 深度改用 nearest；
   - 原版 `lg10` 对负预测不裁剪 → NaN；
   - best checkpoint 被少数负值预测图 hijack → 诊断脚本、评估口径；
   - 实验结果目录自动编号，避免手动删 summary。

---

## 5. 结论与展望

- 最终方案 A+B+C + lr=0.02：训练验证集 best **0.1336 ± 0.0010**（seed 0/1/2），
  seed 1 正式 evaluate **0.1331**，较课程 baseline 0.1880 降低约 29.2%；
- U-Net skips 是最大单因素收益；none 和 sparse 在组合中继续有效；
- multiscale、refiner 没有显著收益；增广在当前训练预算下偏强；
- P3 论文协议：20/50/200 点 RMSE **0.3583 / 0.2870 / 0.2214**，
  与论文相差 +2.1% / +2.1% / −3.7%，趋势一致，实现基本正确；
- 局限：大部分消融只有 seed 0；最终方案 3 seed；只做 NYU；
- 展望：
  - 对关键结论补更多 seed；
  - 在 lr=0.02 的 best checkpoint 上补 diagnose（evaluate 已完成）；
  - P3 的 best epoch 都是最后一轮，可试 25/30 epoch；
  - 测试 KITTI、真实稀疏深度、不同点数；
  - 更系统的超参搜索和消融交互分析。

---

## 6. 附录

### 6.1 实验目录与命名

- 训练：`runs/ablations/<run_name>_sd<seed>/`
- 日志：`runs/ablations/logs/<run_name>_sd<seed>.log`
- 评估：`eval/<split>/<checkpoint名>_<refined|coarse>/`
- 分析：`analysis/<split>/<checkpoint名>/`
- 汇总：`python -m scripts.summarize_runs` / `scripts/plot_curves.py`

### 6.2 复现命令

```bash
# 课程 baseline
SEED=0 bash scripts/ablation/00_baseline/baseline.sh

# 最终方案：A+B+C + lr=0.02
SEED=0 bash scripts/ablation/07_final/sensitivity/lr02.sh
SEED=1 bash scripts/ablation/07_final/sensitivity/lr02.sh
SEED=2 bash scripts/ablation/07_final/sensitivity/lr02.sh

# 评估 + 诊断（seed 1 作代表）
python -m scripts.evaluate --checkpoint runs/ablations/ab_sens_lr02_sd1/best.pth.tar
python -u -m scripts.diagnose_val --checkpoint runs/ablations/ab_sens_lr02_sd1/best.pth.tar
```

### 6.3 代码结构

```text
s2d/
├── config.py          超参
├── data/              dataset / transforms / sparse
├── models/            encoder / decoder / enhancements / invalid_points
├── losses.py          7 种损失
├── metrics.py         image / pixel
├── engine.py          train / evaluate
├── training.py        分阶段训练
└── reporting.py       已完成 run 的读取
scripts/
├── train.py / evaluate.py / analyze.py
├── summarize_runs.py / plot_curves.py
└── ablation/          按组划分的实验脚本
```

### 6.4 待补清单

- [ ] seed 1/2 的损失/增强表（如课程要求）
- [x] 论文协议 P3 的 20/50/200 实验：0.3583 / 0.2870 / 0.2214
- [ ] 定性图：四联图、误差图、分桶曲线
- [x] lr=0.02 的 seed 0/2 确认结果：0.1336 ± 0.0010
- [x] lr=0.02 最终 checkpoint 的正式 evaluate：0.1331 / AbsRel 0.0243 / δ1 0.9909
- [ ] lr=0.02 最终 checkpoint 的 diagnose / per_image CSV
- [ ] GPU 显存等环境细节
