# 当前实验结果汇总

数据来源：`results/`，共 **51 个 completed run**。  
其中：

- `baseline_1` 与 `ab_base_sd0` 的配置和指标完全相同，是重复结果；
- 因此下面是 **50 个主实验（含三个 baseline run）** 的汇总；
- 网络结构 5 个、最终组合 9 个、参数敏感性 6 个、论文协议 5 个 run 已全部纳入；
- 论文协议里的 `ab_paper20_sd0` / `ab_paper50_sd0` 是 **Lua 对齐之前**的旧配置
  （`probabilistic`、no-Lighting、无 Nesterov），不作为 P3 结果；
  真正的 P3 是 `ab_paper_lua20/50/200_sd0*`。
- 注意：`ab_struct_ms_sd0_1`、`ab_struct_ms_skip_sd0`、`ab_struct_refiner_sd0`、
  `ab_struct_cont_sd0`、`ab_base_sd0_2` 没有 `run_info.json`，
  且 `init_checkpoint` 指向 `C:\cpp\cv\Sparse-to-dense-FDU-2026CV-main`，
  说明它们来自另一个 checkout；指标可用，但代码版本/环境无法从 `run_info` 追溯。

自动生成的明细：

- `results/_summary/summary.csv`
- `results/_summary/summary.md`

---

## 1. 基线

| run | 做法 | best epoch | val RMSE | AbsRel | δ1 | 说明 |
|---|---|---:|---:|---:|---:|---|
| `ab_base_sd0` | 课程 baseline：ResNet50 + upproj + RGBD + 严格 500 点 + ImageNet 归一化 + no-Lighting + MSE + clip 1.0 | 11 | **0.1880** | 0.0414 | 0.9821 | 主 baseline（commit 4622dd59） |
| `ab_base_sd0_1` | 同上（完全相同的配置） | 13 | **0.1833** | 0.0392 | 0.9816 | 同配置重跑（commit 7e5c899） |
| `ab_base_sd0_2` | 同上（完全相同的配置） | 15 | **0.1850** | 0.0404 | 0.9814 | 同配置重跑（无 run_info） |

三次同配置运行的均值约 **0.1854**，极差 **0.0047（约 2.5%）**，
可以当作单 seed 的粗略噪声水平。
因此 **ΔRMSE 小于约 0.005 的结果不应视为显著**。

`baseline_1` 与 `ab_base_sd0` 完全相同，不单独列出。

---

## 2. 损失函数

对比基线：`ab_base_sd0`（0.1880）。

| 损失 | 做法 | best epoch | val RMSE | Δ vs baseline | AbsRel | δ1 | 结论 |
|---|---|---:|---:|---:|---:|---:|---|
| **MSE（baseline）** | 只在 `target > 0` 的有效像素上求平方误差均值 | 11 | 0.1880 | — | 0.0414 | 0.9821 | 最好 |
| BerHu | Reverse Huber：`\|e\| ≤ c` 用 L1，否则用 L2；`c = 0.2·max\|e\|` | 11 | 0.1979 | +0.0099 | 0.0404 | 0.9793 | 略差 |
| L1 | 有效像素上的绝对误差均值 | 11 | 0.2242 | +0.0362 | 0.0415 | 0.9744 | 明显差 |
| Scale-Invariant | 记 `d = log(pred) - log(target)`，`mean(d²) - 0.5·mean(d)²` | 11 | 0.2360 | +0.0480 | 0.0482 | 0.9748 | 明显差 |
| Log | `mean(\|log(pred) - log(target)\|)`，取 log 前对预测做正数裁剪 | 9 | 0.3701 | +0.1821 | 0.0594 | 0.9676 | 不稳定：best 0.370，last 0.606 |
| Gradient | 比较 pred 与 target 的 x/y 方向**梯度幅值**，做 L1 匹配；不约束绝对深度 | 12 | 2.9538 | +2.7658 | 1.0001 | 0.0000 | **不能单独使用** |
| Normal | 由深度差分构造表面法向，优化 `1 - cos_sim`；不约束绝对深度 | 9 | 2.9537 | +2.7657 | 1.0003 | 0.0000 | **不能单独使用** |

结论：

- 在这套 500 点 + MSE 配方下，**MSE 仍然最好**；
- `gradient` / `normal` 是几何一致性损失，**不约束绝对深度**，单独训练时模型塌缩到常数深度，RMSE≈2.95、δ1=0。它们只能作为辅助项（如 `MSE + λ·gradient`），不能替代主损失；
- `log` 后程明显退化，需要检查数值稳定性和输出约束；
- `scale_inv` 本身对尺度不敏感，RMSE 不能直接反映其结构效果。

---

## 3. 数据增强

对比基线：`ab_base_sd0`（0.1880）。  
其中 `spars_grid` 和 `spars_dynamic` 改变了采样点数，见备注。

| 实验 | 做法 | best epoch | val RMSE | Δ vs baseline | AbsRel | δ1 | 备注 |
|---|---|---:|---:|---:|---:|---:|---|
| **baseline** | 几何增广（缩放 1–1.5、旋转 ±5°、翻转 0.5）+ ColorJitter 0.4；translate 0，Lighting 0，noise 0 | 11 | 0.1880 | — | 0.0414 | 0.9821 | |
| no_geometry | 关闭缩放/旋转/翻转，保留 ColorJitter | 13 | **0.1738** | **−0.0142** | 0.0368 | 0.9834 | |
| none | 几何增广和颜色抖动都关闭 | 13 | **0.1739** | **−0.0141** | 0.0368 | 0.9840 | |
| no_color | ColorJitter 强度设为 0，保留几何增广 | 13 | 0.1789 | −0.0092 | 0.0386 | 0.9820 | |
| lighting | 开启 AlexNet PCA Lighting，强度 0.1 | 13 | 0.1831 | −0.0049 | 0.0409 | 0.9807 | |
| translate20 | 训练时随机平移 ±20 像素 | 11 | 0.1854 | −0.0027 | 0.0410 | 0.9811 | 与 `_1` baseline 比则 +0.0021 |
| depth_noise | 只给被选中的稀疏深度点加高斯噪声，std=0.05 | 13 | 0.1861 | −0.0019 | 0.0405 | 0.9821 | 几乎无变化 |
| no_norm | 关闭 ImageNet 归一化（只保留 /255） | 10 | 0.1905 | +0.0025 | 0.0410 | 0.9821 | 略差 |
| spars_dynamic | 动态均匀采样：每图随机 100–1000 个点 | 14 | 0.1933 | +0.0052 | 0.0421 | 0.9803 | 点数分布不同，不可直接比 |
| spars_grid | 每 10 像素取一个网格点；228×304 约 713 个位置、约 500 个有效点，忽略 `num_samples` | 10 | **0.1622** | **−0.0259** | 0.0348 | 0.9873 | **不是严格/随机 500 点** |

结论：

- **当前的几何增广和 ColorJitter 在这套配方下没有带来收益**，去掉后反而更好；
- Lighting 和深度噪声影响很小；
- 关闭 ImageNet 归一化略差；
- `spars_grid` 的“最好”不能和 500 点实验直接比较：step=10 时有 713 个网格位置，
  有效点约 500 但随图像变化，而且 `num_samples` 被忽略；`dynamic_uniform` 也改变了点数分布。

---

## 4. 上采样

对比基线：`ab_base_sd0_1`（0.1833，同 commit 7e5c899；这批 up 实验也是 7e5c899）。

| 实验 | 做法 | best epoch | val RMSE | Δ vs baseline | AbsRel | δ1 | 结论 |
|---|---|---:|---:|---:|---:|---:|---|
| **baseline `_1`** | upproj：Unpool + 双分支 5×5/3×3 卷积 + 残差 | 13 | 0.1833 | — | 0.0392 | 0.9816 | |
| deconv2 | 4 级 `ConvTranspose2d(k=2, s=2)` → BN → ReLU | 9 | 0.1858 | +0.0025 | 0.0410 | 0.9809 | 无提升 |
| deconv3 | 4 级 `ConvTranspose2d(k=3, s=2, p=1, op=1)` → BN → ReLU | 13 | 0.1858 | +0.0025 | 0.0401 | 0.9822 | 无提升 |
| upconv | Unpool（零填充上采样）→ 5×5 卷积 → BN → ReLU | 13 | 0.1844 | +0.0011 | 0.0394 | 0.9817 | 无提升 |
| learned | 保留 upproj，最后用两层可学习头替代 `conv3 + bilinear` | 10 | 0.1875 | +0.0043 | 0.0408 | 0.9812 | 略差 |

结论：这四种上采样方案差异都在噪声范围内，**没有明显优于 upproj**。

---

## 5. 无效点处理

对比基线：`ab_base_sd0`（0.1880）。

| 实验 | 做法 | best epoch | val RMSE | Δ vs baseline | AbsRel | δ1 | 结论 |
|---|---|---:|---:|---:|---:|---:|---|
| **baseline** | `zero`：无效深度保持 0，输入通道不变 | 11 | 0.1880 | — | 0.0414 | 0.9821 | |
| sparse | 两层掩码卷积 `1→16→1` 处理深度，再拼回 RGB + 传播后的 mask；输入 4→5 通道 | 13 | **0.1730** | **−0.0151** | 0.0362 | 0.9842 | 最好 |
| sentinel | 无效位置填 `-1.0` 负值标记，输入通道不变 | 10 | **0.1768** | **−0.0112** | 0.0370 | 0.9833 | 有效 |
| mask | 追加一个 0/1 有效掩码通道；输入 4→5 通道 | 9 | 0.1888 | +0.0007 | 0.0416 | 0.9814 | 基本不变 |

结论：**`sparse` 和 `sentinel` 是当前最稳定、收益最大的两个改动**；`mask` 没有收益。

---

## 6. 网络结构

对比基线：`ab_base_sd0`（0.1880，也是 refiner / continued 的初始化 checkpoint 来源）。

| 实验 | 做法 | best epoch | val RMSE | Δ vs baseline | AbsRel | δ1 | 说明 |
|---|---|---:|---:|---:|---:|---:|---|
| **baseline** | 无结构改动：ResNet50 → 1×1 瓶颈 → upproj → conv3 → bilinear | 11 | 0.1880 | — | 0.0414 | 0.9821 | |
| multiscale (aspp) | 瓶颈后接 ASPP-lite：1×1 + 空洞率 1/2/3 的 3×3 四分支，残差融合 | 13 | 0.1826 | −0.0054 | 0.0398 | 0.9813 | 与重跑基线 0.1850 比基本无变化 |
| **U-Net skips** | 解码器四级分别融合 layer3 / layer2 / layer1 / stem | 8 | **0.1668** | **−0.0212** | 0.0348 | 0.9854 | 单结构最佳 |
| multiscale + skips | 同时开启上述两个结构改动 | 13 | **0.1682** | **−0.0198** | 0.0345 | 0.9849 | 与单独 skips 基本持平 |
| continued control | 从 baseline best 初始化，不用 refiner，继续训练 5 epoch（joint lr） | 5 | 0.1824 | −0.0056 | 0.0397 | 0.9817 | 精炼实验的计算量对照 |
| **CSPN-lite refiner** | 从 baseline best 初始化；3 epoch 冻结主网络只训精炼头 + 5 epoch 联合微调 | 5 (joint) | **0.1797** | −0.0083 | 0.0385 | 0.9822 | refiner_only best 0.1819@3；joint best 0.1797@5；last 0.1850 |

结论：

1. **U-Net skips 是收益最大的结构改动**：0.1668，比 baseline 好约 0.021。
2. **只加 multiscale 基本没有收益**：0.1826，与 baseline 重跑（0.1833/0.1850）差异在噪声内。
3. **multiscale + skips 没有比单独 skips 更好**：0.1682 vs 0.1668，多尺度没有叠加收益。
4. **CSPN-lite refiner 的收益很小**：
   - refiner 0.1797 vs 同样初始化、多训 5 轮的 continued control 0.1824，
     只差 **0.0027**，小于 baseline 的单 seed 波动；
   - 也就是说，refiner 的“提升”有相当一部分只是多训练了 5 轮；
   - refiner 的 `last` 是 0.1850，后程变差，必须用 `joint_best`，不要用 last。
5. 结构实验来自另一个 checkout，且缺 `run_info.json`；报告中引用时注明这一点。

---

## 7. 最终组合矩阵（2×2×2）

三个因素：

- **A**：关闭几何增广和 ColorJitter；
- **B**：无效点用 `sparse`；
- **C**：开启 U-Net skips。

对比基线：`ab_base_sd0`（0.1880）。

| cell | 做法 | best epoch | val RMSE | Δ vs baseline | AbsRel | δ1 | 结论 |
|---|---|---:|---:|---:|---:|---:|---|
| baseline | 默认：baseline aug + zero + 无 skips | 11 | 0.1880 | — | 0.0414 | 0.9821 | 参照 |
| A | none + zero + 无 skips | 13 | 0.1739 | −0.0141 | 0.0368 | 0.9840 | 有效 |
| B | baseline aug + sparse + 无 skips | 13 | 0.1730 | −0.0150 | 0.0362 | 0.9842 | 有效 |
| C | baseline aug + zero + skips | 8 | 0.1668 | −0.0212 | 0.0348 | 0.9854 | 有效 |
| A+B | none + sparse + 无 skips | 6 | **0.5863** | +0.3983 | 0.1729 | 0.7495 | **异常，不能使用** |
| A+C | none + zero + skips | 13 | **0.1562** | −0.0318 | 0.0316 | 0.9876 | 强 |
| B+C | baseline aug + sparse + skips | 10 | **0.1496** | −0.0384 | 0.0283 | 0.9880 | 很强 |
| **A+B+C** | none + sparse + skips | 10 | **0.1452** | **−0.0428** | 0.0277 | 0.9889 | **当前最佳** |
| A+B'+C | none + sentinel + skips | 13 | 0.1570 | −0.0310 | 0.0317 | 0.9872 | 不如 sparse |

说明：

- `A+B` 是明显的异常组合：train RMSE 约 0.21，val RMSE 约 0.586，
  训练/验证差距极大，属于过拟合/泛化崩溃；加上 skips（A+B+C）后完全恢复。
  因此**不要单独使用 none + sparse**。
- `sparse` 版明显优于 `sentinel` 版（seed 0：0.1452 vs 0.1570）。
- 矩阵表的数值是 seed 0、lr=0.01；A+B+C 和 B+C 已补 seed 1/2，见下表。
- 敏感性分析后最终方案把 lr 改为 **0.02**，结果见下一节。

### 多 seed 复现

| 方案 | seed 0 | seed 1 | seed 2 | mean ± std |
|---|---:|---:|---:|---:|
| **A+B+C（none + sparse + skips）** | 0.1452 | 0.1450 | 0.1448 | **0.1450 ± 0.0002** |
| B+C（baseline aug + sparse + skips） | 0.1496 | 0.1505 | 0.1532 | **0.1511 ± 0.0019** |

结论：

- **A+B+C 在三个 seed 上都非常稳定**，均值 0.1450，std 仅 0.0002；
- B+C 的 seed 波动更大（0.1496–0.1532），均值 0.1511；
- A+B+C 平均比 B+C 好 **0.0061**，超过 baseline 的 ~0.005 波动，
  可以认为优势基本成立；
- seed 0 来自 commit `1c01f669`，seed 1/2 来自 commit `cfb77883`；
  严格比较时最好在同一 commit 下重跑，但两套代码的训练配置一致。
- 目前没有 seed 3 的结果。

### 最终方案评估（A+B+C, lr=0.02, seed 1）

`evaluate.py` 在 `ab_sens_lr02_sd1/best.pth.tar`（epoch 12）上的结果：

| 口径 | N | RMSE | AbsRel | MAE | lg10 | δ1 | δ2 | δ3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| image | 654 | **0.1331** | 0.0243 | 0.0663 | 0.0105 | 0.9909 | 0.9986 | 0.9997 |
| pixel | 45,330,048 | 0.1569 | 0.0243 | 0.0663 | 0.0105 | 0.9909 | 0.9986 | 0.9997 |

说明：

- `image` 口径与 baseline、论文表格的对照口径一致（PyTorch 原版 `main.py`
  验证 `batch_size=1`，Lua `main.lua:32-35` 同理），主表用 **RMSE 0.1331**；
- `pixel` 口径 RMSE 0.1569，属于聚合方式差异，AbsRel/MAE/δ 与 image 一致；
- 三 seed 的训练验证集 best 均值为 **0.1336 ± 0.0010**，seed 1 的正式 evaluate
  为 0.1331，和训练日志一致；
- 之前 lr=0.01 的 evaluate（0.1450 / pixel 0.1686）保留作历史对比；
- lr=0.02 的 `per_image_best.csv` 尚未保存，建议补一次 `diagnose_val.py`，
  确认没有负值/极端图后再定稿。

## 8. 参数敏感性（最终方案 A+B+C）

围绕 A+B+C 最终方案，固定 500 点、none、sparse、skips，只改一个训练超参数。
最终配置已从 `lr=0.01 / batch=8 / epochs=15` 更新为
**`lr=0.02 / batch=8 / epochs=15`**。

| 配置 | seed | best epoch | val RMSE | AbsRel | δ1 | 结论 |
|---|---:|---:|---:|---:|---:|---|
| lr=0.005 | 1 | 14 | 0.1677 | 0.0340 | 0.9846 | 明显更差 |
| lr=0.01（3 seed） | 0/1/2 | — | **0.1450 ± 0.0002** | 0.0276 | 0.9891 | 原最终方案 |
| **lr=0.02（3 seed）** | 0/1/2 | — | **0.1336 ± 0.0010** | 0.0242 | 0.9908 | **新最终方案** |
| lr=0.02 | 0 | 7 | 0.1348 | 0.0246 | 0.9907 | |
| lr=0.02 | 1 | 12 | 0.1331 | 0.0243 | 0.9909 | |
| lr=0.02 | 2 | 14 | 0.1330 | 0.0237 | 0.9908 | |
| batch=16 | 1 | 13 | 0.1664 | 0.0341 | 0.9847 | 明显更差 |
| epochs=20 | 1 | 14 | 0.1446 | 0.0274 | 0.9890 | 无收益 |

结论：

1. **lr=0.02 在 seed 0/1/2 上都稳定在 0.13 左右**：
   0.1348 / 0.1331 / 0.1330，均值 **0.1336 ± 0.0010**；
2. 比 lr=0.01 的 0.1450 低 **0.0114**，明显优于 baseline 的 ~0.005 波动；
3. **lr=0.005 和 batch=16 都明显更差**，因此保持 `lr=0.02 / batch=8`；
4. **epochs=20 没有收益**：0.1446 vs 0.1450，best epoch 仍出现在 14；
5. 最终方案改为 **A+B+C + lr=0.02**，seed 1 正式 evaluate 已完成，
   0.1331 / AbsRel 0.0243 / δ1 0.9909；diagnose 待补。

## 9. 论文协议 P3 复现

真正的 P3 是 `ab_paper_lua20/50/200_sd0*`，配置已经对齐 Lua：

```text
lua_probabilistic + Lighting 0.1 + Nesterov
+ geo 240·s / ±2.5° + RGB bicubic / 深度 nearest
+ lr 0.01 ×0.2 / 5 epoch + batch 16 / 20 epoch + clip 1.0
+ seed 0
```

旧目录 `ab_paper20_sd0` / `ab_paper50_sd0` 是 Lua 对齐前的配置，
`ab_paper200_sd0*` 是 failed，均不用于 P3 对比。

| 点数 | 论文 RMSE | P3 RMSE | RMSE gap | 论文 REL | P3 REL | 论文 δ1 | P3 δ1 | best epoch |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.351 | **0.3583** | +2.1% | 0.078 | 0.0872 | 92.8 | 91.81 | 20 |
| 50 | 0.281 | **0.2870** | +2.1% | 0.059 | 0.0663 | 95.5 | 95.08 | 20 |
| 200 | 0.230 | **0.2214** | **−3.7%** | 0.044 | 0.0491 | 97.1 | 97.11 | 20 |

结论：

1. **RMSE 趋势和数值都对得很好**：20/50 只差约 2.1%，200 点甚至略好于论文；
2. **AbsRel 约高 12%**（0.087 vs 0.078 等），δ1 接近；可能与
   `depth_resize_interpolation=nearest`、`clip_grad_norm=1.0`、
   验证集固定采样、数据版本有关；
3. 三个配置的 **best epoch 都是 20（最后一轮）**，说明 20 epoch 还没完全饱和；
   可以补 25/30 epoch 看是否还能提升，但当前差距已经很小；
4. 这组结果足以说明 **P3 实现基本正确**，报告里可以放心使用趋势对照。

## 10. 总体结论

1. **baseline 约 0.183–0.188**（三次同配置：0.1880 / 0.1833 / 0.1850），
   极差 0.0047，单 seed 波动不可忽略。
2. **最终组合结果**：
   - **A+B+C + lr=0.02（none + sparse + skips）：0.1336 ± 0.0010（seed 0/1/2），当前最佳**；
     seed 1 正式 evaluate：RMSE 0.1331 / AbsRel 0.0243 / δ1 0.9909；
   - A+B+C + lr=0.01（原配置）：0.1450 ± 0.0002；
   - B+C（aug + sparse + skips）：0.1511 ± 0.0019（seed 0/1/2）；
   - A+C（none + skips）：0.1562（seed 0）；
   - A+B（none + sparse，无 skips）：0.5863，**异常/过拟合，不可用**；
   - sentinel 版（A+B'+C）：0.1570（seed 0），不如 sparse。
3. **单因素**：skips 0.1668、sparse 0.1730、none 0.1739；
   multiscale + skips 0.1682，没有叠加收益。
4. **损失函数**：MSE 最好；L1/BerHu/ScaleInvariant/Log 都更差；`gradient`/`normal` 不能单独用。
5. **上采样**：四种方案没有显著差异，upproj 没有劣势。
6. **数据增强目前偏强**：去掉几何增广/颜色抖动反而提升，说明增广强度和 15 epoch 的训练预算不匹配。
7. **`spars_grid` 虽然数值最好，但不是严格 500 点**：228×304、step=10 时
   有 713 个网格位置，有效点约 500 且随图变化，`num_samples` 被忽略，
   空间分布也是规则网格而不是随机采样，不能和严格 500 点混排。
8. **参数敏感性**：lr=0.02 在 seed 0/1/2 上稳定在 **0.1336 ± 0.0010**，
   明显优于 lr=0.01 的 0.1450；lr=0.005、batch=16 更差，epochs=20 没有收益。
   最终方案已改用 lr=0.02。
9. **论文协议 P3**：20/50/200 点 RMSE 为 0.3583 / 0.2870 / 0.2214，
   相对论文 0.351 / 0.281 / 0.230 的差距为 +2.1% / +2.1% / −3.7%，
   趋势一致，复现水平良好；AbsRel 略高约 12%，δ1 接近。

---

## 11. 建议

1. 报告里用三次 baseline 的均值 **0.1854 ± 0.0024** 作为参照，
   并注明同配置重跑的极差约 0.005。
2. **最终方案定为 A+B+C + lr=0.02（none + sparse + skips）**：
   seed 0/1/2 均值 **0.1336 ± 0.0010**，比 lr=0.01 的 0.1450 和
   B+C 的 0.1511 都更好；B+C 可作为关闭增广风险较高的备选。
3. `A+B`（none + sparse，无 skips）虽然矩阵里存在，但 val RMSE 0.5863、
   train/val 差距巨大，属于过拟合/泛化崩溃，**不要作为最终方案**。
4. refiner 实验要同时报告 `refiner_only_best`、`joint_best` 和 `continued_control`，
   不要只报 joint best；当前 refiner 相对 control 的 0.0027 提升不显著。
5. `gradient` / `normal` 如果还要保留，改成辅助损失：
   `loss = MSE + λ_g · gradient + λ_n · normal`，不要单独作为 criterion。
6. `log` / `scale_inv` 需要检查训练后程的数值稳定性；报告时同时给出 best 和 last，不要只报 best。
7. 跑 `spars_grid` / `dynamic_uniform` 时，在表中明确标注实际采样点数，不要和严格 500 点混排。
8. 对关键 run 用 `scripts/evaluate.py` 和 `scripts/diagnose_val.py` 检查负值预测/极端图；
   当前 `results/` 只有指标，没有 checkpoint。
9. 结构实验缺少 `run_info.json`，且来自另一个 checkout；建议在服务器上补跑或补齐
   git commit / 数据版本记录，否则报告里的来源无法追溯。
10. **补 lr=0.02 的 diagnose**：正式 evaluate 已完成（0.1331），
    但 `per_image_best.csv` 还没保存；用
    `runs/ablations/ab_sens_lr02_sd1/best.pth.tar` 跑一次 `diagnose_val.py`，
    确认没有负值/极端图。
