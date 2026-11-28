# 当前实验结果汇总

数据来源：`results/`，共 **31 个 completed run**。  
其中：

- `baseline_1` 与 `ab_base_sd0` 的配置和指标完全相同，是重复结果；
- 因此下面是 **30 个主实验（含三个 baseline run）** 的汇总；
- 网络结构 5 个 run 已全部纳入；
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

## 7. 总体结论

1. **baseline 约 0.183–0.188**（三次同配置：0.1880 / 0.1833 / 0.1850），
   极差 0.0047，单 seed 波动不可忽略。
2. **最有效的改动**：
   - U-Net skips：0.1668（−0.021）；
   - multiscale + skips：0.1682（−0.020）；
   - 无效点 `sparse`：0.1730（−0.015）；
   - 无效点 `sentinel`：0.1768（−0.011）；
   - 去掉几何增广：0.1738（−0.014）；
   - 去掉全部训练增广：0.1739（−0.014）；
   - 去掉 ColorJitter：0.1789（−0.009）。
3. **网络结构**：skips 明显有效；单独 multiscale 基本无效；ms+skip 没有叠加收益；
   refiner 相对“多训 5 轮”的对照只提升 0.0027，证据不足。
4. **损失函数**：MSE 最好；L1/BerHu/ScaleInvariant/Log 都更差；`gradient`/`normal` 不能单独用。
5. **上采样**：四种方案没有显著差异，upproj 没有劣势。
6. **数据增强目前偏强**：去掉几何增广/颜色抖动反而提升，说明增广强度和 15 epoch 的训练预算不匹配。
7. **`spars_grid` 虽然数值最好，但不是严格 500 点**：228×304、step=10 时
   有 713 个网格位置，有效点约 500 且随图变化，`num_samples` 被忽略，
   空间分布也是规则网格而不是随机采样，不能和严格 500 点混排。

---

## 8. 建议

1. 报告里用三次 baseline 的均值 **0.1854 ± 0.0024** 作为参照，
   并注明同配置重跑的极差约 0.005。
2. 对 `ab_struct_skip`、`ab_struct_ms_skip`、`ab_inv_sparse`、`ab_inv_sentinel`、
   `ab_aug_no_geometry`、`ab_aug_none` 补 seed 1/2，确认收益是否稳定。
3. refiner 实验要同时报告 `refiner_only_best`、`joint_best` 和 `continued_control`，
   不要只报 joint best；当前 refiner 相对 control 的 0.0027 提升不显著。
4. `gradient` / `normal` 如果还要保留，改成辅助损失：
   `loss = MSE + λ_g · gradient + λ_n · normal`，不要单独作为 criterion。
5. `log` / `scale_inv` 需要检查训练后程的数值稳定性；报告时同时给出 best 和 last，不要只报 best。
6. 跑 `spars_grid` / `dynamic_uniform` 时，在表中明确标注实际采样点数，不要和严格 500 点混排。
7. 对关键 run 用 `scripts/evaluate.py` 和 `scripts/diagnose_val.py` 检查负值预测/极端图；
   当前 `results/` 只有指标，没有 checkpoint。
8. 结构实验缺少 `run_info.json`，且来自另一个 checkout；建议在服务器上补跑或补齐
   git commit / 数据版本记录，否则报告里的来源无法追溯。
