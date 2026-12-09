# 消融实验脚本

每个实验一个 bash 文件，按消融部分分子目录。所有实验共用 `_common.sh` 里的
基线和 `run_experiment` 函数。

## 基线

```
ResNet50 + upproj + RGBD + 500 点
ImageNet 归一化开 + Lighting 关 + MSE
训练增广：几何增广开 + ColorJitter 0.4；translate 0、depth noise 0、uniform
```

对应命令是 `00_baseline/baseline.sh`；其余实验只覆盖一个维度。

## 目录结构

```
scripts/ablation/
├── _common.sh                       公共基线参数 / run_experiment
├── 00_baseline/
│   ├── baseline.sh
│   └── baseline_lr02.sh
├── 01_loss/
│   ├── l1.sh
│   ├── berhu.sh
│   ├── gradient.sh
│   ├── normal.sh
│   ├── log.sh
│   └── scale_inv.sh
├── 02_augmentation/
│   ├── no_geometry.sh
│   ├── no_color.sh
│   ├── none.sh
│   ├── translate20.sh
│   ├── lighting.sh
│   ├── depth_noise.sh
│   ├── sparsifier_dynamic.sh
│   ├── sparsifier_grid.sh
│   └── no_normalize.sh
├── 03_upsampling/
│   ├── deconv2.sh
│   ├── deconv3.sh
│   ├── upconv.sh
│   └── learned.sh
├── 04_invalid_points/
│   ├── sentinel.sh
│   ├── mask.sh
│   └── sparse.sh
├── 05_network/
│   ├── multiscale.sh
│   ├── unet_skips.sh
│   ├── multiscale_unet_skips.sh
│   ├── refiner.sh
│   └── continued_control.sh
├── 06_sampling/
│   ├── paper20.sh
│   ├── paper50.sh
│   └── paper200.sh
└── 07_final/
    ├── A_B_none_sparse.sh
    ├── A_C_none_skip.sh
    ├── B_C_aug_sparse_skip.sh
    ├── A_B_C_none_sparse_skip.sh
    ├── A_B_C_ms_none_sparse_skip.sh
    ├── A_B_C_none_sentinel_skip.sh
    └── sensitivity/
        ├── lr005.sh
        ├── lr02.sh
        ├── batch16.sh
        └── epochs20.sh
```

每个 seed 共 36 个 run：基线 1 + 损失 6 + 增强 9 + 上采样 4 + 无效点 3
+ 结构 5 + 论文协议 3 + 最终组合 5（含 sentinel 变体 1 个）。

## 每个脚本做什么

下表的「run 名」是目录名的前缀，实际目录还会追加 `_sd{SEED}`，例如
`SEED=0` 时 `ab_loss_l1` 对应 `runs/ablations/ab_loss_l1_sd0/`。
所有脚本都只覆盖列出的参数，其余全部继承 `_common.sh` 里的基线。

### `_common.sh`

公共文件，不单独运行。它负责：

- 检查 torch 是否可用（`DRY_RUN=1` 时跳过）；
- 定义基线参数（ResNet50、upproj、RGBD、500 点、归一化、no-Lighting、MSE、
  几何增广 + ColorJitter 0.4、translate 0、depth noise 0、uniform）；
- 提供 `run_experiment <run_name> [覆盖参数...]`：拼 `_sd{SEED}`、检查已有目录、
  执行训练、把终端输出 tee 到 `$OUT_DIR/logs/`。

### 00_baseline

| 脚本 | run 名 | 覆盖参数 | 作用 |
|---|---|---|---|
| `baseline.sh` | `ab_base` | 无 | 课程 baseline：upproj + 归一化 + no-Lighting + MSE，lr=0.01 |
| `baseline_lr02.sh` | `ab_base_lr02` | `--lr 0.02` | baseline 结构 + lr=0.02，用于区分结构和学习率收益 |

### 01_loss

基线损失是 MSE；每个脚本只替换 `--criterion`。

| 脚本 | run 名 | 覆盖参数 | 作用 |
|---|---|---|---|
| `l1.sh` | `ab_loss_l1` | `--criterion l1` | 对比 L1 与 MSE 的稳健性 |
| `berhu.sh` | `ab_loss_berhu` | `--criterion berhu` | Reverse Huber，抗离群值 |
| `gradient.sh` | `ab_loss_gradient` | `--criterion gradient` | 只用梯度幅值匹配（不是辅助正则） |
| `normal.sh` | `ab_loss_normal` | `--criterion normal` | 只用表面法向余弦相似度 |
| `log.sh` | `ab_loss_log` | `--criterion log` | 对数深度误差；已修复负预测梯度死区 |
| `scale_inv.sh` | `ab_loss_scale_inv` | `--criterion scale_inv` | 尺度不变损失；同样有 hinge 修复项 |

### 02_augmentation

基线增广 = 几何增广开 + ColorJitter 0.4；translate、Lighting、深度噪声都关。
每个脚本只改一个维度。

| 脚本 | run 名 | 覆盖参数 | 作用 |
|---|---|---|---|
| `no_geometry.sh` | `ab_aug_no_geometry` | `--no-geometric-aug` | 关闭缩放/旋转/翻转，保留颜色抖动 |
| `no_color.sh` | `ab_aug_no_color` | `--color-jitter 0` | 关闭颜色抖动，保留几何增广 |
| `none.sh` | `ab_aug_none` | `--no-geometric-aug --color-jitter 0` | 关闭全部训练增广 |
| `translate20.sh` | `ab_aug_translate20` | `--translate-px 20` | 在基线之上加入 ±20 像素随机平移 |
| `lighting.sh` | `ab_aug_lighting` | `--lighting-std 0.1` | 在基线之上加入 AlexNet PCA 光照 |
| `depth_noise.sh` | `ab_aug_depth_noise` | `--depth-noise-std 0.05` | 给稀疏深度点加高斯噪声 |
| `sparsifier_dynamic.sh` | `ab_aug_spars_dynamic` | `--sparsifier dynamic_uniform` | 每张图随机 100–1000 个点 |
| `sparsifier_grid.sh` | `ab_aug_spars_grid` | `--sparsifier grid` | 每 10 像素取一个点；忽略 `num_samples`，有效点约 500 但随图变化 |
| `no_normalize.sh` | `ab_aug_no_norm` | `--no-rgb-normalize` | 预处理消融：关闭 ImageNet 归一化 |

### 03_upsampling

基线解码器是 `upproj`。

| 脚本 | run 名 | 覆盖参数 | 作用 |
|---|---|---|---|
| `deconv2.sh` | `ab_up_deconv2` | `--decoder deconv2` | 转置卷积 k=2 |
| `deconv3.sh` | `ab_up_deconv3` | `--decoder deconv3` | 转置卷积 k=3（PyTorch baseline） |
| `upconv.sh` | `ab_up_upconv` | `--decoder upconv` | Unpool + 5×5 卷积 |
| `learned.sh` | `ab_up_learned` | `--learned-upsample` | upproj + 两层可学习输出头（最后仍 bilinear） |

### 04_invalid_points

基线是 `zero`（无效深度保持 0）。

| 脚本 | run 名 | 覆盖参数 | 作用 |
|---|---|---|---|
| `sentinel.sh` | `ab_inv_sentinel` | `--invalid-mode sentinel --invalid-value -1.0` | 无效位置填负值标记 |
| `mask.sh` | `ab_inv_mask` | `--invalid-mode mask` | 追加 0/1 有效掩码通道（4→5 通道） |
| `sparse.sh` | `ab_inv_sparse` | `--invalid-mode sparse` | 掩码卷积前端 + 传播掩码（4→5 通道） |

### 05_network

基线结构不加任何改进；前三个脚本直接从头训练，后两个从基线 checkpoint 初始化。

| 脚本 | run 名 | 覆盖参数 | 作用 |
|---|---|---|---|
| `multiscale.sh` | `ab_struct_ms` | `--multiscale aspp` | 瓶颈后接多尺度上下文 |
| `unet_skips.sh` | `ab_struct_skip` | `--unet-skips` | 解码器融合 layer3/layer2/layer1/stem |
| `multiscale_unet_skips.sh` | `ab_struct_ms_skip` | `--multiscale aspp --unet-skips` | 两者组合 |
| `refiner.sh` | `ab_struct_refiner` | `--refiner cspn-lite --init-checkpoint ab_base_sd{SEED}/best.pth.tar --refiner-only-epochs 3 --epochs 8 --refiner-lr 0.001 --joint-lr 0.0001` | 3 轮冻结主网络 + 5 轮联合微调 |
| `continued_control.sh` | `ab_struct_cont` | `--init-checkpoint ab_base_sd{SEED}/best.pth.tar --epochs 5 --joint-lr 0.0001` | 同一初始化、不用精炼头，多训 5 轮的对照 |

### 06_sampling

按 Lua/论文原版协议复现 20 / 50 / 200 个稀疏点的三组实验。

| 脚本 | run 名 | 点数 |
|---|---|---|
| `paper20.sh` | `ab_paper_lua20` | 20 |
| `paper50.sh` | `ab_paper_lua50` | 50 |
| `paper200.sh` | `ab_paper_lua200` | 200 |

三组共同的 Lua 对齐参数：

```text
--sparsifier lua_probabilistic    # Bernoulli p = m/(H*W)，实际有效点约 0.7m
--batch-size 16 --epochs 20
--lr 0.01 --lr-step 5 --lr-gamma 0.2 --weight-decay 0.0001
--nesterov                        # Lua 用 Nesterov SGD
--lighting-std 0.1                # Lua 用 AlexNet PCA Lighting
--geo-resize-height 240           # Lua 训练缩放 240*s
--geo-rotate-deg 2.5              # Lua 有效旋转约 ±2.5°
--resize-interpolation bicubic    # RGB 用 Lua 的 bicubic
                                  # 深度保持 nearest，避免 ringing 出虚假深度
```

原版没有梯度裁剪；这三个脚本默认继承 `_common.sh` 的 `CLIP_GRAD_NORM=1.0`，
避免早期发散。要严格复现原版（不裁剪）：

```bash
CLIP_GRAD_NORM=0 SEED=0 bash scripts/ablation/06_sampling/paper200.sh
```

基线仍然是严格 500 点（`ab_base`），不受影响。

注意 `lua_probabilistic` 的 `p = N/(H*W)`，和 `probabilistic` 的
`p = N/n_valid` 不同：同样写 200，Lua 实际只选中约 140 个有效点。
若想改成严格 20/50/200 点，把 `--sparsifier lua_probabilistic` 换成 `uniform`。

### 07_final：最终组合矩阵

用 2×2×2 全因子补齐三个因素：

- **A**：关闭几何增广和 ColorJitter（`--no-geometric-aug --color-jitter 0`）
- **B**：无效点用 `--invalid-mode sparse`
- **C**：开启 `--unet-skips`

| cell | 增强 | 无效点 | skips | run | 状态 |
|---|---|---|---|---|---|
| baseline | baseline aug | zero | off | `ab_base_sd0` | 已有 |
| A | none | zero | off | `ab_aug_none_sd0` | 已有 |
| B | baseline aug | sparse | off | `ab_inv_sparse_sd0` | 已有 |
| C | baseline aug | zero | on | `ab_struct_skip_sd0` | 已有 |
| A+B | none | sparse | off | `ab_final_none_sparse` | `A_B_none_sparse.sh` |
| A+C | none | zero | on | `ab_final_none_skip` | `A_C_none_skip.sh` |
| B+C | baseline aug | sparse | on | `ab_final_aug_sparse_skip` | `B_C_aug_sparse_skip.sh` |
| A+B+C | none | sparse | on | `ab_final_none_sparse_skip` | `A_B_C_none_sparse_skip.sh` |
| A+B+C+multiscale | none | sparse | on | `ab_final_none_msskip_sparse` | `A_B_C_ms_none_sparse_skip.sh` |

运行缺失的 4 个 cell：

```bash
SEED=0 bash scripts/ablation/07_final/A_B_none_sparse.sh
SEED=0 bash scripts/ablation/07_final/A_C_none_skip.sh
SEED=0 bash scripts/ablation/07_final/B_C_aug_sparse_skip.sh
SEED=0 bash scripts/ablation/07_final/A_B_C_none_sparse_skip.sh

# 可选：A+B+C 的 sentinel 变体（不在 2×2×2 矩阵内）
SEED=0 bash scripts/ablation/07_final/A_B_C_none_sentinel_skip.sh
```

注意：

- 已有的 4 个 cell 来自不同 commit，严格矩阵最好也在同一版本下重跑；
- `multiscale` 不放进这个 2×2×2；它单独和与 skips 组合都没有明显收益，
  最多在 A+B+C 上额外加 `--multiscale aspp` 做一次验证；
- sentinel 变体是额外对照：`ab_final_none_sentinel_skip`，配置为
  A + sentinel + C；先跑 sparse 版，再决定是否跑它。

### 07_final/sensitivity：最终方案的超参数敏感性

不参与主矩阵，只围绕 A+B+C 最终方案做单因素扫描。默认 **seed 1**，
可用 `SEED=0/2` 覆盖。

| 脚本 | run 名 | 扫描 |
|---|---|---|
| `sensitivity/lr005.sh` | `ab_sens_lr005` | `--lr 0.005` |
| `sensitivity/lr02.sh` | `ab_sens_lr02` | `--lr 0.02` |
| `sensitivity/batch16.sh` | `ab_sens_batch16` | `--batch-size 16` |
| `sensitivity/epochs20.sh` | `ab_sens_epochs20` | `--epochs 20` |

当前最终值是 `lr=0.01 / batch=8 / epochs=15`，因此这四个脚本分别只改一个维度，
其余全部继承 A+B+C：

```text
none + sparse + skips + 500 点 + MSE + clip 1.0
```

运行：

```bash
bash scripts/ablation/07_final/sensitivity/lr005.sh
bash scripts/ablation/07_final/sensitivity/lr02.sh
bash scripts/ablation/07_final/sensitivity/batch16.sh
bash scripts/ablation/07_final/sensitivity/epochs20.sh
```

`summarize_runs.py` 会把这些 run 归到“参数敏感性”组。

### parity（不参与主消融矩阵）

`parity/pytorch200.sh` 用于和 PyTorch 原版仓库做“实现正确性”对照，
配置等价于原版命令：

```text
resnet50 + upproj + rgbd + 200 点 Bernoulli（p=N/n_valid）
+ 仅 /255、no-Lighting + MSE
+ 20 epoch / batch 16 / lr 0.01 ×0.1 / wd 1e-4
+ 250·s、±5°、nearest + 无梯度裁剪
```

运行：

```bash
SEED=0 bash scripts/ablation/parity/pytorch200.sh
```

它不在 `0*/*.sh` 的完整消融循环里，避免污染主实验矩阵。

## 课程作业建议：不用全跑

完整矩阵是 36 个配置 × N 个 seed（3 seed 共 108 个 run），课程大作业一般不需要。
**评分看的是每个结论是否有对照，而不是开关数量**；没有对应结论的配置就不用跑。

### 判断标准

每写一个结论，至少需要：同 seed 的基线、只改一个维度的处理组，以及能解释差异的对照
（精炼头还要加「多训 5 轮」的对照）。

### 最小集合（约 12 个 run）

如果报告主线是 **TASK2（上采样 + 无效点）+ 网络结构**：

| 组 | 跑哪些脚本 | 数量 |
|---|---|---|
| 基线 | `00_baseline/baseline.sh` | 1 |
| 上采样 | `03_upsampling/deconv3.sh`、`upconv.sh`、`learned.sh`（`deconv2` 可省） | 3 |
| 无效点 | `04_invalid_points/sentinel.sh`、`mask.sh`、`sparse.sh` | 3 |
| 网络结构 | `05_network/multiscale.sh`、`unet_skips.sh`、`multiscale_unet_skips.sh`、`refiner.sh` + `continued_control.sh` | 5 |

这 12 个可以支撑「四种上采样」「四种无效点处理」「结构和精炼是否有效」三张表。

### 加上损失和数据增强（约 17 个 run）

| 组 | 跑哪些脚本 | 数量 |
|---|---|---|
| 损失 | `01_loss/l1.sh`、`berhu.sh`（想更完整再加 `log.sh`） | 2–3 |
| 数据增强 | `02_augmentation/none.sh`、`no_geometry.sh`、`no_color.sh`（想写「加增强」再加 `lighting.sh` 或 `translate20.sh`） | 3–5 |

这样约 17–20 个 run，覆盖四路融合工作的主要结论。

### 如果要对齐论文设置（+3 个 run）

主实验仍然用严格 500 点；单独跑论文协议的 20 / 50 / 200 三组：

```bash
SEED=0 bash scripts/ablation/06_sampling/paper20.sh
SEED=0 bash scripts/ablation/06_sampling/paper50.sh
SEED=0 bash scripts/ablation/06_sampling/paper200.sh
```

这三组已经覆盖 batch 16、20 epoch、lr 每 5 轮 ×0.2、weight decay 1e-4，
和主消融的训练设置不同，报告里单独列一节说明即可。

### 建议不跑的脚本

| 脚本 | 原因 |
|---|---|
| `03_upsampling/deconv2.sh` | 不在 TASK2 的 24 组矩阵里，和 deconv3 差异通常不大 |
| `02_augmentation/sparsifier_dynamic.sh` / `sparsifier_grid.sh` | 属于输入模拟，不是课程报告的核心增强维度 |
| `02_augmentation/no_normalize.sh` | 预处理消融，和「数据增强」主线关系弱 |
| `01_loss/gradient.sh` / `normal.sh` | 独立几何损失，通常不是报告主线；时间紧可以只保留 `l1` / `berhu` |
| `01_loss/log.sh` / `scale_inv.sh` | 数值更敏感、训练可能不稳，作为附加实验即可 |
| `02_augmentation/translate20.sh` / `lighting.sh` / `depth_noise.sh` | 只有在报告里专门讨论 dev3 的增强时才需要 |

### 多 seed 怎么做

课程作业通常 **1 个 seed 就能交**。更稳妥的做法：

1. 先用 seed 0 跑完推荐集合（约 17 个 run）；
2. 挑出**基线、最好的上采样、最好的损失、结构最佳配置**，补 seed 1/2；
3. 报告里对这几个关键结论给 mean ± std，其余单 seed 并注明「单次运行」。

不建议一上来 84 个全跑——时间和显存都会浪费在结论不重要的配置上。

### 运行优先级（P0–P5）

| 优先级 | 内容 | 说明 |
|---|---|---|
| P0 | `DRY_RUN=1` + `SMOKE=1` 跑基线、refiner | 先确认数据、显存、checkpoint 和分阶段训练都正常 |
| P1 | 基线 + 上采样（deconv3/upconv/learned）+ 无效点（sentinel/mask/sparse） | TASK2 主线，改动小、风险低，最先出结果 |
| P2 | 网络结构（multiscale / unet_skips / 组合 / refiner + continued_control） | 结构改进；refiner 和对照必须成对跑 |
| P3 | 损失函数（先 `l1` / `berhu`，再考虑 `log` / `scale_inv`） | 常规替代先跑，数值敏感的后跑 |
| P4 | 数据增强（先关增广三件套，再加 lighting/translate/depth noise） | run 数最多、单项影响通常最小 |
| P5 | 关键配置补 seed 1/2 | 不要一开始就跑完整 3 seed 矩阵 |

如果报告主线是网络结构，可以把 P2 提到 P1 之前；如果主线是 TASK2，保持上表顺序。

### 建议执行顺序

1. `SMOKE=1` 跑基线 + refiner，确认流程；
2. seed 0 跑完 12 个核心 run；
3. 再加损失/增强的 5–8 个；
4. 最后补关键配置的 seed 1/2。

如果课程有明确的「每组至少 N 个实验」要求，以课程要求为准。

## 用法

先激活环境：

```bash
conda activate s2d
cd <repo>
```

### 单个实验

```bash
# 先跑基线，后面 refiner 依赖它的 checkpoint
SEED=0 bash scripts/ablation/00_baseline/baseline.sh

# 任意一个消融
SEED=0 bash scripts/ablation/01_loss/berhu.sh
SEED=0 bash scripts/ablation/02_augmentation/no_color.sh
SEED=0 bash scripts/ablation/03_upsampling/deconv3.sh
SEED=0 bash scripts/ablation/04_invalid_points/mask.sh
SEED=0 bash scripts/ablation/05_network/multiscale.sh
```

### 只打印命令 / 小样本试跑

```bash
DRY_RUN=1 SEED=0 bash scripts/ablation/01_loss/berhu.sh
SMOKE=1   SEED=0 bash scripts/ablation/00_baseline/baseline.sh
```

`DRY_RUN=1` 不需要 torch；`SMOKE=1` 会使用 `--limit-train 64 --limit-val 64 --epochs 2 --workers 0`。

### 跑某个部分的全部实验

```bash
for f in scripts/ablation/01_loss/*.sh; do
    SEED=0 bash "$f"
done
```

### 全部实验 + 多个 seed

脚本按目录排序执行，`00_baseline` 在最前，`05_network/refiner.sh` 在最后，
因此 baseline 会先于 refiner 完成：

```bash
for s in 0 1 2; do
    for f in scripts/ablation/0*/*.sh; do
        SEED=$s bash "$f"
    done
done
```

只想跑部分组时，直接把循环里的 `0*` 换成对应目录，例如
`scripts/ablation/01_loss/*.sh`。

## 08_boundary：E2 边界损失微调

E2 不是从头训练，而是从最终方案 checkpoint 低 lr 微调：

```bash
SEED=0 bash scripts/ablation/08_boundary/control.sh
SEED=0 bash scripts/ablation/08_boundary/edge.sh
SEED=0 bash scripts/ablation/08_boundary/gradient.sh
SEED=0 bash scripts/ablation/08_boundary/edge_gradient.sh
```

默认 `EPOCHS=3`、`LR=1e-4`；可用环境变量覆盖：

```bash
SEED=0 EPOCHS=3 LR=1e-4 EDGE_WEIGHT=2.0 GRAD_WEIGHT=0.1 \
  bash scripts/ablation/08_boundary/edge_gradient.sh
```

输出目录：

```text
runs/ablations/ab_edge_ft_*/
```

每个 epoch 同时记录 image / boundary / flat 指标；`best.pth.tar` 按 image RMSE，
`best_boundary.pth.tar` 按 boundary RMSE。E2 的验收要和控制组
`ab_edge_ft_control_sd0` 比，而不是和原始最终方案比。

## 09_edge：E3 边缘结构

### E3a：全分辨率残差头

```bash
SEED=0 bash scripts/ablation/09_edge/e3a.sh
```

默认从 `ab_sens_lr02_sd1` 出发，3 epoch，head-only 1 epoch，lr=1e-4。
控制组沿用 `ab_edge_ft_control_sd0`（同样的 3 epoch / lr=1e-4 / plain MSE）。

### E3b：高分辨率 decoder

```bash
SEED=0 bash scripts/ablation/09_edge/e3b.sh
```

在 decoder 后加一级 UpProj，输出 256×320，再 resize 到 228×304；
3 epoch 全模型低 lr 微调，控制组同样是 `ab_edge_ft_control_sd0`。

## 10_robust：边界尾部 robust loss

```bash
SEED=0 bash scripts/ablation/10_robust/berhu.sh
SEED=0 bash scripts/ablation/10_robust/topk.sh
```

- BerHu：`WEIGHT=0.05`、`C=0.5`；
- top-k：`WEIGHT=0.01`、`TOPK=0.05`；
- 控制组用 `ab_edge_ft_control_sd0`。

## 11_refiner：E5a CSPN-lite

```bash
SEED=0 bash scripts/ablation/11_refiner/e5_refiner.sh
SEED=0 bash scripts/ablation/11_refiner/e5_control.sh
```

从最终 `ab_sens_lr02_sd1` 出发；refiner 组 3 epoch refiner-only + 5 epoch joint，
control 组多训 5 epoch。两组都写到大盘 `$S2D_RUNS/ablations`。

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `PYTHON` | `python` | Python 解释器 |
| `GPU` | `0` | 设置 `CUDA_VISIBLE_DEVICES` |
| `ARCH` | `resnet50` | 主干 |
| `DATA_ROOT` | `$S2D_DATA_ROOT` | 为空时使用 `Config` 默认值 |
| `OUT_DIR` | `${S2D_RUNS:-runs}/ablations` | 所有实验的输出根目录 |
| `EPOCHS` | `15` | 每个实验的 epoch 数 |
| `BATCH_SIZE` | `8` | 训练 batch |
| `WORKERS` | `10` | DataLoader worker 数 |
| `SEED` | `0` | 随机种子；写进目录名 `_sd{SEED}` |
| `VAL_SAMPLING_SEED` | `0` | 验证集稀疏采样种子；固定以便跨 seed 比较 |
| `CLIP_GRAD_NORM` | `1.0` | 梯度全局范数裁剪；`0` = 关闭。sparse 前端不开会发散 |
| `SKIP_EXISTING` | `1` | 目录已存在时跳过 |
| `DRY_RUN` | `0` | 只打印命令 |
| `SMOKE` | `0` | 小样本 2 epoch 试跑 |
| `PRETRAIN` | `1` | `0` 等价 `--no-pretrain` |
| `EXTRA_ARGS` | 空 | 追加到训练命令末尾（空格分隔） |

## 输出

每个 run 写到 `<OUT_DIR>/<run_name>_sd<SEED>/`，包含：

- `config.json`、`run_info.json`、`summary.json`、`metrics.csv`；
- `best.pth.tar`、`last.pth.tar`、各阶段 `<stage>_best.pth.tar`；
- 训练终端输出同时 tee 到 `<OUT_DIR>/logs/<run_name>_sd<SEED>.log`。

## 注意事项

1. **先跑基线**：`05_network/refiner.sh` 和 `continued_control.sh` 会自动查找
   同 SEED 最新的 completed 基线（包括 `ab_base_sd0_1` 这类编号目录），
   用它的 `best.pth.tar` 初始化；没有基线时会直接报错退出。
2. **验证集固定采样**：`VAL_SAMPLING_SEED` 默认固定 0，不同训练 seed 的模型
   在同一批验证观测点上比较。
3. **精炼对照**：`continued_control.sh` 用相同初始化多训 5 轮、不用精炼头，
   用于区分精炼头收益和额外训练收益。
4. 所有实验都显式传 `--run-name`，目录名带 `_sd{SEED}`；不会触发时间戳后缀。
5. **目录已存在时自动编号，不需要手动删除**：
   - 已有 completed 结果且 `SKIP_EXISTING=1` → 直接跳过；
   - 目录被占用（上次失败/中断，或 `SKIP_EXISTING=0` 强制重跑）→ 自动改用
     `<run_name>_1`、`<run_name>_2`……第一个空闲的名字；
   - 失败的目录会原样保留，方便事后检查日志和半成品 checkpoint。想强制重跑时
     设置 `SKIP_EXISTING=0` 即可，不需要 `rm -rf`。
6. **梯度裁剪默认开启（`CLIP_GRAD_NORM=1.0`）**：`--invalid-mode sparse` 的
   掩码卷积前端在 lr=0.01 下不加裁剪会很快发散成 NaN。所有消融组应使用同一个
   `CLIP_GRAD_NORM`；如果改了它，需要把对应组全部重跑。训练中一旦 loss 非有限，
   会立即抛错停止，而不是继续刷日志。
