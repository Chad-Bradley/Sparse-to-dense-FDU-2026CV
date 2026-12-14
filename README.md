# s2d_baseline

Sparse-to-Dense（NYU Depth V2）复现与实验代码。本仓库在基线上完成了以下工作：

- **基线**：ResNet + 反卷积/UpProj 解码器，严格 N 点稀疏采样，image / pixel 两套指标口径；
- **dev2（TASK2）**：上采样方式消融（`--learned-upsample`）与无效深度处理消融（`--invalid-mode`）；
- **dev3**：多种损失函数（BerHu / Gradient / Normal / Log / Scale-Invariant）与数据增强（多采样器、深度噪声、随机平移）；
- **network-ablation**：多尺度上下文、U-Net 跳连、CSPN-lite 精炼与分阶段训练；
- **最终方案 MaskSkip-S2D**：关闭全部训练增广（None）+ sparse 无效点前端 + 4 级 U-Net skips + lr=0.02；
- **边界分析与可视化**：边界/平坦误差分桶、误差尾部、guided filter / 损失 / 结构模块尝试，以及定性对比。

默认关闭所有结构改进，行为与原始 baseline 一致，旧 checkpoint 可以严格加载。
全部实验选项（基线、损失、增强、上采样、无效点、结构改进）的汇总见
[EXPERIMENT_OPTIONS.md](EXPERIMENT_OPTIONS.md)；
结构改进的详细说明见 [NETWORK_ABLATIONS.md](NETWORK_ABLATIONS.md)，
TASK2 的说明见 [TASK2.md](TASK2.md)；
实验报告的结构、表格模板和协议对比建议见 [REPORT_GUIDE.md](REPORT_GUIDE.md)；
按当前结果整理的完整报告大纲见 [EXPERIMENT_REPORT_OUTLINE.md](EXPERIMENT_REPORT_OUTLINE.md)；
边界模糊问题的现象、指标和实验计划见 [BOUNDARY_BLUR_NOTES.md](BOUNDARY_BLUR_NOTES.md)；
全量实验数据与 3-seed 汇总见 [ALL_EXPERIMENT_RESULTS_2026-12-01.md](ALL_EXPERIMENT_RESULTS_2026-12-01.md)；
2026-12-07 去重后的主表见 [MASTER_RESULTS_2026-12-07.md](MASTER_RESULTS_2026-12-07.md)；
边界实验汇总见 [BOUNDARY_EXPERIMENTS_SUMMARY_2026-12-07.md](BOUNDARY_EXPERIMENTS_SUMMARY_2026-12-07.md)；
具体方案说明见 [METHODS_AND_SCHEMES_2026-12-08.md](METHODS_AND_SCHEMES_2026-12-08.md)。

> 说明：旧文档中引用的 `DESIGN.md`、`FORMULAS.md` 不包含在本仓库里；
> 指标口径见下文与 `s2d/metrics.py` 的 docstring。

## 最终方案：MaskSkip-S2D

MaskSkip-S2D 是以下四项的组合（训练协议：SGD momentum 0.9、weight decay 1e-4、
batch 8、15 epoch、lr step 5 / gamma 0.1、grad clip 1.0、500 uniform points、masked MSE）：

- **None（关闭全部训练增广）**：
  `--no-geometric-aug --color-jitter 0 --translate-px 0 --lighting-std 0`；
- **sparse 无效点前端**：
  `--invalid-mode sparse`，mask-aware SparseConv（1→16→1）+ mask 传播，
  输出 `[RGB, sparse feature, mask]` 5 通道；
- **U-Net skips**：
  `--unet-skips`，encoder 到 decoder 的 4 级跳连
  （1×1 Conv + bilinear resize → concat → 3×3 Conv + BN + ReLU）；
- **lr = 0.02**。

服务器上对应的 run 目录为 `runs/results/ab_sens_lr02_sd{0,1,2}`。
等价的直接训练命令（按需加 `--data-root` / `--out-dir`）：

```bash
python -m scripts.train \
  --arch resnet50 --decoder upproj --modality rgbd \
  --num-samples 500 --criterion mse --epochs 15 --batch-size 8 --lr 0.02 \
  --invalid-mode sparse --unet-skips \
  --no-geometric-aug --color-jitter 0 --translate-px 0 --lighting-std 0 \
  --clip-grad-norm 1.0 --seed 0 --val-sampling-seed 0
```

## 边界分析与可视化

- 边界/纹理分桶、误差尾部、逐图失败分布：
  `scripts/analyze.py`、`scripts/plot_analysis.py`；
- 边界方法对比（guided filter、损失重加权、鲁棒损失、结构模块）：
  `scripts/eval_guided_filter.py`、`scripts/finetune_boundary.py`、
  `scripts/finetune_edge.py`、`scripts/plot_boundary_abs.py`、
  `scripts/plot_boundary_methods.py`；
- 多模型定性对比（5×9 总览、signed error、residual、edge distance、boundary overlay）：
  `scripts/compare_models.py`、`scripts/run_compare_models.sh`。

## 目录结构

```
s2d_baseline/
├── README.md                 本文件
├── EXPERIMENT_OPTIONS.md     基线、损失、增强、上采样与结构选项汇总
├── NETWORK_ABLATIONS.md      网络结构改进、分阶段训练、八组消融
├── TASK2.md                  TASK2 上采样 / 无效点消融说明
├── REPORT_GUIDE.md           实验报告结构、表格模板与协议对比建议
├── EXPERIMENT_REPORT_OUTLINE.md  按当前结果整理的实验报告大纲
├── BOUNDARY_BLUR_NOTES.md    边界模糊现象、指标与实验计划
├── ALL_EXPERIMENT_RESULTS_2026-12-01.md  全量实验数据与 3-seed 汇总
├── MASTER_RESULTS_2026-12-07.md  去重后的实验主表
├── BOUNDARY_EXPERIMENTS_SUMMARY_2026-12-07.md  边界实验汇总
├── METHODS_AND_SCHEMES_2026-12-08.md  具体方案说明
├── requirements.txt          Python 依赖（torch 需按平台单独安装）
├── train.sh                  训练启动脚本（conda + GPU + 日志）
├── figures/                  图表与数据表
│   ├── ablation/             单因子消融、seed spread、all-ablations、敏感性
│   ├── analysis/             边界/纹理分桶、阈值扫描、误差尾部、失败分布
│   ├── boundary/             边界方法对比与 dumbbell 图
│   ├── curves/               验证曲线
│   ├── final_combo/          2×2×2 交互图
│   ├── per_image/            逐图失败分布
│   ├── ppt/                  PPT 用图与预览
│   ├── qualitative/          多模型定性对比、signed/residual/edge distance
│   └── tables/               绘图用 CSV 数据表
├── s2d/
│   ├── config.py             配置 dataclass（含 model_kwargs 统一映射）
│   ├── utils.py              种子 / JSON / 运行环境快照
│   ├── reporting.py          读取已完成 run（汇总/曲线共用）
│   ├── viz.py                四联图与误差图
│   ├── analysis.py           边界 / 无纹理分桶
│   ├── losses.py             7 种带掩码损失
│   ├── metrics.py            image / pixel 两种口径
│   ├── engine.py             train / evaluate 循环
│   ├── training.py           分阶段训练、冻结、初始化、RNG 快照
│   ├── data/
│   │   ├── dataset.py        NYU h5 Dataset（增广 + 验证集固定采样）
│   │   ├── transforms.py     几何增广 / 颜色抖动 / 随机平移
│   │   └── sparse.py         uniform / probabilistic / dynamic_uniform / grid 采样
│   └── models/
│       ├── encoder.py        ResNet18/50（4 通道 conv1、skip 特征）
│       ├── decoder.py        deconv2 / deconv3 / upconv / upproj
│       ├── enhancements.py   多尺度上下文 / SkipFusion / CSPNLite
│       ├── invalid_points.py 无效深度适配器（zero/sentinel/mask/sparse）
│       ├── factory.py        Config → 模型（训练/评估/分析共用）
│       └── sparse2dense.py   完整网络
├── scripts/
│   ├── train.py              训练入口
│   ├── evaluate.py           指标 + 四联图 + 误差图
│   ├── analyze.py            边界 / 纹理分桶与误差尾部统计
│   ├── ablate.py             network-ablation 实验矩阵
│   ├── task2.py              TASK2 实验矩阵（24 组）
│   ├── ablation/             消融脚本（每部分一个子目录，每个实验一个 bash）
│   ├── summarize_runs.py     汇总已完成 run（CSV / Markdown）
│   ├── plot_curves.py        训练/验证曲线
│   ├── plot_ablation_summary.py  单因子消融、seed spread、all-ablations、敏感性图
│   ├── plot_analysis.py      边界分桶、阈值扫描、误差尾部、逐图失败图
│   ├── plot_boundary_abs.py  边界/平坦绝对 RMSE 分法对比图
│   ├── plot_boundary_methods.py  边界方法 dumbbell 图
│   ├── compare_models.py     多模型定性对比与 per-image 指标
│   ├── run_compare_models.sh 服务器端 6 模型定性对比包装脚本
│   ├── finetune_boundary.py  边界微调实验（E2/R1/R2/E3a/E3b）
│   ├── finetune_edge.py      边缘残差头微调
│   ├── eval_guided_filter.py guided filter 后处理实验
│   ├── make_ppt_figures.py   PPT 主结果/架构图
│   ├── make_simple_architecture.py  论文原图上的修改标注
│   ├── make_ppt.py           早期 16:9 PPT 生成（旧 11 页布局）
│   ├── update_ppt_formulas.py    在 PPTX 上补公式卡/页码/总结页
│   ├── _plot_style.py        统一色板与保存函数
│   ├── _compare_plot.py      定性对比图渲染函数
│   └── debug_sample.py       单样本数据自检
└── tests/                    单元测试
```

## 安装与数据

```bash
# torch 按服务器 CUDA 版本单独安装，例如：
#   python -m pip install torch==2.1.0 torchvision==0.16.0 \
#       --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

数据目录结构为 `<data-root>/{train,val}/<scene>/*.h5`，每个文件包含
`rgb`（3×480×640 uint8）与 `depth`（480×640 float，单位米，0 表示无效）。
数据根目录优先级：`--data-root` / `DATA_ROOT` > `S2D_DATA_ROOT` > `<repo>/data/nyudepthv2`。
本仓库不包含 NYU h5 数据，可以用软链接或环境变量指过去：

```bash
ln -s /root/Test/data data
# 或
export S2D_DATA_ROOT=/root/DZQ/CV/sparse-to-dense.pytorch-master/data/nyudepthv2
```

## 快速开始

```bash
cd s2d_baseline
bash train.sh
```

`train.sh` 会自动完成：

1. 定位并激活 conda（默认 `CONDA_ENV=s2d`）；
2. 设置 `CUDA_VISIBLE_DEVICES` 与 `TORCH_HOME`；
3. 设置输出根目录 `S2D_RUNS`（默认 `/root/Test/s2d_baseline_runs`）；
4. 检查数据目录和 CUDA；
5. 把日志 tee 到 `$S2D_RUNS/logs/`。

直接 `python -m scripts.train` 时输出默认在 `s2d_baseline/runs/`（已被 `.gitignore` 忽略）。

## `train.sh` 环境变量

| 变量 | 默认值 | 可选值 / 说明 |
|---|---|---|
| `GPU` | `0` | 物理卡号；未设置时沿用已有的 `CUDA_VISIBLE_DEVICES` |
| `CONDA_ENV` | `s2d` | conda 环境名 |
| `ARCH` | `resnet50` | `resnet18` / `resnet50` |
| `DECODER` | `upproj` | `deconv2` / `deconv3` / `upconv` / `upproj` |
| `MODALITY` | `rgbd` | `rgb` / `d` / `rgbd` |
| `SAMPLES` | `500` | 稀疏点数；`rgb` 模态下无效 |
| `EPOCHS` | `15` | 总 epoch 数 |
| `BATCH_SIZE` | `8` | 训练 batch |
| `LR` | `0.01` | 初始学习率（每 5 epoch ×0.1） |
| `WORKERS` | `10` | DataLoader worker 数 |
| `CRITERION` | `l1` | `l1` / `mse` / `berhu` / `gradient` / `normal` / `log` / `scale_inv` |
| `TRANSLATE_PX` | `20` | 训练时随机平移的最大像素数（`tx, ty ~ U[-N, N]`）；`0` = 关闭 |
| `LIGHTING_STD` | `0.1` | AlexNet PCA 光照噪声强度；`0` = 关闭 |
| `COLOR_JITTER` | `0.4` | 颜色抖动强度（亮度/对比度/饱和度共用）；`0` = 关闭 |
| `GEOMETRIC_AUG` | `1` | `1` 开启缩放/旋转/翻转/平移；`0` 等价 `--no-geometric-aug` |
| `RGB_NORMALIZE` | `1` | `1` 做 ImageNet 归一化；`0` 等价 `--no-rgb-normalize` |
| `SEED` | `0` | 随机种子 |
| `PRETRAIN` | `1` | `1` 加载 ImageNet 权重；`0` 等价 `--no-pretrain` |
| `METRIC` | `image` | `image`（原版口径）/ `pixel`（按像素累计） |
| `DATA` | `nyudepthv2` | 数据集名，对应 `<repo>/data/<DATA>` |
| `DATA_ROOT` | `${S2D_DATA_ROOT}` 或 `<repo>/data/<DATA>` | 优先级最高，可直接指定绝对路径 |
| `S2D_DATA_ROOT` | 空 | 数据根目录的环境变量写法；`Config` 也会读取它 |
| `TORCH_HOME` | `/root/Test/hf_cache` | 预训练权重缓存 |
| `S2D_RUNS` | `/root/Test/s2d_baseline_runs` | 训练输出根目录 |
| `RUN_NAME` | 空 | 空 = 自动拼名；非空时作为输出子目录 |
| `RESUME` | 空 | checkpoint 路径；续训时用 |
| `INIT_CHECKPOINT` | 空 | 主网络权重；用于精炼实验或继续训练对照 |
| `MULTISCALE` | `none` | `none` / `aspp` |
| `UNET_SKIPS` | `0` | `1` 开启 U-Net 跳连（要求 `DECODER=upproj`） |
| `REFINER` | `none` | `none` / `cspn-lite` |
| `PROP_KERNEL` | `3` | CSPN-lite 传播核（奇数，≥3） |
| `PROP_STEPS` | `3` | CSPN-lite 传播轮数 |
| `PRESERVE_SPARSE` | `1` | `0` 等价 `--no-preserve-sparse` |
| `REFINER_ONLY_EPOCHS` | `3` | 只训精炼头的轮数（需 `INIT_CHECKPOINT`） |
| `REFINER_LR` | `0.001` | 冻结阶段学习率 |
| `JOINT_LR` | `0.0001` | 联合微调 / 继续训练学习率 |
| `VAL_SAMPLING_SEED` | `0` | 验证集稀疏采样种子（固定观测点） |
| `LIMIT_TRAIN` | `0` | 只用前 N 张训练图（0 = 全量，试跑用） |
| `LIMIT_VAL` | `0` | 只用前 N 张验证图（0 = 全量，试跑用） |
| `PRINT_FREQ` | `50` | 每多少个 iter 打印一次 |
| `LOG_DIR` | `$S2D_RUNS/logs` | 日志目录 |

`train.sh` 没有专门的环境变量覆盖的开关（TASK2 的 `--invalid-mode`、
`--learned-upsample`、`--depth-noise-std` 等）可以直接追加到命令末尾：

```bash
bash train.sh --invalid-mode sparse --learned-upsample --depth-noise-std 0.05
```

## `scripts/train.py` 命令行参数

### 数据

| 参数 | 默认 | 可选值 / 说明 |
|---|---|---|
| `--data-root` | `$S2D_DATA_ROOT` 或 `<repo>/data/nyudepthv2` | h5 根目录 |
| `-m, --modality` | `rgbd` | `rgb` / `d` / `rgbd` |
| `-s, --num-samples` | `500` | **严格无放回**采样 N 个点 |
| `--max-depth` | `-1.0` | 负数 = 不限制最大深度 |
| `--sparsifier` | `uniform` | `uniform`（严格 N 点）/ `probabilistic`（p=N/n_valid）/ `lua_probabilistic`（p=N/(H·W)）/ `dynamic_uniform` / `grid` |
| `--depth-noise-std` | `0.0` | 稀疏深度高斯噪声标准差；`0` = 关闭 |
| `--no-rgb-normalize` | 关闭 | 加了这个参数才关闭 ImageNet 归一化 |
| `--lighting-std` | `0.1` | Lighting 强度；`0` = 关闭 |
| `--translate-px` | `20` | 随机平移的最大像素数（`tx, ty ~ U[-N, N]`）；`0` = 关闭 |
| `--color-jitter` | `0.4` | 颜色抖动强度（亮度/对比度/饱和度共用）；`0` = 关闭 |
| `--no-geometric-aug` | 关闭 | 关掉缩放/旋转/翻转/平移等几何增广 |
| `--geo-resize-height` | `250` | 训练第一次 Resize 的参考高度；Lua 用 240 |
| `--geo-rotate-deg` | `5` | 最大旋转角度；Lua 用 2.5 |
| `--resize-interpolation` | `nearest` | RGB 的 `nearest` / `bilinear` / `bicubic`；Lua 用 `bicubic` |
| `--depth-resize-interpolation` | `nearest` | 深度的插值方式；建议保持 `nearest`，避免插出虚假深度 |

### 模型（TASK2 消融）

| 参数 | 默认 | 可选值 / 说明 |
|---|---|---|
| `--learned-upsample` | 关闭 | 用学习上采样头替代 `conv3 + bilinear` |
| `--invalid-mode` | `zero` | `zero` / `sentinel` / `mask` / `sparse` |
| `--invalid-value` | `-1.0` | `sentinel` 模式填充的负值 |

### 模型（结构改进）

| 参数 | 默认 | 可选值 / 说明 |
|---|---|---|
| `-a, --arch` | `resnet50` | `resnet18` / `resnet50` |
| `-d, --decoder` | `upproj` | `deconv2` / `deconv3` / `upconv` / `upproj` |
| `--conv1-init` | `random` | `random` / `copy` |
| `--bottleneck-kernel` | `1` | 瓶颈卷积核；上游用 1，可试 3 |
| `--no-pretrain` | 关闭 | 不加载 ImageNet 权重 |
| `--multiscale` | `none` | `none` / `aspp` |
| `--unet-skips` | 关闭 | U-Net 跳连；要求 `--decoder upproj` |
| `--refiner` | `none` | `none` / `cspn-lite` |
| `--prop-kernel` | `3` | 奇数且 ≥3 |
| `--prop-steps` | `3` | 正整数 |
| `--no-preserve-sparse` | 关闭 | 关闭精炼阶段的稀疏点回填 |

### 优化与指标

| 参数 | 默认 | 可选值 / 说明 |
|---|---|---|
| `--epochs` | `15` | 总 epoch 数 |
| `-b, --batch-size` | `8` | 训练 batch |
| `--eval-batch-size` | `1` | 验证 batch；image 口径要求 1 |
| `--lr` | `0.01` | 初始学习率 |
| `--momentum` | `0.9` | SGD momentum |
| `--nesterov` | 关闭 | 使用 Nesterov momentum（Lua 原版开启） |
| `--weight-decay` | `1e-4` | weight decay |
| `--lr-step` | `5` | 每多少个 epoch 衰减一次 |
| `--lr-gamma` | `0.1` | 每次衰减乘数 |
| `--clip-grad-norm` | `0.0` | 梯度全局范数裁剪上限；`0` = 关闭。sparse 无效点前端建议开 `1.0` |
| `-c, --criterion` | `l1` | `l1` / `mse` / `berhu` / `gradient` / `normal` / `log` / `scale_inv` |
| `--metric-reduction` | `image` | `image` / `pixel` |
| `--workers` | `10` | DataLoader worker 数 |
| `--seed` | `0` | 随机种子 |
| `--val-sampling-seed` | `0` | 验证集稀疏采样种子 |

### 分阶段训练与输出

| 参数 | 默认 | 说明 |
|---|---|---|
| `--init-checkpoint` | 空 | 主网络权重；开始精炼/继续训练实验 |
| `--refiner-only-epochs` | `3` | 冻结主网络的轮数 |
| `--refiner-lr` | `1e-3` | 冻结阶段学习率 |
| `--joint-lr` | `1e-4` | 联合阶段 / 继续训练学习率 |
| `--out-dir` | `s2d_baseline/runs`（或 `$S2D_RUNS`） | 输出根目录 |
| `--run-name` | 空 | 空 = 自动拼名 |
| `--print-freq` | `50` | 打印间隔 |
| `--save-samples` | `8` | 训练脚本只解析；可视化由 `evaluate.py` 负责 |
| `--limit-train` | `0` | 只用前 N 张训练图（试跑） |
| `--limit-val` | `0` | 只用前 N 张验证图（试跑） |
| `--resume` | 空 | checkpoint 路径；完整续训 |

> `--limit-train` / `--limit-val` 不写进 config，只用于试跑。

## 输出目录与命名

`<out_dir>/<run_name>/`。没有显式给 `--run-name` 时，目录名按以下顺序拼接：

```
{arch}_{decoder}_{modality}_s{num_samples}_{criterion}
_ms-{multiscale}_skip-{0|1}_ref-{refiner}_k{prop_kernel}_t{prop_steps}
_{invalid_mode}[_learned][_sp{sparsifier}][_dn{depth_noise_std}][_tp{translate_px}]
[_ls{lighting_std}][_cj{color_jitter}][_norm0][_geo0]_sd{seed}
```

其中：

- `_learned` 只在 `--learned-upsample` 时出现；
- `_sp...` 只在 `--sparsifier` 不是 `uniform` 时出现；
- `_dn...` 只在 `--depth-noise-std > 0` 时出现；
- `_tp...` 只在 `--translate-px` 不是默认值 20 时出现；
- `_ls...` / `_cj...` 只在 `--lighting-std` / `--color-jitter` 不是默认值时出现；
- `_norm0` 表示关闭了 ImageNet 归一化，`_geo0` 表示关闭了几何增广；
- `_sd{seed}` 始终出现，方便 seed 0/1/2 的重复实验区分；
- 目录已存在时追加 `_YYYYmmdd-HHMMSS`，不覆盖旧实验。

显式 `--run-name` 时完全使用指定名字（`scripts/ablate.py`、`scripts/task2.py` 会自动把 seed 编进去）。

一个 run 目录的内容：

```
<out_dir>/<run_name>/
├── config.json                 训练配置快照
├── run_info.json               git commit/dirty、环境、命令行、时间
├── run_info_resume_*.json      每次续训的环境快照（仅 --resume）
├── experiment.json             参数量、初始化来源、试跑截断
├── initialization.json         仅 --init-checkpoint：权重加载报告
├── metrics.csv                 每 epoch 一行
├── summary.json                结束时：状态、耗时、best、各 checkpoint
├── last.pth.tar                最新 epoch
├── best.pth.tar                整个 run 的验证集 image RMSE 最优
├── <stage>_best.pth.tar        每个训练阶段的最优（如 joint_best）
├── eval/
│   └── <split>/<checkpoint名>_<refined|coarse>/
│       ├── metrics.json
│       ├── sample_*.png
│       └── error_*.png
└── analysis/
    └── <split>/<checkpoint名>/
        ├── boundary.csv
        ├── boundary_summary.json
        ├── boundary_thresholds.csv
        ├── boundary_per_image.csv
        ├── boundary_error_distribution.json
        └── texture.csv
```

`metrics.csv` 字段：`epoch, lr, stage, epoch_seconds, train_loss, train_rmse,
train_absrel, val_rmse, val_absrel, val_mae, val_lg10, val_delta1/2/3`。
best 选择标准是**验证集 image RMSE 最小**。

`summary.json` 关键字段：`status`（completed / interrupted / failed）、
`started_at` / `ended_at` / `total_seconds`、`best_rmse` / `best_epoch`、
`last_metrics`、`checkpoints`、`git`、`argv`。

## 评估、分析与自检

```bash
# 指标 + 四联图 + 误差图（默认写到 <run>/eval/val/best_refined/）
python -m scripts.evaluate --checkpoint runs/<run>/best.pth.tar --save-samples 8

# 同一 run 的多个 checkpoint 互不覆盖
python -m scripts.evaluate --checkpoint runs/<run>/joint_best.pth.tar
python -m scripts.evaluate --checkpoint runs/<run>/joint_best.pth.tar \
  --prediction coarse

# 边界 / 无纹理分桶（默认写到 <run>/analysis/val/<checkpoint名>/）
python -m scripts.analyze --checkpoint runs/<run>/best.pth.tar --bins 4 --stride 8

# 最终方案使用的边界分析（阈值 0.5、10 桶、误差分位数与 top-k）
python -m scripts.analyze --checkpoint runs/<run>/best.pth.tar --bins 10 \
  --boundary-threshold 0.5 \
  --boundary-thresholds 0.01,0.02,0.05,0.1,0.2,0.5,1.0 \
  --error-percentiles 50,90,95,99,99.9 \
  --error-topk 0.001,0.005,0.01,0.05

# 单样本数据自检
python -m scripts.debug_sample --split val --index 0 --modality rgbd --num-samples 500
```

`evaluate.py` 参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--checkpoint` | 必填 | checkpoint 路径 |
| `--split` | `val` | `train` / `val`；评估时强制关闭增广 |
| `--data-root` | checkpoint 里的配置 | 数据根目录 |
| `--output-dir` | `<checkpoint 目录>/eval/<split>/<checkpoint名>_<prediction>` | 输出目录 |
| `--save-samples` | `8` | 保存多少张四联图，0 = 不保存 |
| `--prediction` | `refined` | `refined` / `coarse` |
| `--workers` | `4` | DataLoader worker 数 |
| `--device` | `cuda` | 计算设备 |

`analyze.py` 参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--checkpoint` | 必填 | checkpoint 路径 |
| `--split` | `val` | `train` / `val`；分析时强制关闭增广 |
| `--data-root` | checkpoint 里的配置 | 数据根目录 |
| `--output-dir` | `<checkpoint 目录>/analysis/<split>/<checkpoint名>` | 输出目录 |
| `--bins` | `4` | 分桶数 |
| `--stride` | `8` | 每 N 个有效像素取 1 个；1 = 全量 |
| `--boundary-threshold` | `0.05` | 主边界阈值（GT Sobel 梯度）；边界实验用 `0.5` |
| `--boundary-thresholds` | `0.01,0.02,0.05,0.1,0.2` | 阈值扫描列表 |
| `--error-percentiles` | `50,90,95,99,99.9` | 边界绝对误差分位数 |
| `--error-topk` | `0.001,0.005,0.01,0.05` | 边界误差 top-k 平方误差占比 |
| `--workers` | `4` | DataLoader worker 数 |
| `--device` | `cuda` | 计算设备 |

`metrics.json` 除了 `image` / `pixel` 两套指标，还记录 `checkpoint`、
`checkpoint_epoch`、`split`、`prediction`、`num_images`、`created_at` 和完整配置。

## 实验矩阵

### 统一消融矩阵（`scripts/ablation/`）

按消融部分分目录，**每个实验一个 bash 文件**，共用 `_common.sh` 里的基线。
覆盖损失、数据增强、上采样、无效点、网络结构、论文采样协议六组，基线统一为
ResNet50 + upproj + RGBD + 500 点 + ImageNet 归一化 + no-Lighting + MSE。
每个 seed 共 36 个 run（含 3 个论文协议实验、4 个最终组合 cell 和 1 个 sentinel 变体）。

```bash
conda activate s2d

# 先跑基线（refiner 依赖它的 checkpoint）
SEED=0 bash scripts/ablation/00_baseline/baseline.sh

# 单个实验（先 DRY_RUN=1 检查命令）
DRY_RUN=1 SEED=0 bash scripts/ablation/01_loss/berhu.sh
SEED=0 bash scripts/ablation/02_augmentation/no_color.sh
SEED=0 bash scripts/ablation/03_upsampling/deconv3.sh
SEED=0 bash scripts/ablation/04_invalid_points/mask.sh
SEED=0 bash scripts/ablation/05_network/multiscale.sh

# 某个部分全部
for f in scripts/ablation/01_loss/*.sh; do SEED=0 bash "$f"; done

# 全部实验 + 三个 seed（目录排序保证 baseline 在 refiner 之前）
for s in 0 1 2; do
    for f in scripts/ablation/0*/*.sh; do SEED=$s bash "$f"; done
done
```

环境变量：`PYTHON GPU ARCH DATA_ROOT OUT_DIR EPOCHS BATCH_SIZE WORKERS
SEED VAL_SAMPLING_SEED SKIP_EXISTING DRY_RUN SMOKE PRETRAIN EXTRA_ARGS`。
每个 run 的日志写到 `<OUT_DIR>/logs/<run_name>_sd<SEED>.log`。
完整说明见 [`scripts/ablation/README.md`](scripts/ablation/README.md)。

### TASK2：上采样 + 无效点（24 组）

```bash
# 只打印命令
python -m scripts.task2

# 跑其中一组（名字不带 seed，脚本会自动加 _sd{seed}）
python -m scripts.task2 --experiment t2_upproj_bilinear_zero --seed 0 --run
```

### network-ablation：结构消融 + 对照（12 组）

```bash
# 只打印命令：4 组主网络 + 4 组精炼 + 4 组继续训练对照
python -m scripts.ablate --data-root /data/nyudepthv2 --out-dir runs/ablations

# 实际执行；目录名包含 seed，重复实验请用 --prefix 或不同 --seed
python -m scripts.ablate --data-root /data/nyudepthv2 --out-dir runs/ablations --execute
```

## 可复现性

- `run_info.json` 记录 git commit 与 dirty 标记；**正式实验前请提交代码**，
  否则结果无法追溯到具体版本。
- 验证集稀疏点由 `--val-sampling-seed` 和样本索引固定，不受 epoch / worker 数影响。
- 训练增广使用 DataLoader 的随机流；改变 `--workers` 或 `--seed` 会改变增广序列，
  对比实验应保持两者一致。
- 建议每个配置跑 seed 0/1/2，报告均值与标准差；目录名已包含 `_sd{seed}`。
- CUDA 卷积本身仍可能非确定性，报告里注明即可。

## 汇总已完成实验与曲线

只统计 `summary.json` 里 `status: completed` 的 run（未完成/中断的自动跳过）。

```bash
# 生成 summary.csv 和 summary.md
python -m scripts.summarize_runs
#   -> runs/ablations/_summary/summary.{csv,md}

# 每个 run 一张曲线图 + 每个指标的小多图
python -m scripts.plot_curves
#   -> runs/ablations/_curves/<run>.png
#      runs/ablations/_curves/overview_<metric>.png

# 只汇总某些组 / 只画某些指标
python -m scripts.summarize_runs --groups baseline loss network
python -m scripts.plot_curves --groups loss network \
    --metrics train_loss val_rmse
```

深度回归没有分类 accuracy；`plot_curves.py` 默认把 `val_delta1`（δ1）当作
accuracy 类指标，同时画 `train_loss`、`val_rmse`、`val_absrel`。

## 单元测试

```bash
python -m unittest discover -s tests -v
```

## 常用示例

```bash
# 默认：upproj + rgbd + 500
bash train.sh

# 指定 GPU / 快速试跑
GPU=3 bash train.sh
EPOCHS=1 WORKERS=0 LIMIT_TRAIN=64 LIMIT_VAL=64 bash train.sh

# 换解码器 / 改 batch / 200 点对照
DECODER=deconv3 bash train.sh
BATCH_SIZE=4 bash train.sh
SAMPLES=200 bash train.sh

# 论文式 Bernoulli 采样（期望 20 点）
bash train.sh --sparsifier probabilistic --num-samples 20

# 不加载 ImageNet 权重
PRETRAIN=0 bash train.sh

# 数据增强消融：基线（归一化开、Lighting 关）
LIGHTING_STD=0 bash train.sh

# 只关几何增广 / 只关颜色抖动 / 完全关闭训练增广
GEOMETRIC_AUG=0 bash train.sh
COLOR_JITTER=0 bash train.sh
GEOMETRIC_AUG=0 COLOR_JITTER=0 TRANSLATE_PX=0 LIGHTING_STD=0 bash train.sh

# TASK2 消融
bash train.sh --learned-upsample --invalid-mode sparse

# 结构改进：多尺度 + 跳连，然后冻结精炼
MULTISCALE=aspp UNET_SKIPS=1 RUN_NAME=ms_skip_backbone bash train.sh
REFINER=cspn-lite INIT_CHECKPOINT=runs/ms_skip_backbone/best.pth.tar \
  RUN_NAME=ms_skip_refined bash train.sh

# 续训
RESUME=/root/Test/s2d_baseline_runs/<run>/last.pth.tar bash train.sh
```
