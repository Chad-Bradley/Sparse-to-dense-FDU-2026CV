# 全量实验结果汇总（2026-12-01）

> 数据来源：`results/`，仅统计 `summary.json` 中 `status=completed` 的 run。  
> 指标：best checkpoint（按验证集 **image RMSE** 选择）上的 image 口径指标。  
> `seed 0/1/2` 为真正的不同随机种子；同 seed 重跑不当作 seed。  
> 当前有效 run：**48 个**；重复/旧协议/failed 见文末“排除记录”。  
> 标有 **`[Tier1 待补]` / `[Tier2 待补]`** 的配置，是后续要补 seed 1/2 的组。

---

## 0. 关键结论速览

| 项目 | seed | image RMSE | AbsRel | MAE | lg10 | δ1 | δ2 | δ3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0/1/2 | **0.1872 ± 0.0008** | 0.0410 ± 0.0003 | 0.1117 ± 0.0012 | 0.0177 ± 0.0001 | 0.9818 ± 0.0003 | 0.9973 ± 0.0001 | 0.9995 ± 0.0000 |
| A+B+C, lr=0.01 | 0/1/2 | **0.1450 ± 0.0002** | 0.0276 ± 0.0001 | 0.0747 ± 0.0003 | 0.0119 ± 0.0000 | 0.9890 ± 0.0001 | 0.9983 ± 0.0000 | 0.9997 ± 0.0000 |
| B+C, lr=0.01 | 0/1/2 | **0.1511 ± 0.0019** | 0.0283 ± 0.0003 | 0.0775 ± 0.0012 | 0.0122 ± 0.0001 | 0.9878 ± 0.0003 | 0.9981 ± 0.0001 | 0.9996 ± 0.0000 |
| **A+B+C, lr=0.02（最终）** | 0/1/2 | **0.1336 ± 0.0010** | 0.0242 ± 0.0005 | 0.0664 ± 0.0009 | 0.0104 ± 0.0002 | 0.9908 ± 0.0001 | 0.9986 ± 0.0000 | 0.9997 ± 0.0000 |

补充：

- 最终方案 seed 1 正式 evaluate（`ab_sens_lr02_sd1`）：
  **image RMSE 0.1331 / AbsRel 0.0243 / MAE 0.0663 / lg10 0.0105 / δ1 0.9909**；
  pixel RMSE 0.1569。
- 相对 baseline 0.1872，最终方案降低约 **28.6%**。
- P3 论文协议 20/50/200：**0.3583 / 0.2870 / 0.2214**，与论文
  0.351 / 0.281 / 0.230 相差 +2.1% / +2.1% / −3.7%。

---

## 1. Baseline（3 seed）

配置：ResNet50 + upproj + RGBD + 500 uniform + zero invalid + MSE；
无 skips / multiscale / refiner；lr=0.01，batch=8，15 epoch，clip=1.0。

| run | seed | best epoch | RMSE | AbsRel | MAE | lg10 | δ1 | δ2 | δ3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ab_base_sd0` | 0 | 11 | 0.1880 | 0.0414 | 0.1130 | 0.0178 | 0.9821 | 0.9973 | 0.9995 |
| `ab_base_sd1` | 1 | 15 | 0.1864 | 0.0408 | 0.1109 | 0.0176 | 0.9819 | 0.9973 | 0.9995 |
| `ab_base_sd2` | 2 | 14 | 0.1870 | 0.0410 | 0.1111 | 0.0177 | 0.9815 | 0.9972 | 0.9995 |
| **mean ± std** | 0/1/2 | — | **0.1872 ± 0.0008** | 0.0410 ± 0.0003 | 0.1117 ± 0.0012 | 0.0177 ± 0.0001 | 0.9818 ± 0.0003 | 0.9973 ± 0.0001 | 0.9995 ± 0.0000 |

备注：

- `ab_base_sd0_1` / `ab_base_sd0_2` 是 **seed 0 的同配置重跑**，不是 seed；
  不在上表统计。旧 rerun 均值 0.1854，seed 均值 0.1872。
- `baseline_1` 与 `ab_base_sd0` 完全重复，排除。

---

## 2. 损失函数（单 seed，seed 0）

配置：baseline 结构；500 uniform + zero invalid；lr=0.01，batch=8，15 epoch。
MSE 使用 `ab_base_sd0` 作参照。

| run | criterion | best epoch | RMSE | AbsRel | MAE | lg10 | δ1 | δ2 | δ3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ab_base_sd0` | **MSE** | 11 | **0.1880** | 0.0414 | 0.1130 | 0.0178 | 0.9821 | 0.9973 | 0.9995 |
| `ab_loss_berhu_sd0` | BerHu | 11 | 0.1979 | 0.0404 | 0.1142 | 0.0175 | 0.9793 | 0.9966 | 0.9993 |
| `ab_loss_l1_sd0` | L1 | 11 | 0.2242 | 0.0415 | 0.1236 | 0.0183 | 0.9744 | 0.9949 | 0.9987 |
| `ab_loss_scale_inv_sd0` | Scale-Invariant | 11 | 0.2360 | 0.0482 | 0.1441 | 0.0212 | 0.9748 | 0.9965 | 0.9994 |
| `ab_loss_log_sd0` | Log | 9 | 0.3701 | 0.0594 | 0.2116 | 0.0412 | 0.9676 | 0.9896 | 0.9941 |
| `ab_loss_gradient_sd0` | Gradient | 12 | 2.9538 | 1.0001 | 2.7692 | 6.3716 | 0.0000 | 0.0000 | 0.0001 |
| `ab_loss_normal_sd0` | Normal | 9 | 2.9537 | 1.0003 | 2.7694 | 6.3783 | 0.0000 | 0.0000 | 0.0000 |

备注：

- MSE 最好；BerHu 次之，但 RMSE 仍高约 0.010。
- Gradient/Normal **单独作为 criterion 会塌缩**，不能单独使用，只能考虑辅助损失。
- 这组全部 seed 0；报告中标为探索性结果，不需要全补 seed。

---

## 3. 数据增强（单 seed，seed 0）

配置：baseline 结构；500 uniform + zero invalid；lr=0.01，batch=8，15 epoch。
`baseline` 行为 `ab_base_sd0`。

| run | 改动 | best epoch | RMSE | AbsRel | MAE | lg10 | δ1 | δ2 | δ3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ab_base_sd0` | baseline | 11 | 0.1880 | 0.0414 | 0.1130 | 0.0178 | 0.9821 | 0.9973 | 0.9995 |
| `ab_aug_no_geometry_sd0` | 关闭几何增广 | 13 | 0.1738 | 0.0368 | 0.0981 | 0.0157 | 0.9834 | 0.9975 | 0.9995 |
| `ab_aug_none_sd0` | 关闭几何 + ColorJitter | 13 | 0.1739 | 0.0368 | 0.0999 | 0.0158 | 0.9840 | 0.9976 | 0.9996 |
| `ab_aug_no_color_sd0_1` | 关闭 ColorJitter | 13 | 0.1789 | 0.0386 | 0.1010 | 0.0164 | 0.9820 | 0.9973 | 0.9995 |
| `ab_aug_lighting_sd0` | Lighting 0.1 | 13 | 0.1831 | 0.0409 | 0.1056 | 0.0173 | 0.9807 | 0.9971 | 0.9995 |
| `ab_aug_translate20_sd0` | 平移 ±20 | 11 | 0.1854 | 0.0410 | 0.1087 | 0.0175 | 0.9811 | 0.9972 | 0.9995 |
| `ab_aug_depth_noise_sd0` | 深度噪声 | 13 | 0.1861 | 0.0405 | 0.1107 | 0.0175 | 0.9821 | 0.9973 | 0.9995 |
| `ab_aug_no_norm_sd0` | 关闭 ImageNet 归一化 | 10 | 0.1905 | 0.0410 | 0.1146 | 0.0178 | 0.9821 | 0.9973 | 0.9995 |
| `ab_aug_spars_dynamic_sd0` | dynamic_uniform 采样 | 14 | 0.1933 | 0.0421 | 0.1146 | 0.0181 | 0.9803 | 0.9968 | 0.9993 |
| `ab_aug_spars_grid_sd0` | grid 采样 | 10 | 0.1622 | 0.0348 | 0.0966 | 0.0151 | 0.9873 | 0.9984 | 0.9997 |

备注：

- `none` / `no_geometry` 最好，说明当前增广偏强；最终方案采用 none。
- `grid` 数值最好，但**不是严格 500 点**：228×304、step=10 时有 713 个网格位置，
  有效点约 500 且随图变化，`num_samples` 被忽略，不能和严格 500 点混排。
- `dynamic_uniform` 每图点数 100–1000，也不是严格 500。

---

## 4. 上采样（单 seed，seed 0）

配置：baseline 结构；500 uniform + zero invalid；lr=0.01，batch=8，15 epoch。
upproj 参照使用同 commit 的 `ab_base_sd0_1`（seed 0 rerun）。

| run | decoder | best epoch | RMSE | AbsRel | MAE | lg10 | δ1 | δ2 | δ3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ab_base_sd0_1` | **upproj** | 13 | **0.1833** | 0.0392 | 0.1056 | 0.0168 | 0.9816 | 0.9972 | 0.9995 |
| `ab_up_upconv_sd0` | upconv | 13 | 0.1844 | 0.0394 | 0.1078 | 0.0170 | 0.9817 | 0.9973 | 0.9995 |
| `ab_up_deconv2_sd0` | deconv2 | 9 | 0.1858 | 0.0410 | 0.1078 | 0.0175 | 0.9809 | 0.9970 | 0.9994 |
| `ab_up_deconv3_sd0` | deconv3 | 13 | 0.1858 | 0.0401 | 0.1102 | 0.0173 | 0.9822 | 0.9974 | 0.9995 |
| `ab_up_learned_sd0` | learned | 10 | 0.1875 | 0.0408 | 0.1105 | 0.0175 | 0.9812 | 0.9972 | 0.9995 |

备注：四种解码器差异很小，upproj 没有劣势；learned 略差。无需补 seed。

---

## 5. 无效点处理（单 seed，seed 0）

配置：baseline 结构；500 uniform；lr=0.01，batch=8，15 epoch；`zero` 为参照。

| run | invalid_mode | best epoch | RMSE | AbsRel | MAE | lg10 | δ1 | δ2 | δ3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ab_base_sd0` | zero | 11 | 0.1880 | 0.0414 | 0.1130 | 0.0178 | 0.9821 | 0.9973 | 0.9995 |
| `ab_inv_sparse_sd0` | sparse | 13 | **0.1730** | 0.0362 | 0.0983 | 0.0156 | 0.9842 | 0.9977 | 0.9996 |
| `ab_inv_sentinel_sd0` | sentinel | 10 | 0.1768 | 0.0370 | 0.1006 | 0.0160 | 0.9833 | 0.9975 | 0.9995 |
| `ab_inv_mask_sd0` | mask | 9 | 0.1888 | 0.0416 | 0.1124 | 0.0180 | 0.9814 | 0.9973 | 0.9995 |

备注：sparse 最好；sentinel 次之；mask 基本无收益。最终方案采用 sparse。

---

## 6. 网络结构（单 seed，seed 0）

配置：baseline 结构；500 uniform + zero invalid；lr=0.01，batch=8。

| run | 改动 | epochs | best epoch | RMSE | AbsRel | MAE | lg10 | δ1 | δ2 | δ3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ab_base_sd0` | baseline | 15 | 11 | 0.1880 | 0.0414 | 0.1130 | 0.0178 | 0.9821 | 0.9973 | 0.9995 |
| `ab_struct_skip_sd0` | unet-skips | 15 | 8 | **0.1668** | 0.0348 | 0.0926 | 0.0150 | 0.9854 | 0.9977 | 0.9995 |
| `ab_struct_ms_skip_sd0` | multiscale + skips | 15 | 13 | 0.1682 | 0.0345 | 0.0927 | 0.0147 | 0.9849 | 0.9975 | 0.9995 |
| `ab_struct_ms_sd0_1` | multiscale | 15 | 13 | 0.1826 | 0.0398 | 0.1050 | 0.0170 | 0.9813 | 0.9972 | 0.9995 |
| `ab_struct_cont_sd0` | continued control | 5 | 5 | 0.1824 | 0.0397 | 0.1054 | 0.0169 | 0.9817 | 0.9973 | 0.9995 |
| `ab_struct_refiner_sd0` | CSPN-lite refiner | 8 | 5 | 0.1797 | 0.0385 | 0.1024 | 0.0164 | 0.9822 | 0.9973 | 0.9995 |

备注：

- U-Net skips 是单结构最大收益；multiscale 叠加没有额外收益。
- refiner 与 continued control 比较：0.1797 vs 0.1824，仅好 0.0027；
  refiner 是 3 epoch refiner-only + 5 epoch joint，control 是多训 5 epoch。
- multiscale/refiner 收益小，不需要补 seed。

---

## 7. 2×2×2 最终组合矩阵

因子：

- **A**：none（关闭几何增广 + ColorJitter）
- **B**：invalid-mode sparse
- **C**：unet-skips

固定：500 uniform、MSE、upproj、lr=0.01、batch=8、15 epoch、clip=1.0。

### 7.1 各 cell（seed 0 指标；3 seed cell 见 7.2）

| cell | 配置 | seed | best epoch | RMSE | AbsRel | MAE | lg10 | δ1 | δ2 | δ3 | 状态 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | aug + zero + no skips | 0 | 11 | 0.1880 | 0.0414 | 0.1130 | 0.0178 | 0.9821 | 0.9973 | 0.9995 | 3 seed 已完成 |
| A | none + zero | 0 | 13 | 0.1739 | 0.0368 | 0.0999 | 0.0158 | 0.9840 | 0.9976 | 0.9996 | **[Tier1 待补 seed1/2]** |
| B | aug + sparse | 0 | 13 | 0.1730 | 0.0362 | 0.0983 | 0.0156 | 0.9842 | 0.9977 | 0.9996 | **[Tier1 待补 seed1/2]** |
| C | aug + skips | 0 | 8 | 0.1668 | 0.0348 | 0.0926 | 0.0150 | 0.9854 | 0.9977 | 0.9995 | **[Tier1 待补 seed1/2]** |
| A+B | none + sparse | 0 | 6 | 0.5863 | 0.1729 | 0.4417 | 0.0720 | 0.7495 | 0.9388 | 0.9837 | **[Tier1 待补 seed1/2；异常]** |
| A+C | none + skips | 0 | 13 | 0.1562 | 0.0316 | 0.0850 | 0.0136 | 0.9876 | 0.9980 | 0.9996 | **[Tier1 待补 seed1/2]** |
| B+C | aug + sparse + skips | 0 | 10 | 0.1496 | 0.0283 | 0.0766 | 0.0121 | 0.9880 | 0.9981 | 0.9996 | 3 seed 已完成 |
| **A+B+C** | none + sparse + skips | 0 | 10 | **0.1452** | 0.0277 | 0.0746 | 0.0119 | 0.9889 | 0.9983 | 0.9997 | 3 seed 已完成 |
| A+B'+C | none + sentinel + skips | 0 | 13 | 0.1570 | 0.0317 | 0.0851 | 0.0137 | 0.9872 | 0.9980 | 0.9996 | **[Tier2 待补 seed1/2]** |

### 7.2 已有 3 seed 的 cell（mean ± std）

| cell | seed | RMSE | AbsRel | MAE | lg10 | δ1 | δ2 | δ3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0/1/2 | **0.1872 ± 0.0008** | 0.0410 ± 0.0003 | 0.1117 ± 0.0012 | 0.0177 ± 0.0001 | 0.9818 ± 0.0003 | 0.9973 ± 0.0001 | 0.9995 ± 0.0000 |
| B+C | 0/1/2 | **0.1511 ± 0.0019** | 0.0283 ± 0.0003 | 0.0775 ± 0.0012 | 0.0122 ± 0.0001 | 0.9878 ± 0.0003 | 0.9981 ± 0.0001 | 0.9996 ± 0.0000 |
| **A+B+C, lr=0.01** | 0/1/2 | **0.1450 ± 0.0002** | 0.0276 ± 0.0001 | 0.0747 ± 0.0003 | 0.0119 ± 0.0000 | 0.9890 ± 0.0001 | 0.9983 ± 0.0000 | 0.9997 ± 0.0000 |

### 7.3 最终方案（lr=0.02，不属于 lr=0.01 矩阵）

| cell | seed | best epoch | RMSE | AbsRel | MAE | lg10 | δ1 | δ2 | δ3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A+B+C, lr=0.02 | 0 | 7 | 0.1348 | 0.0246 | 0.0674 | 0.0106 | 0.9907 | 0.9986 | 0.9997 |
| A+B+C, lr=0.02 | 1 | 12 | 0.1331 | 0.0243 | 0.0663 | 0.0105 | 0.9909 | 0.9986 | 0.9997 |
| A+B+C, lr=0.02 | 2 | 14 | 0.1330 | 0.0237 | 0.0656 | 0.0102 | 0.9908 | 0.9986 | 0.9997 |
| **mean ± std** | 0/1/2 | — | **0.1336 ± 0.0010** | 0.0242 ± 0.0005 | 0.0664 ± 0.0009 | 0.0104 ± 0.0002 | 0.9908 ± 0.0001 | 0.9986 ± 0.0000 | 0.9997 ± 0.0000 |

备注：

- A+B（none + sparse，无 skips）在 seed 0 出现 **0.5863** 的异常，训练/验证差距大，
  更像泛化崩溃而不是正常组合；补 seed 1/2 后可判断是否 seed 0 偶发。
- A+B+C 在 lr=0.01 下 3 seed 非常稳定；lr=0.02 进一步降到 0.1336。
- sentinel 版（A+B'+C）只比 sparse 版差 0.0118（0.1570 vs 0.1452），但为单 seed；
  Tier2 补 seed 后确认。

---

## 8. 参数敏感性（最终方案 A+B+C）

固定 500 uniform、none、sparse、skips；只改一个超参数。

| run | lr | batch | epochs | seed | best epoch | RMSE | AbsRel | MAE | lg10 | δ1 | δ2 | δ3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ab_final_none_sparse_skip_sd0/1/2` | 0.01 | 8 | 15 | 0/1/2 | — | **0.1450 ± 0.0002** | 0.0276 ± 0.0001 | 0.0747 ± 0.0003 | 0.0119 ± 0.0000 | 0.9890 ± 0.0001 | 0.9983 ± 0.0000 | 0.9997 ± 0.0000 |
| `ab_sens_lr005_sd1` | 0.005 | 8 | 15 | 1 | 14 | 0.1677 | 0.0340 | 0.0910 | 0.0146 | 0.9846 | 0.9977 | 0.9996 |
| `ab_sens_lr02_sd0` | 0.02 | 8 | 15 | 0 | 7 | 0.1348 | 0.0246 | 0.0674 | 0.0106 | 0.9907 | 0.9986 | 0.9997 |
| `ab_sens_lr02_sd1` | 0.02 | 8 | 15 | 1 | 12 | 0.1331 | 0.0243 | 0.0663 | 0.0105 | 0.9909 | 0.9986 | 0.9997 |
| `ab_sens_lr02_sd2` | 0.02 | 8 | 15 | 2 | 14 | 0.1330 | 0.0237 | 0.0656 | 0.0102 | 0.9908 | 0.9986 | 0.9997 |
| **lr=0.02 mean ± std** | 0.02 | 8 | 15 | 0/1/2 | — | **0.1336 ± 0.0010** | 0.0242 ± 0.0005 | 0.0664 ± 0.0009 | 0.0104 ± 0.0002 | 0.9908 ± 0.0001 | 0.9986 ± 0.0000 | 0.9997 ± 0.0000 |
| `ab_sens_batch16_sd1` | 0.01 | 16 | 15 | 1 | 13 | 0.1664 | 0.0341 | 0.0901 | 0.0146 | 0.9847 | 0.9977 | 0.9996 |
| `ab_sens_epochs20_sd1` | 0.01 | 8 | 20 | 1 | 14 | 0.1446 | 0.0274 | 0.0741 | 0.0118 | 0.9890 | 0.9983 | 0.9997 |

备注：

- lr=0.02 在 3 seed 上稳定优于 lr=0.01；最终方案采用 lr=0.02。
- lr=0.005、batch=16 明显更差；epochs=20 没有收益。
- 除 lr=0.02 外都是单 seed，但差距大/结论明确，不需要补。

---

## 9. 论文协议 P3（Lua 对齐）

配置：`lua_probabilistic` + Lighting 0.1 + Nesterov + geo 240/2.5° +
RGB bicubic / depth nearest + lr=0.01 ×0.2/5 epoch + batch=16 + 20 epoch +
clip=1.0 + seed 0 + zero invalid。

| run | m | 实际有效点（约） | best epoch | RMSE | AbsRel | MAE | lg10 | δ1 | δ2 | δ3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ab_paper_lua20_sd0` | 20 | ~14 | 20 | 0.3583 | 0.0872 | 0.2337 | 0.0369 | 0.9181 | 0.9840 | 0.9962 |
| `ab_paper_lua50_sd0` | 50 | ~35 | 20 | 0.2870 | 0.0663 | 0.1765 | 0.0280 | 0.9508 | 0.9905 | 0.9977 |
| `ab_paper_lua200_sd0_3` | 200 | ~140 | 20 | 0.2214 | 0.0491 | 0.1297 | 0.0208 | 0.9711 | 0.9951 | 0.9989 |

与论文对照：

| 点数 | 论文 RMSE | P3 RMSE | gap | 论文 REL | P3 REL | 论文 δ1 | P3 δ1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.351 | 0.3583 | +2.1% | 0.078 | 0.0872 | 92.8 | 91.81 |
| 50 | 0.281 | 0.2870 | +2.1% | 0.059 | 0.0663 | 95.5 | 95.08 |
| 200 | 0.230 | 0.2214 | −3.7% | 0.044 | 0.0491 | 97.1 | 97.11 |

备注：

- 论文的 20/50/200 是 Bernoulli 参数 `m`；`p=m/(H×W)`，实际有效点约 0.7m。
- 三个配置 best epoch 都是 20（最后一轮），还没完全饱和；可选 25/30 epoch。
- P3 只有 seed 0；如果要误差棒，补 seed 1/2（Tier4，可选）。

---

## 10. 待补实验：Tier1 / Tier2

### 10.1 Tier1：把 2×2×2 矩阵补到 3 seed（10 个 run）

> 表中 `SEED=1/2` 表示分别用 `SEED=1` 和 `SEED=2` 各跑一次。

| cell | 现有 | 要补 | 命令 |
|---|---|---|---|
| A（none + zero） | seed 0 | seed 1/2 | `SEED=1/2 bash scripts/ablation/02_augmentation/none.sh` |
| B（aug + sparse） | seed 0 | seed 1/2 | `SEED=1/2 bash scripts/ablation/04_invalid_points/sparse.sh` |
| C（aug + skips） | seed 0 | seed 1/2 | `SEED=1/2 bash scripts/ablation/05_network/unet_skips.sh` |
| A+B（none + sparse） | seed 0（0.5863 异常） | seed 1/2 | `SEED=1/2 bash scripts/ablation/07_final/A_B_none_sparse.sh` |
| A+C（none + skips） | seed 0 | seed 1/2 | `SEED=1/2 bash scripts/ablation/07_final/A_C_none_skip.sh` |

补完后，8 个 cell 全部是 seed 0/1/2；可以报告主效应、交互效应和 mean±std。

### 10.2 Tier2：最终方案的 sentinel 对照（2 个 run）

| cell | 现有 | 要补 | 命令 |
|---|---|---|---|
| A+B'+C（none + sentinel + skips） | seed 0（0.1570） | seed 1/2 | `SEED=1/2 bash scripts/ablation/07_final/A_B_C_none_sentinel_skip.sh` |

用途：确认 sparse 0.1452 vs sentinel 0.1570 不是单 seed 偶然。

### 10.3 可选 Tier3/Tier4

- Tier3：BerHu / L1 各补 seed 1/2（4 run），确认 MSE 优势；
- Tier4：P3 补 seed 1/2（6 run），或 P3 200 点补 25/30 epoch（2 run）；
- 边界实验 E0–E7：见 `BOUNDARY_BLUR_NOTES.md`，先单 seed。

---

## 11. 每组配置备注

| 组别 | 数据/采样 | 模型 | 训练 |
|---|---|---|---|
| baseline | 500 uniform，zero invalid | ResNet50 + upproj，无增强结构 | MSE，lr .01，b8，15ep，clip1.0 |
| loss | 同上 | 同上 | 只换 criterion；其余同上 |
| augmentation | 500 uniform，zero invalid | 同上 | 只换几何/颜色/Lighting/translate/noise/norm/采样；其余同上 |
| upsampling | 500 uniform，zero invalid | 只换 decoder：deconv2/deconv3/upconv/upproj/learned | 同上 |
| invalid_points | 500 uniform | zero/sentinel/mask/sparse adapter | 同上 |
| network | 500 uniform，zero invalid | multiscale、unet-skips、multiscale+skips、refiner | 同上；refiner 为 3+5 epoch 分阶段，control 5 epoch |
| final_combo | 500 uniform | A/B/C 组合，MSE | lr .01，b8，15ep，clip1.0 |
| sensitivity | 500 uniform | A+B+C | 只改 lr / batch / epochs |
| paper_protocol | lua_probabilistic，m=20/50/200 | ResNet50 + upproj，zero invalid | Lighting .1，Nesterov，geo 240/2.5，RGB bicubic/depth nearest，lr .01 γ.2，b16，20ep，clip1.0 |
| final（lr=.02） | 500 uniform，sparse invalid | A+B+C | MSE，lr .02，b8，15ep，clip1.0 |

指标定义：

- `image`：每张图先算指标，再对 654 张图平均；
- `pixel`：所有有效像素累计；本表全部为 image；
- best checkpoint：验证集 image RMSE 最小的 epoch；
- mean±std：seed 0/1/2 的样本标准差（`n-1`）。

---

## 12. 排除记录（不要用于报告）

| 目录/run | 原因 |
|---|---|
| `ab_base_sd0_1` | seed 0 同配置重跑，不是 seed 1 |
| `ab_base_sd0_2` | seed 0 同配置重跑，不是 seed 2 |
| `baseline_1` | 与 `ab_base_sd0` 完全重复 |
| `ab_paper20_sd0` / `ab_paper50_sd0` | Lua 对齐前的旧配置（`probabilistic`、no-Lighting、无 Nesterov），不是 P3 |
| `ab_paper200_sd0` / `_1` / `_2` | `status=failed`，无 `metrics.csv`；旧 clip=0 配置 |
| `ab_final_none_sparse_sd0` | 保留在矩阵里作为异常分析；不用于最终方案 |

---

## 13. 数据截止

- 日期：**2026-12-01**
- 当前有效 completed：**48 个 run**
- 已完成：baseline 3 seed、最终方案 3 seed、B+C 3 seed、A+B+C lr=.01 3 seed、
  P3 20/50/200、损失/增强/上采样/无效点/网络单 seed、敏感性。
- 待补：Tier1 10 run、Tier2 2 run、边界实验 E0–E7（见 `BOUNDARY_BLUR_NOTES.md`）。
