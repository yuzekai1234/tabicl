# 回归样条核没有通过 20 表验证

[筛选结果](rars_spline_kernel.md) · [验证约定](rars_spline_check_protocol.md) · [总表和矩阵费用](rars_unified/spline_check/summary.csv) · [逐表](rars_unified/spline_check/tables.csv) · [配对](rars_unified/spline_check/paired.csv) · [稳定性](rars_unified/spline_check/stability.csv) · [输入签名](rars_unified/spline_check/receipts.csv) · [判定](rars_unified/spline_check/manifest.json)

**不晋级，不顺延尝试其他候选。** 主效应与二阶交互合用的 mixed 是唯一进入核对的回归配置。在开发表上实际部署的相对 RMSE 降幅为单视图 .16591%、多视图 .16488%，但核对表的两个方向都反转。20 张 TALENT 验证表均已完成三次抽样和两套视图。核验 120 份签名、1,960 条新分数。相同划分内保持有序支持行、编码、种子、冻结模型和视图一致。使用同一浅层读数开关写入时固定无写入的权重。

| 比较 | 逐表平均 RMSE 降幅 % | 95% 区间 % | 胜/平/负 | 平均 R² 变化 |
|---|---:|---:|---:|---:|
| 单视图实际部署相对原版 | −.05392 | [−.13854, .00687] | 5/4/11 | −.000268 |
| 多视图实际部署相对原版 | −.05145 | [−.13551, .00584] | 7/4/9 | −.000256 |
| 单视图，同一新读出只开写回 | +2.23125 | [.27901, 5.50540] | 16/0/4 | +.026563 |
| 多视图，同一新读出只开写回 | +2.35348 | [.26748, 5.72268] | 15/0/5 | +.027310 |

多视图去掉最有利表后，完整替换的降幅为 −.06270%，去掉最不利表仍为 −.01642%。最明显的退步在 space_ga。原联合配方的同融合写回增益为 2.36305%。新读取器的独立写回仍有益，并不足以支持替换既有读取器。观察到的 60 个查询读出权重中 34 个为零，平均 .06463，新增测量并非总被校准器采用。

| 验证集 | 原版 RMSE/Full 中位数 | 新版中位数 | 原版矩阵节省 | 新版矩阵节省 |
|---|---:|---:|---:|---:|
| 单视图 | 1.00298 | 1.00315 | 85.377% | 85.189% |
| 多视图 | 1.00025 | 1.00087 | 85.068% | 85.057% |

这里只能评价 20 表核对集。未据此修改回归主表。生成与审计分别使用 [study_rars_spline_check.py](../scripts/study_rars_spline_check.py) 和 [report_rars_spline_check.py](../scripts/report_rars_spline_check.py) 的 `--panel check`，归档 uj_spline_check。
