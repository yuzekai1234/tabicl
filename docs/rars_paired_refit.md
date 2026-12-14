# 在训练内部测量补回入选行的影响

[配对规则与原晋级条件](rars_paired_refit_protocol.md) · [首批判定](rars_unified/paired_class1/manifest.json) · [六次判定](rars_unified/paired_class2/manifest.json) · [只改读出](rars_refit_readout.md) · [回归结果](rars_reg_confirm.md)

**主假设未通过重复。** 让查询写回和输出同时使用新校准，在第一次训练内检验中四项都好。重复时 TabArena 准确率和 AUC 转负。TALENT 准确率的变化量也很小。加入训练行影响的单独特征后，分类精度进一步下降。保留原有写入机制。

## 1 比较与结果

同一表内把未进入 ICL 的 $U$ 分成三份，依次把一份当成假想查询，取其余部分得到的预测 $B$，再补回入选行 $A$ 得到 $C$。每次拟合均排除整个接收组，只有查询校准接收 $C$。支持侧的证据、顺序、每个视图写入的向量都核对一致。paired 在这部分训练内查询上以两次预测均值替代 $B$。原生查询仍使用来自 $U$ 和全体训练集的原有两次测量。所有新臂都保留原来的真实行、类别编码、先验、原有五组测量和 .60 融合。

- full 用 $C$ 做校准，refit 在此基础上查询时也只使用全训练集测量。query_full 保留原校准，只改查询测量。full 在此是校准臂的名字，所有臂的深层都只读四分之一真实行。
- response 在均值之外再提供两次测量的半差，permuted 将校准中的半差在同类内部打乱，保留同样的额外自由度。置换只用于训练内对照。
- 下表是相对原部署的改善。每批 238 表 × 3 次训练内划分，合计行用六次先取表均值。准确率单位为百分点，AUC 只对 TA 二分类，损失为 TA 多分类 Log Loss。所有正值均为有利方向。重复使用相同数据集，不能当成增加了独立表。

| 对照 | TA 准确率 | TA AUC | TA 损失降幅 | TL 准确率 | TL 胜/平/负 |
|---|---:|---:|---:|---:|---:|
| paired 首批 | +.03603 | +.000037 | +.001346 | +.02505 | 85/38/77 |
| paired 后批 | −.06168 | −.000105 | +.001700 | +.01126 | 94/35/71 |
| paired 合计 | −.01283 | −.000034 | +.001523 | +.01816 | 94/27/79 |
| full 合计 | −.03564 | +.000204 | +.001852 | −.03147 | 87/24/89 |
| refit 合计 | −.08533 | −.000960 | +.001138 | −.16364 | 74/29/97 |
| query_full 合计 | −.11238 | −.001334 | −.001229 | −.15056 | 51/24/125 |
| response 合计 | −.12231 | −.001488 | +.000632 | −.07550 | 79/24/97 |
| permuted 合计 | −.29809 | −.003086 | −.002586 | −.26188 | 38/21/141 |

半差的真实行对应优于乱序，但仍输给只用均值。真实差与均值共享两次预测的噪声，打乱后又破坏了这种依赖。这里不能单靠置换结果认定变化量可泛化。

## 2 在同一读出下切换写回

下表用六次合计。新校准指 paired。前两行各自从关闭变为打开写回。其他行都保持一侧不变，只替换另一侧的校准，末行比较的是包含了半差的置换模型与只取均值的方法。

| 对照 | TA 准确率 | TA AUC | TA 损失降幅 | TL 准确率 | TL 胜/平/负 |
|---|---:|---:|---:|---:|---:|
| 原写回净效应 | +.07933 | +.000567 | +.002650 | +.11806 | 112/29/59 |
| 新校准下的写回净效应 | +.03391 | +.000520 | +.002010 | +.08546 | 100/29/71 |
| 不写回时改读出 | +.03259 | +.000013 | +.002163 | +.05075 | 113/27/60 |
| 保留写回只改读出 | +.00935 | −.000021 | +.001479 | +.02884 | 100/36/64 |
| 保留读出只改查询写回 | +.00923 | +.000049 | +.000096 | +.02304 | 76/65/59 |
| 无读出时改写回 | +.01659 | +.000345 | +.000617 | +.03226 | 86/37/77 |
| 置换相对 paired | −.28527 | −.003052 | −.004109 | −.28003 | 37/13/150 |

在 TA 和 TL 上，固定另一端时校准的影响和两端同时变化的影响不相加。例如 TL 有写回只改读出 +.02884 点，原读出只改写入 +.02304 点，一起改只得 +.01816 点。写回的独立贡献从 .11806 降至 .08546 点。两端使用相近分数，变化有部分重叠。后续只改读出的条件在第二批该臂评分前单独记录，不能回头用它代替原判定。

## 3 核对

[首批](rars_unified/paired_class1/summary.csv) · [各批及合计](rars_unified/paired_class2/summary.csv) · [逐表](rars_unified/paired_class2/tables.csv) · [逐次波动](rars_unified/paired_class2/stability.csv) · [额外测量和校准计费](rars_unified/paired_class2/costs.csv)

新增三次浅层拟合只在使用 $C$ 时需要。开发增量表中已用新校准替换原校准，若保留旧写回又改输出，仍要另计第二套查询校准。[测量](../scripts/study_rars_paired_refit.py) · [校准](../scripts/_rars_paired_refit.py) · [交叉开关](../scripts/study_rars_refit_class.py) · [汇总](../scripts/report_rars_paired_refit.py)。在[服务器环境](rars_unified_reproduce.md)和六次训练内原始缓存上按顺序重放。

```sh
bash scripts/run_rars_unified.sh upfc1 4 4 3 study_rars_paired_refit.py --kind class --draws 1 2 3
bash scripts/run_rars_paired_refit.sh qrefit first
python scripts/report_rars_paired_refit.py --out uj_refit
bash scripts/run_rars_unified.sh upfc4 4 4 3 study_rars_paired_refit.py --kind class --draws 4 5 6
bash scripts/run_rars_paired_refit.sh qrefitb repeat
python scripts/report_rars_paired_refit.py --out uj_refit_repeat --repeat
```

第二批 HELENA 的三次测量用时较长，预定的自动等待先结束，待齐备后重启评分和报告，没有删除任务或缩小划分。
