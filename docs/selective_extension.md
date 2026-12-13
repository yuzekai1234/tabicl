# 第二批外部迁移检查

这是在首轮 47 个任务和开发结果已经打开后追加的检查。a295 只读取原始文件和划分，
不运行模型。与 [a286 的七个任务](selective_uci.md)使用不同来源、脚本和运行目录。
这里的“留出”指本轮算法开发期间未查看这些任务的模型分数，不能保证基础模型预训练、
方法作者或其他文献从未接触相同数据。

## 数据与切分

| 数据集 | 支持行 N | 查询行 Q | 输入列 | 类 | 分组 | 原始行 ID 摘要前缀 |
|---|---:|---:|---:|---:|---|---|
| CensusIncomeKDD | 199523 | 99762 | 40 | 2 | 长表 | `1c0ee7b91914` |
| Nomao | 29104 | 5361 | 118 | 2 | 长表 | `9daee1f0590f` |
| UJIIndoorLocFloor | 19937 | 1111 | 520 | 5 | 长表 | `67c77a18e6dd` |
| HTRU2 | 14318 | 3580 | 8 | 2 | 中等表 | `59a63049a8c2` |
| DryBean | 10888 | 2723 | 16 | 7 | 中等表 | `ad30192fbc09` |
| SecondaryMushroom | 48860 | 12209 | 20 | 2 | 合成长表 | `32ee9f628f72` |

- [Census-Income (KDD)](https://archive.ics.uci.edu/dataset/117/censusincomekdd)，
  UCI 2000，[DOI](https://doi.org/10.24432/C5N30T)。保留 data / test 文件边界，
  取收入档位为目标。按说明移除第 25 个字段抽样权重，按行无权计分，不解释为人口加权效果。
- [Nomao](https://archive.ics.uci.edu/dataset/227/nomao)，Candillier 与 Lemaire 2012，
  [DOI](https://doi.org/10.24432/C53G79)。去除第一个标识字段，预测实体是否相同。
  依据压缩包说明将前 29104 个先验标注样本用于支持，余下后续采集样本用于查询。
  这是主动采样分布变化的压力测试，不是常规随机切分。
- [UJIIndoorLoc](https://archive.ics.uci.edu/dataset/310/ujiindoorloc)，Torres-Sospedra 等 2014，
  [DOI](https://doi.org/10.24432/C5MS59)。保留原 training / validation 文件，目标改成楼层。
  只用 WAP001 至 WAP520 信号，保留原缺失信号代码 101。排除楼栋、位置坐标、空间、
  参与者、设备和时间等信息。验证文件作为一次性评估集。
- [HTRU2](https://archive.ics.uci.edu/dataset/372/htru2)，Lyon 2015，
  [DOI](https://doi.org/10.24432/C5DK6R)。使用八维观测识别脉冲星。
- [Dry Bean](https://archive.ics.uci.edu/dataset/602/dry%2Bbean%2Bdataset)，UCI 2020，
  [DOI](https://doi.org/10.24432/C50S4B)。使用 ARFF 版的 16 项形态指标区分七类豆子。
- [Secondary Mushroom](https://archive.ics.uci.edu/dataset/848/secondary%2Bmushroom%2Bdataset)，
  Wagner 等 2021，[DOI](https://doi.org/10.24432/C5FP5Q)。只读取嵌套归档中的
  `secondary_data.csv`，使用其中实际的 61069 行。源主页列出 61068，
  不因该差异删除行。该表由模拟生成，单列报告，始终排除出真实表汇总。

以上原始档案来自 UCI Machine Learning Repository，许可证均为
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本仓库只保存提取、校验与评测代码，
不分发原始样本。所有标签去首尾空白与末尾句点，使用统一列名。原始支持数、
查询数和特征数在学习任何变换前核验。前三个来源保留原文件或人群边界，即使两部分出现
相同特征也不改变划分。后三个来源按完整输入向量的哈希分组，校验哈希基数等于
不同向量数，固定 `GroupShuffleSplit(test_size=.2, random_state=20261213)`，
同一向量的所有标签一起留在一侧。分组不使用标签，划分后检查两侧类别完整。

## 重现数据准备

在仓库根目录从 Windows 运行 [下载脚本](../scripts/fetch_selective_extension.ps1)，
只会向被忽略的 `_tmp_scripts/rars_external/` 写入缺失的六个归档并核验 SHA-256。
用 scp 将列出的六个归档放在 A800 部署副本中同名相对目录。激活 tabicl，进入部署根目录，
在服务器运行以下命令。脚本拒绝覆盖旧结果。复现时选用没有结果目录的新部署副本。

```sh
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
python -m pytest tests/test_selective_extension.py -q
python scripts/_selective_extension.py --manifest extension_295
```

[数据读取](../scripts/_selective_extension.py)记录脚本、归档和行 ID 的摘要。
预测进程再次读取并核验归档和原始行边界。读取结果只写清单及表级统计。

## a303 冻结的评测方案

冻结前已打开首轮 47 任务结果及部分事后单种子分析，特别是 a259、a261、a267、
a271、a275、a276 与 a281，还看过 a294 在开发长表的结果。已核验上述六个任务的
元数据。a286 的七个任务和 47 任务追加复测已经启动，只监控过进入哪张表、条数、
内存和异常，尚未查看分数。a303 冻结后不依据评测结果替换主要候选或更改切分。
a303 在 47 张已打开表的重复均写为事后对照，不用作再次留出。

### 主假设

以相同精度优化全量 `full` 为主参照。主候选 **barepairvariance25** 保持一张表、
一个上下文和 25% 真实深层行。利用 a219 的共享检索库，取消额外输入列组。仅按 U 内
逐列留一 log loss 增益选最多 6 列。再加这些列的单列、精确列对，一共不超过 21 个
计数通道。每组按 16 个先验样本平滑，未命中的组不投票。按同一受保护的两半折
拟合读出。把隐藏写入的增益设为原值的 g 倍，g 是支持折预测概率方差与相同先验下
类别指示变量总方差的比值。原始输出和浅层读出按 75/25 混合。不加第二个 ICL 上下文。

依据是两条独立的事后线索。a261 加精确列对同时改善两个首轮长表组的单种子平均 AUC。
a259 用 g 代替其平方根在弱信号表大幅降低写回量。两者结合能否保持收益、能否在真实表
抵偿开销，都还需验证。

1. 首要终点是三张真实长表分别及其等权平均的 ROC-AUC 差、log loss 差、首次预测
   端到端加速。报告最差、去掉最佳的均值、逐种子尾部。两个中等表检查成本交界和
   另一个迁移区间，另列合成表。没有足够表数作显著性或非劣性推断。不要把单点
   接近预期的 0.1 至 0.2 个 AUC 百分点理解为达标。
2. 同 K、同折、同预处理和同一有序行 ID，对照 `subset25` 直接截断、
   `barepairlate25` 仅输出、`barepairinput25` 仅写回与先验修正、
   `barepairresolve25` 按 √g 写入、`barevariance25` 移除列对字典。
   `bareresolution25` 是 a286 主候选。`fullpair` 在相同浅层输出条件下恢复全部深层行，
   可以估算深层行减少和隐藏写回的联合代价。官方 `stock` 单列，不代替主参照。
3. 有界候选路径 `combovariance25` 是预先指定的备选。只查 U，用全表秩窗口、精确列对、
   类别矩、浅层树，以及四段 32 键的多维秩地址和有界重排。以 `combolate25`、
   `fullcombo` 和去掉树或向量重排的各版本对照。另测加类别矩、动态交互键。
   不根据多个对照事后选择一个作为主结果。50% 预算另列，
   两个增强全量参照的浅层划分固定为 25%，不用于 50% 的同字典推断。
4. 沿用 [a286 的时间、状态计数、同耗时规则和统计约定](selective_uci.md)。
   预处理种子 42，支持种子 17、71、209。第一个种子每点预热及审计一次，
   交错计时三次，其他两个种子各计一次精度。每个划分共 32 × 4 + 21 × 2 = 170
   条测量。六个新任务 1020 条，另行 47 任务 71 个划分 12070 条。
   同耗时按种子 17、实测最接近且时长比不超过 1.1 比较，同时报告不超时的最高预算。
   分母包含无法匹配的任务，覆盖不全时标示样本数。完整表按套件独立聚合。
   每个划分只运行一张 GPU，不同任务可以换空闲设备。脚本、实际分配、原始记录
   和中止原因各自保存。

### 运行入口

执行前先在合成同宽输入上跑 a297，核验新增的访问逻辑。以下命令在 A800 的 tabicl
环境执行。运行名用于复现协议，已存在的结果目录不得复用。工作进程以
[measure_selective_interactions.py](../scripts/measure_selective_interactions.py) 为入口。

```sh
bash scripts/run_selective_extension.sh a303_new uci 4 execute
python scripts/measure_selective_interactions.py --name a303_new --summary external_303
python scripts/measure_selective_interactions.py --name a303_new --audit --out access_303
python scripts/measure_selective_interactions.py --name a303_new --tail --out tail_303
bash scripts/run_selective_extension.sh a303_again followup 1,3,5 execute
python scripts/measure_selective_interactions.py --name a303_again --summary followup_303
python scripts/measure_selective_interactions.py --name a303_again --audit --out access_303_followup \
    --traces a244_trace a259_signal a261_keys a264_moments a294_paths a296_curve a300_keys
python scripts/measure_selective_interactions.py --name a303_again --tail --out tail_303_followup
```

## 来源核查补记

2026-12-13 03:05 UTC，在 a303 已经运行、尚未查看该组分数时，发现两个中等表和 TALENT 的
记录数及描述一致。[a320](../scripts/audit_selective_sources.py) 把 UCI 全部样本与
TALENT 的 train、val、test 合并后逐行比较，无需任何标签或模型输出。

- HTRU2 与 htru 的 17,898 条记录在 float32、有序列、按行多重集计数下完全相同。
  本次查询与旧测试的重叠行数为 697 / 3,580。
- Dry Bean 与 dry_bean_dataset 在 float32 按列顺序精确匹配 987 / 13,611 行。
  对 float32 值转为双精度、四舍五入到小数三位并在行内排序后，能按多重集匹配
  13,608 / 13,611 行，其中两批测试间匹配 555 / 2,723。近似匹配不证明原文件逐字节相同。

这两项只算**同源重切分**。保留原登记、原始记录和全部中等表结果。原脚本生成的
`strict_source` 标识未检查这两个别名，不能用它声称这两张表有来源独立性。后续核算明确
排除两项的来源独立资格。三张主分析长表及另列的合成任务不受此项修正影响。

另据研究目标调整，原计划中在已经打开的 47 张表上重复计时的 a303_again 未启动。
由固定三档 K、同折同种子上的 FLOPs 与精度账单代替。已在运行的六表 a303_new 保留全部
预先设定的候选、预算和计分。既有计时仅作附录。
