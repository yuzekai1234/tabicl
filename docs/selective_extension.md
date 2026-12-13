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
