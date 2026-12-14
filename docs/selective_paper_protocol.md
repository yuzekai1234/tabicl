# 四种冻结分类方法的对比协议

[主实验](Read%20all%2CReason%20selectively.md) · [逐表数据](selective_paper_tables.csv) · [分组汇总](selective_paper_summary.csv)

## 数据与对照方法

沿用 [TabICLv2 论文及附录 J、K](https://arxiv.org/html/2602.11139v1) 的分类任务和主指标。所有分数和计算量均来自本次 A800 实验。各方法使用同一个 `tabicl-classifier-v2-20260212.ckpt`、同一种 `codes` 预处理和 `first` 混合精度配置，单视图、无跨批缓存。没有重训或微调基础模型。由于集成数量、参评方法和类别编码不同，绝对成绩和排名仅在本次实验内比较。

- **TabArena。** 读取基准目录的 `splits/tabarena_clf.csv` 和每张表的官方划分文件。按数据中的实际类别数统计，30 张二分类、8 张多分类，与 [Localized 表 2](https://arxiv.org/pdf/2608.16429#page=3) 的分类数量一致。每表使用 r0 至 r9，每轮 f0 至 f2，共 1,140 个划分。每折保留全部测试行。
- **TALENT。** 使用 [TALENT 仓库](https://github.com/LAMDA-Tabular/TALENT) 发布的 [dataset-250115.zip](https://drive.google.com/drive/folders/1j1zt3zQIo8dO6vkO-K-WE6pSrl71bf0z?usp=drive_link)，SHA-256 为 `4c8481107153593eb98ef5bb677b00dedfa04cd4c31441babf696a8d100f207c`。按包内任务类型选取 120 张二分类、80 张多分类。使用 train 拟合，在 test 上评分。没有合并 val 或用它调参，本方法的来源选择只在 train 内部完成。
- **全量 TabICLv2。** 全部训练行和查询行经过列、行编码与完整 ICL。
- **直接截断（25%）。** 与本方法使用同一组分层抽样的训练行，顺序也相同。直接用 TabICLv2 在这些行上做上下文学习，关闭浅层提取、残差注入、先验校正和输出融合。计入抽样和基于入选行的主干推理。
- **本方法。** 使用 `sparse_resolution`，按类别分层选择 $K=\lceil N/4\rceil$ 行，深层主干只处理这组训练行和全部查询行。浅层提取器可使用完整训练表。采样种子 17、71、209 与表名、划分共同确定抽样。分别打分、分别计费后取平均，不做预测集成。
- **Localized PT。** 按 [Localized TabICLv2 第 3 节](https://arxiv.org/pdf/2608.16429#page=2) 实现冻结版本。整表共享列编码和行编码。对每个查询，用加入标签前的行表示做余弦检索，再把最相似的 32 个带标签训练行和该查询交给 ICL。相同邻居出现在多个查询中时，各自的深层交互均计入成本。没有使用该论文的微调版或其 80/20 划分。

### 超过 10 类的 12 张 TALENT 表

四种方法都使用本次实验的同一套扩展，方便把原生分类头和补偿模块用于这些表。将训练集的 $C$ 个类别用固定种子 42 随机编号，以 $b=\lceil\sqrt C\rceil$ 为基数，将每个编号拆成商和余数。对两位分别预测，乘积在有效类别中归一化。直接截断和本方法在两次推理中均沿用按原类别抽出的同一组行。两次推理的矩阵运算均计入总数。此结果不能代表原版多类别接口的性能。

| TALENT 分类范围 | 全量准确率 | 直接截断准确率 | 本方法准确率 | Localized PT 准确率 | 直接截断总 FLOPs 降幅 | 本方法总 FLOPs 降幅 | Localized 总 FLOPs 降幅 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原生分类头（188 张） | 85.271% | 81.616% | 84.381% | 80.619% | 86.65% | 86.52% | 52.27% |
| 两位编码（12 张） | 69.988% | 55.102% | 62.456% | 60.637% | 87.78% | 87.65% | 69.52% |

## 计分与计算量

先对同一划分的采样种子取平均，再对同一张表的划分取平均，最后在每个套件内对数据集等权平均。套件之间可能包含同源数据。长表按平均训练行数 $N\ge 16{,}384$ 区分。

- TabArena 二分类误差为 $1-\mathrm{AUC}$，多分类误差为 Log Loss。TALENT 分类误差为 $1-\mathrm{Accuracy}$。逐表文件还给出辅助指标，多分类 AUC 使用宏平均 OvR。
- 对每张表，令 $e_*$ 为四种方法中最小的误差。某方法的 Improvability 为 $100(1-e_*/e)$，当 $e=0$ 时记为 0。按误差升序排名，并列取平均名次。逐表求出上述两项后再平均。胜、平、负按主指标和全量比较。
- 以完整测试集的一次无缓存预测为单位，1 次乘加计 2 FLOPs。按矩阵形状统计神经网络各阶段和浅层矩阵运算。Localized 检索的矩阵乘法计 $2NQD$，其中 $D$ 为行表示宽度。每层注意力中，全量、两种 25% 方法和 Localized 的样本配对数分别为 $(N+Q)N$、$(K+Q)K$ 和 $Q(32+1)32$。线性投影、前馈网络和解码器另计。未计入线性方程求解、归一化等标量操作、排序、树路由、访存与数据搬运。
- 令 $F_i$ 为全量在第 $i$ 张表上的平均 FLOPs，$M_i$ 为对应方法的平均 FLOPs。逐表平均降幅为 $100\,\mathrm{mean}_i(1-M_i/F_i)$，总降幅为 $100(1-\sum_i M_i/\sum_i F_i)$。负值表示计算量增加。

## 复现与核对

在 A800 的项目部署目录激活 `tabicl` 环境。以下为单卡顺序命令，每次复现使用新的输出名。多卡时将 `--shards` 设为进程数，各进程使用不同的 `--shard` 编号和 GPU。

```bash
source /home/yzk/miniconda3/etc/profile.d/conda.sh
conda activate tabicl
cd /data/yzk/tabicl/_tmp_scripts/rars_main_76eb57f
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python scripts/compare_selective_paper.py --out arena_repeat --shard 0 --shards 1 --arena-only
python scripts/compare_selective_paper.py --out talent_repeat --shard 0 --shards 1 \
    --talent-root /data/yzk/tabicl/_tmp_scripts/paper250115/talent/data
python scripts/report_selective_paper.py --arena arena_repeat --talent talent_repeat --out report_repeat
```

本次从 `results/selective/paper_clf341` 只读取 TabArena，舍弃其中旧版 TALENT 的预跑记录。新版 TALENT 的原始三组结果来自 `paper_clf342`。用 `--subset-only` 补跑的 TabArena 和 TALENT 直接截断结果分别存于 `paper_clf344`、`paper_clf345`。汇总时通过 `--subset-arena paper_clf344 --subset-talent paper_clf345` 合并对照，按测试划分和采样种子核对入选行顺序的 SHA-256 及主干矩阵 FLOPs。[四种方法的逐划分数据](../results/selective/paper_clf346/selective_paper_splits.csv)保存在本地结果目录。上面的复现命令默认一次跑齐四种方法。

[评测脚本](../scripts/compare_selective_paper.py)检查深层注意力形状。[汇总脚本](../scripts/report_selective_paper.py)检查划分是否完整、是否重复、类别数分布、样本预算、种子和指标有效性。TabArena 与早期实验重叠的 12 张表在第一轮三折上的本方法 AUC 和矩阵 FLOPs 与[旧记录](selective_review_tables.csv)中的 `334_again / sparse_resolution` 一致，差异在浮点舍入范围内。
