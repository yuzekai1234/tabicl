# 固定深层行预算的复现与计量

[返回中文检阅首页](selective_review.md) · [逐表分数](selective_review_tables.csv) · [逐表开销](selective_review_flops.csv) · [23 组实验清单](selective_review_proofs.csv)

## 怎样核对一项结果

以 25% 的 Connect4 为例。在两份逐表 CSV 中同时筛选 `run=334_transfer`、`dataset=Connect4`、`divisor=4`、`arm=sparse_resolution`。`auc` 和 `ref_auc` 为绝对值。`d_auc` 是两者之差乘 100，正值表示改善。`subset_auc` 则是本行方案减同 ID 截断的百分点差。若要核对完整消融，保持前三个条件，改看 `subset`、`count`、`sparse_late`、`sparse_resolution_input` 和 `sparse_full`。不要把八种子四阶实验的分数代入这条三种子记录。

| 检阅内容 | 运行编号和条件 |
|---|---|
| 三档基线 | `324_again` 对应 TabArena 和 TALENT，`324_uci` 对应首批 UCI，`324_extend` 对应追加集。选 `union_resolution`，分母 8、4、2 分别为 12.5%、25%、50% |
| 推荐主表 | `334_again`、`334_transfer`、`334_shift`、`336_calendar`，取 `sparse_resolution`、`long`、分母 4。追加真实表选 `suite=extension`，合成的 SecondaryMushroom 单列 |
| FOREX 分析 | 早期五表用 `331_gate`、`331_ablations` 和五种子的 `334_forex`。新货币对只用 `336_calendar`。同一来源的时间留出标为 `strict_source=False` |
| 结构分析 | `poker3` 合并 `324_relation` 和 `324_orbits` 的不重叠种子。`connect8` 同理合并 `333_connections` 和 `333_repeat`。`333_budget` 用于四阶方案其他保留率。合并前核对同一划分、种子集合和支持行摘要 |
| 强全量对照与输出权重 | `337_frontier` 对应 Connect4，`337_forex`、`337_dev` 和 `337_shift` 为其他诊断。[曲线](selective_review_curves.csv)中按 `path` 和 `mix` 区分写回位置以及概率或 logit 混合。13 个权重都是事后分析 |
| 早期独立结果 | [a244 报告](selective_transfer_results.md)与[两批原始 UCI 候选](selective_review_locked.csv)。其中毫秒数字仅作其原版实现的补充资料 |

[摘要](selective_review_summary.csv)按 `run, suite, band, divisor, arm` 分组，[逐表文件](selective_review_tables.csv)再加 `dataset`。维度和工作量是逐次计算后再平均，非整数的行数来自不同划分。`n` 是支持数，`q` 是查询数，`d` 和 `columns` 分别为原始和预处理后列数，`c` 为类别数，`slots` 和 `actual_k` 为实际深层支持数及其占比。完整对照的 `slots=N`，其 `divisor` 仍标识构造同一证据时的预算。

- 主指标为 ROC-AUC。二分类用正类概率，多分类按一对其余宏平均。`d_logloss` 是相对全量的原始 log loss 差，负值较好。`stratified_*`、`subset_*`、`count_*`、`late_*`、`input_*`、`enhanced_*`、`union_*` 是候选减相应配对参照。`shallow_auc` 为浅层独立绝对分数。空白表示无对应比较。
- 先对同一划分的种子平均，再对划分平均，最后等权平均表。长表以该划分 N ≥ 16,384 为界。主种子为 17、71、209，八种子额外加入 312、873、1367、2671、9763。胜数按未舍入的逐表差值严格大于零计。首页 95% 区间取原运行 `summary.csv` 的按表有放回抽样分位数，20,000 次，初始随机种子 20261213。同源任务间的相关性限制了区间的解释。
- 每个划分的全量前向只运行一次。固定 K 对照共用 `row_key`、`trial` 和 `partition`。[重点任务的抽样记录](selective_review_draws.csv)中 `assigned` 是实际支持行 ID 摘要，`partition` 是同 ID 截断摘要。普通分层和恢复全量允许与它不同。没有把不同种子的预测集成。

## 从行记忆到表示写回

1. [支持集抽样](../scripts/_selective_flop_context.py)采用 `K=ceil(N/divisor)`。`stratified` 从全支持集分层抽样。`subset` 先预留至多 4,096 行，再分层抽样，按可用样本数限制每类下限为 `min(2048, K//C)`，总 K 不变。预留行仍属于未选集合 U。两臂之间的差异包括候选池和类别下限，不宜全部归因于检索。
2. [结构读出](../scripts/study_selective_polynomial.py)组合[等基数列重数](../scripts/_selective_orbits.py)和[频繁组合](../scripts/_selective_itemsets.py)。后者最多使用 65,536 个 U 样本，单项至多 224 个，二到四阶上限为 2,048、3,072、2,048，频次至少 12。正则化多项逻辑回归保留第 12、36、84 步的读出。读全表不意味着每个子模块都在全部行上拟合。
3. [折外选源](../scripts/_selective_screen.py)把 K 分成两半。为一半生成证据时，在另一半内交换两次拟合和验证角色，用加权配对 log loss 比较全局、全局加树、全局加局部、全部四种组合。顺序选择与最优相差不超过一倍配对标准误的第一项。查询共用两折汇总后的一种选择。该规则选择浅层信息来源，不能保证写回一定有益。
4. 记 H 为原生行表示，Z 为浅层 logits，下标 c 表示减去拟合样本均值。[正则化映射](../src/tabicl/_model/_anchor_posterior.py)先拟合 `W=(HcᵀHc+λI)⁻¹HcᵀZc` 和 `B=(WᵀW+ρI)⁻¹Wᵀ`。正则项按各自 Gram 矩阵对角均值缩放并设数值下限。只写回线性读出尚未解释的分量 `ΔH=0.5√r (Zc−HcW)B`。令 `p=softmax(Z)`，`r=E‖p−p̄‖²/(1−‖p̄‖²)`，分母设下限，结果裁至 [0,1]。这是[概率离散度](../scripts/_selective_signal.py)，不直接估计准确率。支持两半各拟合一次，查询用全部 K 再拟合一次。屏蔽接收折标签的声明限于浅层路径。原生目标感知列编码仍使用 K 标签。
5. `*_resolution_input` 只写回并校正先验，`*_late` 只校正先验并在输出融合，`*_resolution` 两者兼用。固定输出为校正后的深层 logits 乘 0.75 加浅层 logits 乘 0.25。全量不做抽样先验修正。**通常 `*_full` 是 N 行只加相同浅层输出。** 唯独 [a337](../scripts/study_selective_frontier.py) 将 K 上下文产生的同一份 ΔH 加回全量视图中 K 和 Q 的对应位置，U 不写回。它的 `original_` 曲线才是 N 行只加输出。该额外诊断的分项表记录 N 行主干和写回等操作，生成 ΔH 时复用 K 上下文的编码不能视作独立部署的免费步骤。

## 计算量口径

**1 MAC = 2 FLOPs。** 目标是比较同一批查询下各方案可核对的矩阵计算。取批数 b、目标长度 t、键值长度 s、宽度 d、前馈隐藏宽度 h。每块 Q 和输出投影各为 `2btd²`，K/V 投影合计 `4bsd²`，QKᵀ 和 AV 各为 `2btsd`，两层前馈合计 `4btdh`。另计实际调用的注意力缩放网络、输入线性层和标签编码。[模型形状](../scripts/_selective_neural_flops.py)同时读取权重维度并记录线性层和 SDPA 实参，[账单复核](../scripts/_selective_flop_audit.py)从序列化形状重算。

| 部分 | 单视图中的实际形状 |
|---|---|
| TF_col | 令 T=K+Q，g 为预处理及分组后的列数。宽 128，3 块，每列先由 128 个诱导向量读 K，再由 T 行读 128 个向量 |
| TF_row | 宽 128，每行有 g+4 个位置。前两块更新全部位置，第三块只更新 4 个 CLS |
| ICL | 宽 512，前馈 1,024。12 层每层 T 个目标读 K 个支持。支持状态累计 12K，查询状态 12Q，支持对 12K²，查询对 12KQ。无额外深层摘要 |
| 解码 | 实际先对 T 行解码再取查询，因此计入全部 T。原全量参照在上述各项中用 N 代替 K |

[逐表分项](selective_review_flops.csv)的 `neural=tf_col+tf_row+tf_icl+decoder`。`covered=neural+aux_matmul`，分母 `ref_covered` 为同切分优化全量的主干矩阵计算。先算每次比值再平均。`pairs_ratio=K(K+Q)/[N(N+Q)]` 只描述 ICL 注意力对。单用 K²/N² 忽略了查询及其他计算。

- [浅层计量](../scripts/_selective_shallow_flops.py)记录支持侧 `select, prepare, metric, index, tree, support, calibrate, write` 与查询侧 `query, project, output`。前者的矩阵计算和为 `aux_support`，后者为 `aux_query`。二者均计入该批，不假设跨批摊销。实际的倒排检索填充、重复计算和被追踪的 CUDA 图重放计入。实验中共享的结果按各条预测路径分别计费。
- `plus_solve` 再加线性求解估计，一般 p 阶、m 个右端近似 `2p³/3+2p²m`。`plus_aux_scalar` 再加可追踪的部分浅层标量运算。`ivf_unpacked_low/high` 只表示去除显式检索填充及尾段不确定性后的估算范围。它们不构成完整运算量上下界。
- 排序、查找、去重、树路由、直方图、特殊函数和搬运等另给条目或访问数。预处理、哈希、神经网络偏置加法、归一化、激活、旋转位置编码、softmax、内核补齐和显存流量未完整折算。`select_matmul=0` 也可能发生非矩阵工作。不能从表中的百分比直接推断延迟或硬件吞吐。

**实例**　Connect4 推荐版 N=54,045，K=13,512，Q=13,512。以 10¹² 次浮点运算为单位，列、行、ICL、解码分别约 1.12142、0.81557、10.20667、0.02889。ICL 内两项注意力乘法各约 4.48694。浅层支持和查询另计 0.39435、0.02257。合计 12.58947，对全量 98.30902 为 12.81%。另有约 0.00028 的求解估计、0.00382 的已计标量，以及 17,294,592 次树路由和 67,108,864 次直方图访问。

## 复现入口

起点为 `main@76eb57f`，研究分支为 `codex/read-all-reason-selectively`。推荐版的冻结点见 [FOREX 预登记](selective_forex_plan.md)。官方分类权重 `tabicl-classifier-v2-20260212.ckpt` 的 SHA-256 为 `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0`。运行环境为 A800-80G-8、PyTorch 2.13.0+cu129。所有当前评测使用单视图、仅支持集拟合的 `codes` 预处理和 `first` 混合精度配置，保护首个列块。没有微调主干。

只在本地仓库编辑。用 scp 按相对路径部署变更文件。以下命令列出已有实验的复现方式，本次收尾没有再启动。登录 `ssh A800-80G-8` 后在新 tmux 会话中执行，按可用 GPU 调整 `--devices`，每次更换未占用的实验名和汇总名。

```bash
source /home/yzk/miniconda3/etc/profile.d/conda.sh
conda activate tabicl
cd /data/yzk/tabicl/_tmp_scripts/rars_main_76eb57f
export PYTHONPATH="$PWD/src:$PWD" PYTHONHASHSEED=0
export TABICL_CHECKPOINT_DIR=/data/yzk/tableicl/checkpoints/official
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
```

已有清单 `a53_catalog`、`uci_260`、`extension_295` 与 `calendar_336` 分别参见[首轮计划](selective_transfer_plan.md)、[UCI](selective_uci.md)、[追加集](selective_extension.md)及[时间切分](selective_forex_plan.md)。全新部署时先在本地用[下载脚本](../scripts/fetch_selective_forex.ps1)取得 27 个 ARFF 文件，按 `_tmp_scripts/rars_forex/dataset_*.arff` 原相对路径逐个上传。在没有该清单的 A800 目录执行 `python scripts/_selective_chronology.py --name calendar_336` 核对哈希并建表。每表 35,059 条支持，截止 2017-08-07 17 时，隔一条记录。查询从同日 19 时至 2018-12-31 23 时，共 8,765 条。时间戳不入模。

**推荐版与三档基线**　分别对应 `334_again` 与 `324_again`。先确认每条运行的退出码为零再汇总。去掉 `--execute` 只生成任务计划。

```bash
python scripts/study_selective_screen.py --name review_demo_a --collection followup --devices 0 1 \
    --profiles 4 --seeds 17 71 209 --kinds union both sparse shared --rules resolution guard --execute
python scripts/report_selective_flops.py --name review_demo_a --summary flops_review_demo_a

python scripts/study_selective_flops.py --name review_demo_b --collection followup --devices 0 1 \
    --profiles 4 8 2 --seeds 17 71 209 --kinds base pair union --rules resolution variance --execute
python scripts/report_selective_flops.py --name review_demo_b --summary flops_review_demo_b
```

**时间留出**　专用入口同时负责运行和汇总，禁止筛选子表。

```bash
python scripts/study_selective_chronology.py --name review_demo_time --collection forex_time --devices 0 1 \
    --profiles 4 --seeds 17 71 209 --kinds union both sparse --rules resolution --execute
python scripts/study_selective_chronology.py --name review_demo_time --summary flops_review_demo_time
```

其他分组见[运行清单](selective_review_proofs.csv)。按每行 `script` 使用 `scripts/` 下的入口，依次传 `--collection`、`--profiles`、`--seeds`、`--kinds`、`--rules` 及非空时的 `--names`，另设新 `--name`、`--devices` 和 `--execute`。原始名为 `a` 加 `run`，汇总名为 `flops_` 加 `run`。以各次 `proof.json` 内实际代码哈希为准，后续分支变动可能与原部署快照有别。

## 原始文件与校验

A800 记录根目录为 `/data/yzk/tabicl`。原始行和逐层 trace 位于 `results/selective/a<run>/bill_*.jsonl`，退出码与日志位于 `logs/selective/a<run>/`。[运行汇总](../scripts/report_selective_flops.py)在 `results/selective/flops_<run>/` 生成 `proof.json`、`full.csv`、`draws.csv`、`tables.csv` 和 `summary.csv`。已收回的文件保存在本地忽略目录，Git 中仅存精简的七份 CSV，不分发原始数据和权重。

若保有清单中的 23 个原名实验以及 `external_286`、`external_303` 的早期逐表结果，可在 A800 上按下式重新导出。此脚本按原始运行名读取，示例中新命名的少数组别不能直接代替。已有导出目录为 `results/selective/review_339`。

```bash
CUDA_VISIBLE_DEVICES='' python scripts/export_selective_review.py --out review_copy_x
```

[导出程序](../scripts/export_selective_review.py)检查权重、原始文件集合与 SHA-256、配对 ID、指标差值、12 层状态和计算量加总，并核对曲线在固定 logit 权重 25% 时复现主分数。23 组共 31,198 条原始预测记录。导出的逐表分数与分项计算各 2,977 行，包含不同版本及消融，不能当成 2,977 张独立表。本地另核对了 23 组 `proof.json`、`tables.csv` 和 `draws.csv` 的全部 69 个 SHA-256。
