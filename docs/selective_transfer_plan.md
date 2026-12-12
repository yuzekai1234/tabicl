# Read All, Reason Selectively · 独立检验方案

本文件在启动任何 a226 独立表预测前锁定。代码版本为 `3dcc416`，部署目录为
`/data/yzk/tabicl/_tmp_scripts/rars_main_76eb57f`。预测和计时在 A800 上进行。
任务清单来自 a53_catalog 及 [既有的独立数据规则](selective_protocol.md#独立迁移测试的数据边界)。
此前只读过目录元数据、表头和训练标签类别数。所有方法选择使用合成任务、val 和 longdev。
“独立”仅指本次选型，与上游模型使用过什么数据无关。

## 主要问题与结论范围

1. **固定四分之一的真实支持行，能否在长表获得端到端加速并保留全量质量？**
   主比较为同输入、同编码精度的优化全量单视图，另列官方单视图。普通分层截断和删除影响
   选行既有相同槽位对照，也有根据耗时匹配的一组截断。每个任务都展示结果，不能只报平局或胜表。
2. **未选行是否通过 ICL 之前的写回贡献额外信息？** 优先对照在同一个 K、相同列组与
   末端混合下只关闭写回的 late。另比较只打乱未选标签、只打乱写入位置、仅支持侧、仅查询侧、
   无列组、纯浅层和全量加同一浅层。即使超过原始全量，也不推断超过同等增强的全量。
3. 预先把平均损失 0.1–0.2 个 AUC 百分点作为参考量级。报告各任务损失超过 0.1、0.2、
   0.5 和 1 点的数量，慢于全量的数量，以及既更快又没有损失超过 0.2 点的数量。
   这些描述不构成非劣性检验。用户认为下降 0.5 点已经很差。另列最差任务、分布中位数、
   去掉提升最多一张及两张后的均值、种子波动、log loss 与低频类别结果。

## 冻结的模型、预算及数据

- 权重 `tabicl-classifier-v2-20260212.ckpt`。主方法由
  [AnchorClassifier.from_budget](../src/tabicl/selective/_anchor_classifier.py)
  构造，计时代号 `a1_sample_codespaired_4096_first/1/f25`。一份神经上下文，
  每层有 K=ceil(N/4) 个原始支持行和 Q 个查询。无额外探针、神经摘要 token 或第二次深层推理。
  K=ceil(N/8) 和 ceil(N/2) 为次要预算，绝对行数实验独立列出。任何分区路线仅作历史对照。
- 类别分层并在可用行内确保类别下限，最多 2048 且不超过 floor(K/C)。先预留
  min(4096, floor((N−K)/3)) 个随机位置不参加选行，然后将它们全部归还给未选行集合 U。
  主方案的行选择不依赖查询。动态检索负责按当前表、活跃行和查询取回证据。
- 只在 U 上拟合的部分包括秩窗口和重复行列组、原值及秩特征上的 16 步对角距离学习、
  32 棵深度 8 的浅层树。浅层索引存放全 N，交叉拟合两个半折的校准分数。
  活跃行的写回将回归基底也限制在自己所在的半折，查询端用整个 K 的回归基底。
  系数 0.5，深层类别先验校正开启，最终使用 0.75 深层与 0.25 浅层 logits。
  预训练神经权重冻结，逐表浅层拟合计时。a16 的对照另载 `a16_long/step-128.ckpt`。
- 只包含原生 2–10 类任务。长表 N≥16384，TabArena 9 表使用第一个重复的全部 27 折，
  TALENT 23 表使用官方 train 与 test。中表 8193–16383，分别为 3 表 9 折和 12 表。
  四组共 47 个套件内任务、71 个划分。保持原生支持和完整查询，没有行数截断或加验证标签。
  使用固定开发表排除清单。两套件分别等表报告。长表另做已知相关来源的敏感性分析，
  17 个来源内按表平均再按来源等权，包含五张合并成一个来源的 FOREX 表。
- 预处理种子 42。主要精度实验用 17、71、209、312、873，通过
  `eval_clf._seed(dataset, split, trial)` 产生每个划分的样本种子。
  逐层检查每次执行的真实支持状态、摘要和查询数。每个 K 下的同掩码对照必须满足有序行号
  SHA-256 相同。每条支持行访问按实际调用计数，跨视图及重复调用不去重。
- 预处理采用 codes、列首块 FP32、其余 AMP。优化全量 `t1_codes_first/1/0` 与其一致。
  官方默认单视图记为 `dense/1/0`，保留官方 AMP 处理。四视图另测官方及同列精度的全量。
  所有基准均禁用 FA3。主比较不使用预加载、读写 KV 或可选 Triton 直方图。

## 统计和时间

- ROC-AUC 和 log loss 按 [eval_clf](../scripts/eval_clf.py) 的类别顺序计算。
  AUC 差为 100 × (候选−参照)，多类用 macro OvR。log loss 用自然单位，
  负差表示改进。补充准确率、Brier、15 分箱 ECE、训练占比小于 5% 类别的查询损失。
  一张表只给一票。先同划分配对种子，后平均折，再跨表汇总。种子改变的是支持行的选择，
  不替代新的数据集。区间来自重采样表或来源 20000 次的 2.5% 和 97.5% 分位。
- 计时独立重建估计器，种子 17。预热一次，交错三次取中位数。同一划分、种子及方法网格
  使用同一张卡。首次为 CUDA 同步的 fit 加第一次 predict_proba，计入装载权重、传输、
  预处理、选行、浅层拟合、编码、写入与输出。进程已经启动，磁盘读取数据、导入库和计算
  指标不计。另记相同查询形状的第二次预测。性能比为参照耗时除以候选耗时，先取对数
  再等表求均值并还原。另列等表平均毫秒之比。显存记录首次相对起点的峰值分配增量。
- 同时长对照在同一计时种子与查询上按实测毫秒、完全不使用得分挑选普通分层截断或全量。
  主对照取较长与较短耗时之比不超过 1.10 的最近项，补充不超时且行数最多的一项及相同行数项。
  任一折或种子缺少对照则该表在该项中不匹配，同源分析要求整个来源匹配。
  列出分母与匹配数量。不以候选的五种子均值减去只计时一个种子的截断得分。

## 六组预先确定的运行

[运行脚本](../scripts/run_selective_transfer.sh) 给出完整配置。每组可根据空闲卡改变物理卡号和并发数。
`trace` 为 23 种干预和完整神经单视图。`wall` 为 42 个独立计时点，含删除影响、全局引导、
旧单库和共享投影。`resident` 只复用冻结权重。`views` 比较单、双、四视图，含 4×6.25%、
4×12.5% 和 4×25%。`fixed` 只跑长表，K 为 512、1024、2048、4096 和 8192。
`local` 关闭树，25% 预算及前三个种子。补充结果均不替换主预算。开发集和独立表分开报告。

```sh
# 示例在服务器先按 GPU 可用性分组，执行前各阶段可单独省略 execute 以验证配置
bash scripts/run_selective_transfer.sh a226 trace 0,1,2,3 execute
bash scripts/run_selective_transfer.sh a226 wall 4,5,6,7 execute
bash scripts/run_selective_transfer.sh a226 views 0,1,2,3 execute
bash scripts/run_selective_transfer.sh a226 resident 4,5,6,7 execute
bash scripts/run_selective_transfer.sh a226 fixed 0,1,2,3 execute
bash scripts/run_selective_transfer.sh a226 local 4,5,6,7 execute

python scripts/study_selective_native.py --name a226_trace --summary st226_trace
python scripts/study_selective_native.py --name a226_local --summary st226_local
python scripts/report_selective_transfer.py --native a226_trace --out report_226 \
    --runs a226_wall_long_tabarena a226_wall_long_talent a226_wall_medium_tabarena a226_wall_medium_talent
```

计时和干预在运行期间保留代码哈希与划分指纹，使用报告脚本检查重叠配置。
如果某任务发生显存、输入或指标异常，保留该失败和具体分母，修复工程问题后按原口径单独重跑，
不按结果调整预算、替换样本或另选最好种子。独立成绩不能用于调整此方案的超参数。
新实验如接触过这些分数，需明确标为事后分析，不能宣称对同一批表作第二次盲测。

## 补充机制对照

提交 9d7d88d、fefaf31。以下两组在 a226 执行期间制定，已检查设备负载、形状、
进度和运行状态，尚未读取任何独立预测得分。这两组不改变最初六组，也不产生新的主方法。
按相同的 47 表、71 划分、四分之一支持行、前三个种子执行。预先规定分来源和分套件的
平均配对差与表级分布。比较很多，区间只作描述。若遇工程故障则保持相同预算复测并披露。

- a228_channels 用与主方案完全相同的输入特征、行顺序、末端浅层 logits、神经先验修正。
  仅改变写入向量的来源。比较原先的写回、关闭写回、仅在写入端打乱 U 的标签。
  又从 U 均匀抽取嵌套的 K、2K 行分别重建写入路径，和全部 U 比较。最后在同一地址表
  和相同半折上分别重新估计只用树、只用查找、只用近邻、去掉近邻、去掉排序、去掉等值
  证据的浅层分数。完整重算必须与原分数一致。先检验全写入相对关闭和标签置换的收益，
  再看数量、查找与树各自的增量。不能由置换损失单独推出正确写入优于关闭。
- a229_boost 将 a154 的 XGBoost GPU hist 作为额外监督学习器。全部比较固定深度 6、
  学习率 0.1、最后第 256 轮，同一个预处理视图。在 N 上训练的外部模型只给查询打分，
  比较单独使用、配全量深层、配原始 K、配 K 和额外列组、再配主方案写回。另一个模型
  只在 U 上训练，才可以给 K 和 Q 同时打分。比较相同 U 模型参与输出时开启和关闭写回，
  以及只替换写入、保留主方案原始末端分数。预计若同一写入方法能作用于外部学习器，
  可以分别分析后验预测器本身和写入方式。共用计算的归因运行不提供端到端加速证据。

```sh
RUNNER=study_selective_write_sources GPUS=1 bash scripts/study_selective.sh a228_dev --suites longdev --reader \
    paired --profiles 1/4 --sample_seeds 17 71 209
python scripts/study_selective_write_sources.py --name a228_dev --summary st228_dev
RUNNER=study_selective_boost_write GPUS=1 bash scripts/study_selective.sh a229_dev --suites longdev --reader \
    paired --profiles 1/4 --sample_seeds 17 71 209
python scripts/study_selective_boost_write.py --name a229_dev --summary st229_dev
RUNNER=study_selective_write_sources GPUS=2,3 bash scripts/study_selective.sh a228_channels --suites tabarena \
    talent --reader paired --profiles 1/4 --sample_seeds 17 71 209
python scripts/study_selective_write_sources.py --name a228_channels --summary st228_channels
RUNNER=study_selective_boost_write GPUS=2,3 bash scripts/study_selective.sh a229_boost --suites tabarena \
    talent --reader paired --profiles 1/4 --sample_seeds 17 71 209
python scripts/study_selective_boost_write.py --name a229_boost --summary st229_boost
```

## 实施记录与补充行数规则

原始 a226_trace 在加载 accelerometer 的首个全量对照时触发行注意力的 CUDA 启动错误。
隔离测试显示，A800 当前后端在 65535 个独立批次正常，增加到 65536 即失败。c6c993b 将
超过 65535 的独立批次分块，同步切分非广播掩码。注意力序列、支持和查询的范围均保持完整。
17 项分块测试通过，故障表的原生 97922+30601 行在 5 个配置重跑成功。保留失败记录。
在独立得分汇总之前决定，精度和主计时分别完整重跑为 a230_trace 和 a230_wall，
不选择性拼接两次结果。原 a226_wall 如有可用结果只用于检查计时波动。已排队的 a226_views
使用相同保护；其他辅助组沿用原样本方案。新 worker 单独记录保护模块与封装脚本的 SHA-256。

a234 是从原固定行数计时组读取的补充分析，仍未读取独立得分。主结论仍以 25% 为准。
只使用支持行数 N，比较 min(ceil(N/4),4096)、min(ceil(N/4),8192) 和 max(ceil(N/4),8192)。
全部取自同一网格实测的相应配置，种子 17，单视图、完整查询和三次计时。最后一条只用于
N≥16384 的长表，保留比例不超过一半。不对精度、延迟或表名设开关，明确列出所有固定和
可变 K 的结果。此分析检查固定上限的代价，不能把不同策略的最佳点拼成单一曲线。

## 预先扩展短表的适用边界

在尚未查看独立得分时增加辅助检验 a238。原主结论和深层行预算均不变。
[边界组脚本](../scripts/study_selective_boundary.py) 直接调用相同的计时队列，仍用原先锁定的
标准实现。对支持行数 4097–8192，a53_catalog 有 29 个原生 2–10 类任务、43 个划分。
TALENT 的 thyroid 在冻结目录中带开发关联，只保留记录，排除其全部统计。余下 TabArena 7 表
21 折、TALENT 21 表 21 个划分，同来源口径共 20 个来源。该组预期会遇到明显的浅层拟合固定成本，
用作短表反例检查，不允许从中挑选长表结论。

预算仍为 25% 的真实支持行，另列 12.5%、50%。10 项完整估计器计时，前三个选行种子每个
都一次预热和三次重复，先等种子、等折再等表。另导出种子 17 的同口径副本。主性能比
针对同精度优化全量，另对比官方、优化全量加同一末端增强、无写入、分层截断、同 K
直接截断和仅计数。五种共享分区的有序行哈希必须一致，包括全量增强所用的浅层 K。
该全量参照仍付 N 个深层行。保留 20 000 次重采样区间和最差表。GPU 依队列空闲情况安排。

```sh
python scripts/study_selective_boundary.py --name a238 --devices 2 3
python scripts/study_selective_boundary.py --name a238 --devices 2 3 --execute
python scripts/study_selective_boundary.py --name a238 --summary boundary_238
```

## 对完整 N 行也开放输入增强

补充 a239、a240，在正式独立分数尚未读取时登记。保留冻结的 25% 方法、原始全量、
全量加完全相同的末端分数三种公共对照，另为全量网络开放浅层输入与写回。
使用所有长、中表和前三个种子，开发组单列。下列规则只用于构造更强的全量参照。

1. 按种子与表长把 N 随机分为四个互斥组，和主方案 K 的选行无关。每组行用组外训练
   距离、排序和树。在组内分两半，按主方案交叉校准并采用同折投影。依据主方案重复键
   检测的开关对齐附加列数，各组用自己组外的计数。各个支持行只保留自己所在组的读数，
   恢复原始行序。查询的标准化附加列、表示增量和浅层 logits 各自取四次的均值。
2. 编码全部 N 行并做一次全量深层交互。四组只在 ICL 前构造读数，从未分区执行深层推理。
   每种全量参照都收取 12N 支持更新、12Q 查询更新和 12N(N+Q) 个交互对。
   四次浅层几何拟合合计读取 3N，四组活跃输入与查询读取 N+4Q。复用主方案末端 S 时另需
   精确相同的 K、U 和浅层模型。干预之间共享中间结果，此组不能用于宣称端到端加速。
3. 主对照 fullwrite 固定原有末端 S，仅把交叉拟合增强提供给全部 N 行。
   fullall 把末端改为四组均值，fullmean 仅末端换四组均值。fullplain 不加额外列，
   fullcolumns 不写入表示，fullraw 使用原生解码输出。列出各个对照，避免选最好者。
   同一批输入在主试验和本组两次运行后，a240 对公共三项逐表逐种子检查精度差、
   有序 K 的哈希与工作量。全量组的读数需多份浅层模型，和主方案的计算预算不同。

```sh
RUNNER=study_selective_dense_reader GPUS=2 bash scripts/study_selective.sh a239_dev --suites longdev --reader \
    paired --profiles 1/4 --sample_seeds 17 71 209
python scripts/study_selective_dense_reader.py --name a239_dev --summary st239_dev
python scripts/audit_selective_dense_reader.py --native a220_trace --teacher a239_dev --out audit_240_dev
RUNNER=study_selective_dense_reader GPUS=2 bash scripts/study_selective.sh a239_full --suites tabarena talent \
    --reader paired --profiles 1/4 --sample_seeds 17 71 209
python scripts/study_selective_dense_reader.py --name a239_full --summary st239_full
python scripts/audit_selective_dense_reader.py --native a230_trace --teacher a239_full --out audit_240
```

## 固定长度分组与时间边界

为检查速度是否只来自几张特大表，a242 把已锁定的计时网格按连续的支持行数区间分组。
该补充统计仍在独立成绩汇总前规定，不改变主表，不根据区间修改方法。为统一不同组只取
各套件选行种子 17 的结果，交错三次计时。冷启动含权重加载，数据、计时定义及预热与主表一致。
另在原长表的 25% 方法中单列不含两个最大 N 任务的均值。分组测的是不同真实表，
受到列数、查询数和任务构成共同影响，不能解释为同一表只变化 N 的因果效应。

|N|TabArena|TALENT|来源组数|
|---|---:|---:|---:|
|4097–8192|7|21|20|
|8193–16383|3|12|12|
|16384–32767|3|13|5|
|32768–65535|4|6|7|
|至少 65536|2|4|5|

各区间分别报告来源等权和套件内等表结果，显示全部三种相对预算。速度取对数后平均，
另给出算术平均耗时之比、最差表、超过 0.2 和 0.5 个百分点的表数、同时满足加速和
回退不超过 0.2 点的数量。AUC、log loss、耗时和未选行的边际贡献分别列出。
固定区间适用边界属于补充诊断，不能用它替换包含全部 32 张长表的主分析。

## 隔离长时间重复拟合的进程

a230_trace 在第二个进程累积 12 918 条观测后显存不足，错误报告显示 51.54 GiB
已分配在私有池内。第一进程完成一张表。两份原始日志和结果保留，不用于拼接主分析。
a226_wall 也在 accelerometer 记录了 17 个 CUDA 启动错误。其余任务仍按原计划跑完。
a230_local 无树组已跑完 4544 条逐层记录，保留为辅助组。此时已汇总无树组，
尚未查看其评分。没有使用独立分数选择任何参数或重跑范围。

c8f75f3 · a244 改为每张表使用一个新进程，同表内仍然运行全部折、全部选行种子和干预，
不修改底层计算。主精度记录统一使用 a244_trace，主计时使用 a230_wall。
已经同时采用批次上限的 a226_views 保持原名。尚未开始的 a228_channels、a229_boost、
a239_full 和补充计时分解 a243_cost 也使用相同的逐表进程队列。a243 的插桩测量
只解释分阶段成本，不用于计算正式加速。其比较距离数含列表探测及填充，
输出近邻数单独计算。调用版本如下，卡号和并发可按空闲情况调整。

```sh
python scripts/queue_selective_interventions.py --name a244_trace --stage trace --devices 2 3 --execute
python scripts/study_selective_native.py --name a244_trace --summary st244_trace
python scripts/queue_selective_interventions.py --name a228_channels --stage channels --devices 4 5 --execute
python scripts/study_selective_write_sources.py --name a228_channels --summary st228_channels
python scripts/queue_selective_interventions.py --name a229_boost --stage boost --devices 4 5 --execute
python scripts/study_selective_boost_write.py --name a229_boost --summary st229_boost
python scripts/queue_selective_interventions.py --name a239_full --stage full --devices 4 5 --execute
python scripts/study_selective_dense_reader.py --name a239_full --summary st239_full
python scripts/queue_selective_interventions.py --name a243_dev --stage cost --development --devices 2 \
    --execute
python scripts/profile_selective_transfer.py --name a243_dev --summary costs_243_dev --trace a220_trace
python scripts/queue_selective_interventions.py --name a243_cost --stage cost --devices 0 1 --execute
python scripts/profile_selective_transfer.py --name a243_cost --summary costs_243 --trace a244_trace
python scripts/report_selective_mechanisms.py --native a244_trace --channels a228_channels --boost a229_boost \
    --local a230_local --out mechanisms_233
python scripts/audit_selective_dense_reader.py --native a244_trace --teacher a239_full --out audit_240
python scripts/report_selective_caps.py --runs a230_fixed_long_tabarena a230_fixed_long_talent --out caps_234
python scripts/report_selective_lengths.py --runs a230_wall_long_tabarena a230_wall_long_talent \
    a230_wall_medium_tabarena a230_wall_medium_talent a238_short_tabarena a238_short_talent --out lengths_242
python scripts/report_selective_transfer.py --native a244_trace --runs a230_wall_long_tabarena \
    a230_wall_long_talent a230_wall_medium_tabarena a230_wall_medium_talent --out report_230
```

## 固定写回，只改变深层支持集合

在尚未读取独立分数时登记的补充归因 a249（e85ccd1）。a239 的增强全量有四份额外的浅层
估计器。此处单独计时，并增加一个只用一份浅层索引的比较，让同一神经输入可在 K 和 N 之间切换。
与 a246 的四折桥接不同，这里写回只覆盖选中的真实行和外部查询。其余训练行恢复时仍保留
它们的原始行表示和标签。无需估计这些行自己的浅层标签概率。

- 同一支持集、顺序、样本种子 17。对 47 张表的 71 个划分，分别完整重建七个模型。
  每个划分在同一张卡上随机交错预热一次和正式三次。只测含装载的首次 fit + predict_proba，
  统计相对本组内的参照。诊断输出只在预热中产生，不计时。另在八张开发表检查同一实现。
- 普通全量、原方法、去掉额外列的原方法、全量加同一末端、四组增强全量分别与已有干预逐项对齐
  AUC 与 log loss。四组增强全量包含计算相同输出分数所需的第五份浅层模型。
- carry 与 overlay 均编码原始 N 行，不加额外列，按照完全一致的 K 及顺序估计坐标和更新。
  预热比较 K+Q 编码、写回及浅层末端 logits 的逐字节哈希。carry 只做 K 个支持键的深层交互，
  保留 K 到 N 的类别先验补偿。另报告同次前向取消补偿的 unshifted。overlay 在原位置恢复
  N−K 个深层键，其写回严格为零。因而 unshifted 对 overlay 反映支持集合变化（包括上下文
  长度缩放、类别比例和行序），不含额外类别校正。overlay 相对 fullblend 反映不压缩也能
  获得的输入端收益。均用 75% 深层和 25% 相同的浅层读数。
- 此处只考察单种子的固定归因，不能替换五种子的主精度结果或主测速。
  在同一表不同折和同一来源内先平均，来源或套件内任务重采样 20 000 次。

```sh
python scripts/measure_selective_nested.py --name a249_dev --devices 3 --development --execute
python scripts/measure_selective_nested.py --name a249_dev --summary nested_249_dev --trace a220_trace \
    --teacher a239_dev
python scripts/measure_selective_nested.py --name a249_nested --devices 4 5 --execute
python scripts/measure_selective_nested.py --name a249_nested --summary nested_249 --trace a244_trace \
    --teacher a239_full
```

## 重合输入对 AUC 和 log loss 的实际贡献

a251 为额外的机制检验，在打开独立成绩前规定。固定主方案 K/N=25%，种子 17，
同样的 47 个任务与 71 个划分，开发表另算。用同一训练集变换后的完整输入向量比较等值关系，
不用真实类别。各查询按下述优先级分为三类。

|编号|条件|
|---|---|
|0|整个训练集没有同一特征向量|
|1|只有未选行中有同一特征向量|
|2|K 中已存在同一特征向量，U 中有无均可|

相同输入指模型预处理后的数值相同。不同原始行可能在变换后成为相同向量。
这一划分只用于解释得分，不改变预测，不按是否匹配丢弃任一行。

对每个 OvR 类，把正负查询对分派到两端编号的较大值。分数并列时给半分。
各部分的 AUC 分子都除以该类全部正负对数，再按原指标给类别等权。
因而 0 只含两端均未命中训练键的配对，1 表示至少一端仅命中 U 且另一端没有命中 K，
2 表示至少一端命中 K。三部分 ΔAUC 之和必须等于该表完整 ΔAUC。
log loss 按查询所属组贡献求和，分母仍为全体查询。各部分是对总体的贡献量，
不能据此推断固定某个子人群重新计算的 AUC。

固定参照为原全量、关闭写回、同 K 截断、去掉附加列、全量加末端、纯浅层、
打乱 K 的写回位置和打乱 U 标签后重新拟合。种子 17 的共同项和原生逐层实验核对，
另报分层权重及套件或来源的 20 000 次重采样区间。关注不含等值匹配的部分是否仍有收益。

```sh
python scripts/study_selective_overlap_pairs.py --name a251_dev --devices 3 --development --execute
python scripts/study_selective_overlap_pairs.py --name a251_dev --summary overlap_251_dev --trace a220_trace
python scripts/study_selective_overlap_pairs.py --name a251_keys --devices 4 5 --execute
python scripts/study_selective_overlap_pairs.py --name a251_keys --summary overlap_251 --trace a244_trace
```

## 输出加权能否代替向行表示写入

a256 在独立成绩打开前登记。沿用 a244 单视图 25% 的种子 17、全部 71 划分和同一批
有序 K。深层与浅层分数均来自既定方法。原方案的写回强度和 0.25 输出系数保持原样。
要排除的一个解释是固定对照把两类预测结合得不够好，只要调整输出权重就能消除增益。

- 三种未写回的基础输出分别为同一批 K、有附加列与先验校正，K、无附加列但有先验校正，
  以及原始全量。各自与同一浅层分数按权重 0/16、1/16、…、16/16 混合。对每个点分别
  先混合 logits 再 softmax，或直接混合概率，保留每个固定规则的差值。0、1 和 logits 的
  4/16 都要和已记录的对照重合。支持标签以外的标签只进入指标计算。
- 补充给出三个乐观界，每个划分分别取这 17 个点中最高的 AUC、最低的 log loss，
  分别看 logits、概率及二者并集。先在划分内作差，再在表内和来源内平均。
  两个指标的最优值可来自不同预测，且依赖评分标签。这个界只用来检验固定方法是否优于
  所有列出的输出对照。它不能用于部署或当成任何可用估计器的成绩。不会据此挑选系数、
  重做独立预测或改主方法。有限网格也不能代表所有可能的非线性集成。
- 保留开发和独立两组，套件及来源内重采样 20 000 次。输入相同的输出对照共享前向计算，
  不用这组计时。没有增加主模型的支持行、重复查询或摘要 token。

```sh
python scripts/study_selective_envelope.py --name a256_dev --devices 3 --development --execute
python scripts/study_selective_envelope.py --name a256_dev --summary envelope_256_dev --trace a220_trace
python scripts/study_selective_envelope.py --name a256_envelope --devices 4 5 --execute
python scripts/study_selective_envelope.py --name a256_envelope --summary envelope_256 --trace a244_trace
```

## 单次抽样时的风险

a257 是在未读取独立成绩时增加的描述统计。五次选行是五次各自可部署的预测，
主表报告它们的指标均值。若只部署一次，还需看平均值能否掩盖单个样本种子的退化。

每个固定划分上，先取五种子的配对比较。报告 AUC 高于参照的频率、AUC 与 log loss
同时改善的频率、AUC 回退超过 0.1、0.2、0.5、1 个百分点的频率。
分别统计下降超过 0.2 和 0.5 点的五次中至少一次发生和五次全部发生的情形。
另计平均未下降超过 0.2 但存在某次下降超过 0.2 的比例。阈值均用严格不等号。
各划分先汇总，随后表内平均，再在各套件等表和合并同源后等来源报告。
这些是五次具体抽样的经验频率，不能据此保证下一次抽样或未知数据分布的风险上界。
使用同一批五种子主记录，不重训、不集成、不挑种子。共同对照为全量、去写回、同 K 截断、
全量加相同末端、纯浅层和原差分读取器。

```sh
python scripts/report_selective_draws.py --trace a220_trace --out draws_257_dev
python scripts/report_selective_draws.py --trace a244_trace --out draws_257
```

## 原生类别坐标能否解释写入

读到 [TL-ANDI](https://arxiv.org/abs/2607.04809) 的真实样本与局部标签蒸馏设计后，
在独立成绩揭晓前预定 a258。此处不复现跨域迁移、最优传输或该文的标注算法。
检验一个更窄的替代解释，即当前增量仅相当于把原生标签向量改成一份软标签。
所有比较固定 25%、首个种子、同一有序 K 及其编码、附加列、校正项和末端分数。
支持样本仅进入一份深层上下文。独立与开发分别汇总，按套件及来源重采样 20 000 次。
此检验与输出权重补充都是探索性机制分析，不改变主模型。

- 先对照关闭写回、只写 K、只写查询及同时写回。用实际类别的 ICL 标签向量差
  构造子空间，分别只用写入量的正交投影和只用其余分量。另将全部新增分量乘同一个
  随机带符号置换矩阵，保持行间增量的内积和每行范数，破坏相对隐藏状态的方向。
- 将浅层分数经 softmax 转成概率，在支持端把原标签嵌入向概率加权的标签嵌入移动
  25%、50%、100%，查询无额外写入。此干预只作用于 ICL 输入，不改变列编码器中的
  真实标签。另把主方法的查询增量保留，再做同样三种支持替换。
- 比较直接用类别方向加法。减去支持半折平均概率，查询则减去整个 K 的平均概率。
  用冻结标签矩阵映射后将非零方向缩放到原写回各行的范数。分别只加在支持、只加在查询
  和两处都加。记录实际向类别子空间投影的能量占比。
- 若去掉原生类别方向后仍有增益，则不支持简单的软标签替换足以解释该现象。
  这不能排除后续层把其他维度重新映射到类似类别表示。若对照达到了同等成绩，应保留这个反例。
