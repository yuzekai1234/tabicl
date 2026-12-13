# Read All, Reason Selectively · 研究协议

> 历史版本。早期研究协议，固定预算实验另有[复现与计量说明](selective_review_protocol.md)。当前版本和固定深层行预算的结果见[阶段检阅首页](selective_review.md)。

起点为本地 main 76eb57f，分类权重为官方 tabicl-classifier-v2-20260212.ckpt，SHA-256 为
`bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0`。
本轮先研究支持集有 2–10 类、支持行数大于预算的表。超出范围单独报告。原有预测器保持默认行为。

## 研究问题

1. 当列、行编码读取全部支持集后，固定分层子集、按查询逐行检索、全局信息引导检索分别损失多少？
2. 大批量查询时，为每个查询重跑一份支持上下文的代价能否通过共享推理降低？只有实测端到端加速才能算系统收益。
3. 在相同全量行记忆、K、查询数和预处理下，显式全局引导能否进一步改善纯近邻检索，特别是最容易丢失信息的任务？
4. 在可复用的全量记忆上，小规模合成训练能否改善真实开发集？若只有合成损失下降，不据此扩大训练。

## 数据与选择

- 使用 eval_clf.py 的数据读取、固定种子、切分和指标。按真实 val 套件选择方案。先做小查询切片的快速诊断，再用更大的查询切片和多个划分复核。以 128、512 为起始预算，允许在结果出来后增加预算点，所有变更记录在实验报告。
- TabArena、TALENT 作为跨套件检查，明确记录任务重叠、样本上限和是否参与调参。按各自套件汇总，不能把重复数据集计为独立证据。单估计器用于筛选，最终检验集成效果。训练只使用合成任务。禁止用真实测试标签构建记忆、调温、决定路由或选择样本。
- 选行限于支持集。检索可以使用本条查询的特征。默认保持按查询独立预测；依赖整批查询特征的版本另行标注。真实任务只对同一划分、同一查询行做配对比较。先对每张表的划分取平均，再对表等权。记录每种失败和覆盖率，不能用跳过困难任务换取分数。
- 主要质量指标是成对 log loss 差和 ROC-AUC 差（百分点）。同时看准确率、退化超过 1 / 5 个百分点的比例、尾部与最坏任务，以及以数据集为单位的重采样区间。Repr 缓存、完整 KV 缓存、冷启动分别比较。每查询重跑 K 行深层计算，支持侧注意力为 QK²，不能用单个 K² 宣称整体加速。

## 初步判断

以稠密模型作为保真参照，以同预算固定上下文和普通余弦检索作为机制对照。优先寻找在长表真实任务上同时提高保真度和减少实际耗时的计算点。目标为平均 AUC 降幅不超过 0.5 个百分点、长表冷启动达到 2 倍加速。目标并非结论，未达到时报告实际差距。若没有可靠改进，保留负结果与失败原因。独立尝试均记录提交。

## 补充的长表开发划分（首次长表实测前登记）

val 满足筛选条件的 28 张表最大训练行数只有 6,641，无法区分 3 万至 10 万行的长度外推和常规迁移。
在查阅套件元数据、尚未读取对应分数时，固定以下八张 TALENT 表的官方 train/val 划分作为 longdev。
选取不同列数、类别数、类别型特征比例和任务类型。只在训练部分建立支持集，不用测试部分，不训练参数。
无论得分如何，这八张表均从 TALENT 独立测试汇总中排除。TabArena 暂不用于选择方案。

|表|来源|
|---|---|
|CDC_Diabetes_Health_Indicators、Cardiovascular-Disease-dataset|TALENT train/val|
|Click_prediction_small、INNHotelsGroup、Rain_in_Australia|TALENT train/val|
|electricity、shuttle、volkert|TALENT train/val|

初筛用最多 32,768 个支持、512 个查询、2 个视图、FP32，同一任务同一行配对。另行复测更大查询数、
不同支持预算和原生长表。对比效率的受控实验使用独立随机输入，单独列出，不用它的分类分数佐证泛化。

## 2026-12-12 的优先级修订

在看到 longdev 上约 0.4 个百分点的降幅以后，用户指出领先表格模型之间的差距本就很小。
上面的 0.5 点保留为初筛记录，不能据此判定成功或结束研究。进一步缩小与全量 TabICLv2
的质量差距优先，近期争取把平均降幅降到 0.1 至 0.2 点，并尽可能接近零。这个范围是研究
方向。任何结果仍须同时报告 log loss、逐表差异、置信区间和真实端到端成本。

- 单独跟踪 electricity 与 volkert。只能用它们的官方训练、验证划分作开发诊断。不得把表名、
  特定列号或测试标签作为可部署策略的输入。
- 分开报告同视图与同时间两种问题。前者用完全相同的视图数、查询和切分，对比每视图的 K、
  所有视图支持行处理总量及墙钟时间。后者测量不同视图数或 K 的真实配置，按同一时间预算
  对比模型质量，保留没有合适匹配点的表和实际用时。冷启动含加载、预处理、全部支持统计、
  可选指标拟合、路由、编码和首次预测。重复预测另与全量 KV 比。
- 继续固定每张表每个视图中进入深层的真实支持行上限。高预算实验同时披露 K/N、平均值
  和最差值，尤其是 K 接近 N 的短表。验证不同随机种子和未参与选择的表，不能将开发集
  上的最好点当作独立测试结论。

## 同等时间的对照（a49_time 计时前登记）

longdev，固定最多 32768 条支持、2048 条查询，视图随机种子 42 和选行随机种子 17。
在同卡同进程内交错测量，按配置预热一次后取三次中位数。数据读取和算分在计时外。
四视图为等视图参照。全量用官方 sklearn 分类器，完整 KV 作为重复预测参照。选择性模型
采用循环分层、NCA 与固定四分之一的局部证据。K 固定，避免将预算预测的开销藏在计时外。

- 全部固定点均报告相对全量四视图的耗时与质量。同时用每张表选择性配置的实测时间作为
  上限，从不超时的全量模型中选择视图最多的配置。若最低一视图仍超时，则单列。
  不用任务标签、评测得分或者模型置信度来选参照。
- 反向以全量两视图和四视图为预算。从四视图选择性模型中选能在各自预算内完成的最大 K。
  除严格不超时比较，单列两边时差在 10% 以内的匹配数量和效果，保留空匹配。
- 分开报告同精度 FP32、默认 AMP 对列保护 AMP、双方列保护 AMP。实测表数、逐表加速比、
  耗时比几何均值、AUC 与 log loss 差均保留。重复调用以同一数据形状、同一已拟合模型
  度量。它主要测重复计算成本，未涵盖并发服务或新批次的分布变化。

```sh
python -u scripts/benchmark_selective_frontier.py --name a49_time --ckpt /data/yzk/tableicl/checkpoints/rars/a16_long/step-128.ckpt \
    --modes fp32 mixed protected --sample_seed 17 --repeats 3 \
    --points dense/1/0 dense/2/0 dense/3/0 dense/4/0 compact/2/8192 compact/2/16384 \
    compact/4/8192 compact/4/12288 compact/4/16384 compact/6/12288 compact/8/8192 compact/8/16384 \
    reader/4/8192 reader/4/16384 kv/2/0 kv/4/0 \
    compact_cache/4/8192 compact_cache/4/16384 reader_cache/4/16384
```

## 区域路由复核（a50_regions 运行前）

a48_regions 的探索中，K=8192 的 compact_region4_plain 在 8 张开发表上得到 −0.027 点，
但与它一起测试的 uniform 版本同时更换了分区使用的度量。因此增加分区、活跃行、原始预测
完全相同，仅改变路由的对照。保留与精度实验 a41 相同的 17、71、209、312、873 五个支持种子，
视图种子 42。主预算 8192，次预算 12288，仍是 4 个视图和相同的开发表。下面是三组主要比较。

1. 四区域软路由对四视图的固定循环分层，所有模型均使用官方权重。
2. 同样四个上下文按查询赋权、等权、只留最大权重的视图、将权重沿视图循环平移一位。
   最后一种破坏查询和区域之间的匹配关系。硬选择的对照仍然执行全部查询，用于分离路由机制。
3. 在相同区域的输出上增加局部标签池，检验额外收益。全表浅层键、分区、查询路由本身
   均采用无监督的标准化特征。区域内或区域外抽样仍然按训练标签分层。

每张表各个种子先作配对平均，再以表为单位报告不确定性。另列每个种子、逐表异常、
不同视图的支持行并集和近邻路由的集中度。探索时的点与复核的 17 号种子相同，不重复计数。
四视图总计 32768 次支持行深层处理可能触及绝大多数支持行，必须与 4N 的原始工作量区分。

## 区域方案的部署和机制对照

a51_time 复用 a49_time 的同时间协议。把区域路由完整接到 sklearn 风格估计器上，
从创建实例到首次 predict_proba 计入所有处理，另对缓存计时。4 个区域，分区度量固定为
第一视图标准化后的欧氏距离，不混入标签池。4 视图每个区域一份上下文。8 视图时
每个区域有两份，按类轮换选行，区域内等权。主预算 8192，其他点用于看成本曲线。
增加双方全 AMP 的压力测试，以评估列编码精度对结果的影响。

a52_micp 以 [MICP 的静态路由](https://arxiv.org/pdf/2405.16156#page=5) 为机制参照。
每个分区一个 TabICLv2 视图，确保总支持交互行数相同。大簇均匀抽取 K 行，小簇取全表中
最近簇中心的 K 行。硬路由使用最近中心。所有机制消融先计算同一组上下文的输出供不同
规则复用，这里的时间不可用于比较稀疏推理速度。另比较在聚类分区下用全表软路由、
在均衡分区下用最近中心，以及在相同的均衡分区上使用近邻投票的硬选择。

a54_exchange 检查改变总覆盖率和投票规则能否在固定预算下降低误差。若区域各有
`n_g` 行且大小相差至多 1，每个区域先提供 `min(K,n_g)` 个不同的本地样本。
所有区域交换相同数量的样本，再补齐不足。这样并集大小为 `Σ_g min(K,n_g)=min(GK,N)`。
原始分区标记投票与按行实际所在视图均摊投票两种方案使用相同的深层预测。
额外对照保留所有能放入本地上下文的样本，只有容量剩余时才补充区域外样本。
上述机制实验使用与 a50 相同的五个选行种子。预期覆盖率对 GK 接近 N 的点最有影响。

```sh
python -u scripts/benchmark_selective_frontier.py --name a51_time --ckpt /data/yzk/tableicl/checkpoints/official/tabicl-classifier-v2-20260212.ckpt \
    --modes fp32 mixed protected amp --sample_seed 17 --repeats 3 \
    --points dense/1/0 dense/2/0 dense/3/0 dense/4/0 compact/4/8192 \
    regions/4/4096 regions/4/8192 regions/4/12288 regions/4/16384 regions/8/8192 \
    kv/2/0 kv/4/0 regions_cache/4/8192 regions_cache/4/12288
python -u scripts/replicate_selective.py --name a52_micp --views 4 --ks 8192 12288 \
    --sample_seeds 17 71 209 312 873 --methods full compact_region4_plain \
    compact_region4_plain_center compact_region4_plain_hard compact_region4_plain_uniform \
    compact_micp_center compact_micp_full compact_micp_uniform
python -u scripts/replicate_selective.py --name a54_exchange --views 4 --ks 4096 8192 10240 \
    --sample_seeds 17 71 209 312 873 --methods full compact_region4_plain \
    compact_region4_plain_assigned compact_region4_exchange_owner compact_region4_exchange_assigned \
    compact_region4_exchange_uniform compact_region4_disjoint_owner compact_region4_disjoint_assigned \
    compact_region4_disjoint_uniform
```

## 独立迁移测试的数据边界

`python scripts/catalog_selective.py --out a53_catalog` 在读取模型测试分数前统计了划分元数据、
表头和 TALENT 原始训练标签的类别数。只处理原生的 2–10 类任务。以下计数是原始支持规模，
TabArena 取同一重复中最小的折。后续应记录实际行数上限和是否触发完整推理回退。

|数据角色|表数|原生分类|8192 < N < 16384|N ≥ 16384|
|---|---:|---:|---:|---:|
|val，开发|55|55|0|0|
|longdev，开发|8|8|0|8|
|TabArena，独立评估|38|38|3|9|
|TALENT，已排除开发表|153|142|12|23|

- 主要长表检查使用最后两行中原生分类且至少 16384 条支持行的表。先分别汇报套件内的
  等表均值和每张表的结果。TabArena 使用官方第一个重复的 3 折共 27 个划分，TALENT
  使用官方训练和测试划分共 23 个。TALENT 不把官方验证行加入支持集。另列中等规模行数。
- 预设一个跨套件来源敏感性分析。沿用 `catalog_selective.py` 中冻结的映射，以 TabArena
  为先，剔除有开发来源关联、已有 TabArena 同源任务或名称带 BNG 前缀的 TALENT 表。
  五张小时级 FOREX 表先在家族内取平均。长表对应 9 个 TabArena 来源及 8 个新增 TALENT
  来源。这只能减少已知相关性，不能保证同源表完全无重叠。
- 家族标记使用规范化名称、OpenML ID、已知别名和保守的相关任务分组。比如
  [OpenML 44089 与 GiveMeSomeCredit 的来源映射](https://huggingface.co/datasets/inria-soda/tabular-benchmark)
  仅用于标记潜在相关性。即使名称相同，两份预处理和官方切分仍可能不同。
- 在确定主模型、精度模式、行数规则和基线前不打开独立模型分数。保留失败、缺失指标、
  回退和硬件异常，分开看单视图、四视图及相同时间预算。开发集挑选的最佳配置没有独立性。
  这里的独立指未被本次研究用于选型，无法据此判断所有原始预训练、上游模型选择使用的数据。

## 单视图分区的下一轮验证

a56_single 复用多个局部上下文的输出评估精度。a57_router 用 256 步、每卡 8 张合成表、
单个区域至多 256 行作试验，另有 `N // 4` 的限制。只训练路由器，优化完整模型蒸馏
与合成查询标签交叉熵。先看同一组上下文下真实 val 和 longdev 的变化，再决定是否放大。
权重只能读取训练样本及当前查询特征。若依据真实开发数据改进规则，明确注明选择偏差。

a58_time 测量单视图下分区实际延迟。除四区域完整路由和只去两个区域外，额外加入两个
较大区域的诊断。带 pack 后缀的设置在显存预算内把等长支持序列组成批，只有查询后缀可
填充。以同机完整单视图为主要速度参照，同时保留完整四视图、按时间配对和 KV 计时。
时间、精度和支持总槽位分别判断。

```sh
python -u scripts/replicate_selective.py --name a56_single --views 1 --ks 4096 6144 8192 \
    --sample_seeds 17 71 209 312 873 \
    --methods full single4_plain_soft single4_plain_hard single4_plain_top2 single4_plain_mass90 single4_plain_uniform \
    single4_cover_soft single4_cover_hard single4_cover_top2 single4_cover_mass90 single4_cover_uniform \
    single4_exchange_soft single4_exchange_hard single4_exchange_top2 single4_exchange_mass90 single4_exchange_uniform --check
bash scripts/selective_router.sh a57_router
python -u scripts/benchmark_selective_frontier.py --name a58_time --ckpt /data/yzk/tableicl/checkpoints/official/tabicl-classifier-v2-20260212.ckpt \
    --modes fp32 mixed amp --sample_seed 17 --repeats 3 \
    --points dense/1/0 dense/2/0 dense/4/0 p4_cover_soft/1/6144 p4_cover_soft/1/8192 \
    p4_cover_top2/1/8192 p4_cover_soft_pack/1/8192 p4_cover_top2_pack/1/8192 p4_cover_top2_pack/1/6144 \
    p2_cover_soft_pack/1/12288 p2_cover_soft_pack/1/16384 kv/1/0 kv/4/0 \
    p4_cover_top2_cache/1/8192 p4_cover_soft_cache/1/8192 p2_cover_soft_cache/1/16384
```

a60 取消每张表相同的绝对 K，改为相对总行预算并记录 K 的向上取整和 G 取值。
同一表同一划分必须有相同的训练、查询索引及顺序哈希。附加概率诊断使用多类 Brier 分数、
15 桶最高置信度 ECE、训练比例小于 5% 的查询标签的 log loss。没有这类查询时记为缺失，
另报实际样本数。计时外的质量筛选不得引用脚本总时间作为推理速度。

## 固定总预算的选行与分区交叉检验

a62_cuts 和 a63_value 仅用前 3 个支持种子筛选。在两区 90% 总预算，保留近邻关系
和保留删除影响大的样本分别将原始的 −0.193 点缩小到 −0.121 和 −0.140。
因此在 a67_combine 检验二者叠加。仍用单视图、32,768 条支持行上限、2,048 个查询，
主配置为两区 90%，加上两区 75% 和四区 90% 作为变化预算的检查。对照固定分区的
分层取样、单独改变分区、单独改变取样。另列优先降低和提高区域类别差异的两种几何。
前 3 个支持种子与探索重合，312 和 873 仅能检验对选行随机性的依赖。所有开发表都已经
反复用于设计。合并是否值得推广应以后续完整查询复核、实测端到端时延和独立表结果判断。

a65_rare 只运行训练比例低于 5% 的类别存在的三张开发表，各区的样本总数不变。
其他五张表的样本配置按定义不变。a66_axis 在所有开发表上比较单列排序和基础分区。
列的选择依据只来自训练集内部的探针。

```sh
GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a65_rare --datasets Rain_in_Australia,shuttle,volkert \
    --profiles 2/90 4/75 4/100 --sample_seeds 17 71 209 312 873 \
    --strategies cover --rare --balance_jobs
GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a66_axis \
    --profiles 2/90 4/75 4/100 --sample_seeds 17 71 209 \
    --strategies cover axis_gain axis_local axis_euclidean axis_adaptive axis_hybrid --balance_jobs
GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a67_combine \
    --profiles 2/75 2/90 4/90 --sample_seeds 17 71 209 312 873 \
    --strategies cover retain value retain_value prior_value separate_value --balance_jobs
```

## 全量路径计时与局部证据的独立验证

a68_time 为计时和精度开销对照。每张表和同精度模式的所有路径均由同一张卡执行，
每组预热一次后交错测量三次。除原始估计器，加入采用相同分块的全量单视图对照。
每一行包括加载模型、预处理、分区和预测。计时不复用已编码支持集。保留首次预热和
运行中出现的异常日志。实测时长优于对照的表数和同预算精度应单独检查。

```sh
python -u scripts/queue_selective_scale.py --name a68_time \
    --cases short/32768/2048/amp native/0/2048/amp short32/32768/2048/fp32 \
    --timed --repeats 3 --sample_seeds 17 \
    --points dense/1/0 dense/2/0 dense/4/0 t1_dense_inherit/1/0 t1_dense_first/1/0 \
    t2_cover_soft_first/1/f90 t2_retain_soft_first/1/f90 t2_retain_value_soft_first/1/f90 \
    t2_retain_value_soft_first/1/f75 t4_retain_value_top2_first/1/f90 \
    t2_axis_local_soft_first/1/f90 t4_cover_top2_first/1/f100
CUDA_VISIBLE_DEVICES=0 python scripts/diagnose_selective_guidance.py --name a69_axis
```

a69_axis 只读取开发任务的训练数据。第一次在去掉最多 2048 个确认样本的支持集上选择
细粒度增益最高的列。第二次在确认样本上与宽窗口和多维欧氏近邻进行比较。按 8、32、128
三个尺度的概率均值打分。每个预测以 4 个先验伪计数平滑。比较局部秩分布对宽窗口的
增益 D、对多维近邻的增益 M、两者各与多维近邻等权混合后局部相对宽窗口的增益 I。
均按确认样本的正确类别对数概率差求平均。估计标准误仅作经验门槛，不作为统计保证。

a70_gate 将保留近邻的分区作为基础。严格版本要求 D 和 M 均超过各自两倍标准误，
增量版本要求 D 和 I 均超过两倍标准误，折中版本另要求 M 为正。只在通过条件时沿
已选列分区，并以秩区间路由，其他情况保留多维近邻分区。按预先固定的删行影响
策略保留区内样本，并在使用排序列时与普通分层抽样单独比较。对应门槛都只参考
本张表的支持样本，全量预测和真实验证标签均不作为门槛输入。

## 复现分区信号、完整查询和同时间基线

以下命令沿用部署的隔离代码目录、显式 Conda 初始化和仓库的独立输出约束。命令展示本次
实验的名字，重复时应使用新名称。所有长任务在 tmux 中运行。a70 与 a72 的试验之间曾更改
排序列的判断条件。a73_match 是在 a72 汇总前选择的秩窗口版本。a78_general 对更有希望的
统一多维删除影响版本计时。使用原始估计器、相同分块的完整单视图和同一时间的单上下文做
分开的对照。同时间比较按每表完整拟合加预测或仅重复预测的实测中位耗时，取最接近的时长，
要求双向比值均不超过 1.1。任一种子或折缺失则整张表不进入该项平均，另外报告分母。

```sh
GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a70_gate --profiles 2/90 4/75 4/90 --sample_seeds 17 71 \
    209 312 873 --strategies retain_value gate_strict_value gate_margin_value gate_extra_value \
    gate_strict_regional gate_margin_regional gate_extra_regional --policies top2 soft --balance_jobs \
    --reuse_contexts
GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a71_message --profiles 2/90 4/75 4/90 --sample_seeds 17 71 \
    209 --strategies retain_value --policies soft --messages --balance_jobs
GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a72_order --profiles 2/90 2/75 4/90 4/75 --sample_seeds 17 \
    71 209 312 873 --strategies retain_value gate_resolved_value gate_resolved_regional gate_resolved_matched \
    gate_continuous_value gate_continuous_regional gate_continuous_matched --policies top2 soft --balance_jobs \
    --reuse_contexts
python -u scripts/queue_selective_scale.py --name a73_match --cases short/32768/2048/amp native/0/2048/amp \
    short32/32768/2048/fp32 --timed --repeats 3 --sample_seeds 17 --points dense/1/0 t1_dense_inherit/1/0 \
    t1_dense_first/1/0 t1_sample_first/1/f40 t1_sample_first/1/f50 t1_sample_first/1/f60 t1_sample_first/1/f70 \
    t1_sample_first/1/f80 t1_sample_first/1/f90 t1_impact_first/1/f60 t1_impact_first/1/f75 \
    t1_impact_first/1/f90 t2_gate_continuous_matched_soft_first/1/f90 \
    t2_gate_continuous_matched_soft_first/1/f75 t4_gate_continuous_matched_top2_first/1/f90 \
    t4_gate_continuous_matched_top2_first/1/f75 t4_gate_continuous_matched_top2_first/1/f100
GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a74_all --profiles 2/75 2/90 2/100 4/75 4/90 4/100 \
    --sample_seeds 17 71 209 312 873 --strategies retain_value gate_continuous_value --policies top2 soft hard \
    mass90 --balance_jobs --reuse_contexts --tiled --save_scores --max_test 0
GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a74_native --profiles 2/75 2/90 2/100 4/75 4/90 4/100 \
    --sample_seeds 17 71 209 312 873 --strategies retain_value gate_continuous_value --policies top2 soft hard \
    mass90 --balance_jobs --reuse_contexts --tiled --save_scores --max_test 0 --max_train 0 --amp
python scripts/audit_selective_probabilities.py --run a74_all --out s75b_all --device cpu
python scripts/audit_selective_probabilities.py --run a74_native --out s75b_native --device cpu
bash scripts/selective_mixer.sh a76_pilot
python scripts/replay_selective_mixer.py --run a74_all --out s76_all --models a76_pilot/256 --device cpu
python scripts/replay_selective_mixer.py --run a74_native --out s76_native --models a76_pilot/256 --device cpu
GPUS=0,1,2,3,4,5,6,7 bash scripts/profile_selective.sh a77_cost --caps 2048 0 --reps 2
python scripts/profile_selective.py --name a77_cost --summary c77_cost
bash scripts/selective_gate_time.sh a78_general
python scripts/match_selective_scale.py --out matched_78 \
    --runs a78_general_short a78_general_native a78_general_short32 a78_general_queries
```

a74 的 `--save_scores` 只导出开发验证行的预测、权重、类别统计和方法名，文件留在评估机器。
不保存每行原始特征和查询真值。重放时从验证文件中读取真实标签，只在评分阶段使用。
在训练前后比较时对齐同一批专家输出，模型不得用询问行彼此的预测拟合任何统计量。
a77 使用事件和额外同步分解各阶段，相邻阶段可能有调度空隙，不把此诊断当端到端速度。
a78 所有计时点采用相同的分类温度 0.9。统计量 `mass90` 依每个查询的权重保留从高到低
累计达到 90% 的最少区域。关注两区 90% 软路由和按质量截断，四区和 75% 仅作效率检查。

## 回到单上下文与少量真实支持行

a83_one 起主研究问题限定为一套预处理、一个深层上下文，K = ceil(N / 4) 与 ceil(N / 2)
为主，ceil(N / 8) 为压力测试。保留此前的分区结果为多上下文对照。任何行预算都要报深层状态
更新总和。单上下文逐层挂钩记录支持、摘要、查询、调用数及可见注意力对数，计入批维与重复调用。
汇总拒绝未显式标明支持数、预算不合或依赖额外深层调用的实验。标签融合重用同一组 logits 的成本
记录为单独部署该方法的成本，实际速度另行交错计时。全量和选择路径都用相同精度，先在 8 个
开发任务原生训练和完整验证行上做三种子配对。主指标为宏平均 ROC-AUC 差（百分点）和 log loss
差，同时检查最差任务和低频标签。0.5 点损失不可视作合格。

- 分层随机和 a78 的删除影响保留同样的类别总数。在各选择器内按行号序列做 SHA-256 身份核对。
- 每组包括仅 K 行编码、全量列行编码后只对 K 行做 ICL、a16_long 的冻结差分读取器、只在输出
  混合全表近邻，以及仅修正未选样本的差分近邻。输出混合用 a81 的 0.15 权重，差分用 0.5。
- 接下来先固定 ID，再看未选行到活跃行的稀疏映射。要求比较原输入、只保留代表计数、打乱映射、
  学习聚合和仅输出近邻。只在真实开发任务上检验训练效果。候选算法冻结前不看独立测试标签。

```sh
RUNNER=study_selective_anchor GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a83_one \
    --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors sample impact --encoder first --balance_jobs
python scripts/study_selective_anchor.py --name a83_one --summary st83_one
```

## 单上下文复测命令

以下在同一 A800 部署、已激活 tabicl 且检查点环境变量指向本地官方权重后执行。
使用未占用的新运行名，训练和评测分别等待前一个任务完成。a81_nca 采用 a81_labels
相同命令并追加 `--steps 16`。a83 到 a94 的 study 实验均用
`python scripts/study_selective_anchor.py --name RUN --summary OUTPUT` 核对逐层记录。
该命令只在所有 worker 成功后执行，脚本按组核对行 ID，有错误的结果不用于比较。

```sh
RUNNER=study_selective_evidence GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a81_labels --profiles \
    2/75 2/90 4/90 --sample_seeds 17 71 209 --policies top2 mass90 --encoder first --balance_jobs
python -u scripts/queue_selective_scale.py --name a82_search --cases queries/0/0/amp native/0/2048/amp \
    --timed --repeats 3 --sample_seeds 17 --points dense/1/0 kv/1/0 t1_dense_inherit/1/0 t1_dense_first/1/0 \
    t1_sample_first/1/f60 t1_sample_first/1/f70 t1_sample_first/1/f80 t1_sample_first/1/f90 \
    t1_impact_first/1/f60 t1_impact_first/1/f75 t1_impact_first/1/f90 \
    t2_gate_continuous_value_soft_first/1/f90 t2_gate_continuous_value_mass90_first/1/f75 \
    t2_gate_continuous_value_mass90_first/1/f90 t2_gate_continuous_value_mass90_first/1/f95 \
    t4_gate_continuous_value_mass90_first/1/f90
RUNNER=study_selective_moments GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a84_transfer --profiles \
    1/4 1/2 --sample_seeds 17 71 209 --selectors sample impact --encoder first --max_train 32768 --max_test \
    2048 --balance_jobs
STEPS=256 SAVE=128 bash scripts/train_selective_anchor.sh a85_pilot keys 0 0
bash scripts/selective_anchor_joint.sh a86_joint
RUNNER=study_selective_adapter GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a86_test --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors sample --models a85_pilot/256 a86_joint/256 --encoder first \
    --balance_jobs
CUDA_VISIBLE_DEVICES=0 python -u scripts/diagnose_selective_bias.py --name a87_bias
bash scripts/selective_anchor_bounded.sh a88
RUNNER=study_selective_adapter GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a88_test --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors sample --models a88_short/192 a88_long/192 --modes all shuffle \
    global count --encoder first --balance_jobs
RUNNER=study_selective_anchor GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a89_balance --profiles \
    1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors sample impact blend fisher ridge spread priority \
    --encoder first --balance_jobs
RUNNER=study_selective_calibration GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a90_calibrate \
    --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
RUNNER=study_selective_calibration GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a90_rule --profiles \
    1/4 1/2 --sample_seeds 17 71 209 --selectors impact spread blend --encoder first --balance_jobs --limit \
    4096
RUNNER=study_selective_columns GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a91_columns --profiles \
    1/4 1/2 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
RUNNER=study_selective_anchor GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a92_repeat --profiles 1/4 \
    1/2 1/8 --sample_seeds 17 71 209 --selectors sample impact --encoder first --balance_jobs
RUNNER=study_selective_order GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a93_order --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors sample impact blend --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_rank_columns GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a94_rank --profiles \
    1/4 1/2 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python -u scripts/queue_selective_scale.py --name a95_cold --cases queries/0/0/amp native/0/2048/amp --timed \
    --repeats 3 --sample_seeds 17 --points dense/1/0 kv/1/0 t1_dense_first/1/0 t1_dense_inherit/1/0 \
    t1_sample_first/1/f25 t1_sample_first/1/f35 t1_sample_first/1/f40 t1_sample_first/1/f50 \
    t1_sample_first/1/f60 t1_sample_first/1/f70 t1_sample_first/1/f80 t1_sample_first/1/f90 \
    t1_impact_first/1/f25 t1_impact_first/1/f35 t1_impact_first/1/f40 t1_impact_first/1/f50 \
    t1_impact_first/1/f60 t1_impact_first/1/f70 t1_impact_first/1/f80 t1_impact_first/1/f90 \
    a1_impact_hold_4096_first/1/f25 a1_sample_conditional_4096_first/1/f25 \
    a1_impact_conditional_4096_first/1/f25 a1_impact_conditional_1024_first/1/f25 \
    a1_impact_hold_4096_first/1/f50 a1_sample_conditional_4096_first/1/f50 \
    a1_impact_conditional_4096_first/1/f50 a1_impact_conditional_1024_first/1/f50
```

a92_layout 的独立训练矩阵检查可用 `python scripts/diagnose_selective_layout.py --name a92_layout`
复现。a95 开始主推时间对照使用与分区基线相同的脚本。每个表内预热 1 次，打乱各操作点，
3 次独立从构造器开始计时，取中位数。重复预测使用初次 fit 后的同一模型和查询。
额外记录校准样本数，单上下文报告每层全部状态比 (K+P+Q)/(N+Q) 与全部注意力对数比。
与时间最接近的参照、预算内最大行数参照及同支持行数参照分别成表。参照选择不接触验证分数。

```sh
python scripts/summarize_selective_scale.py --runs a95_cold_queries --out s95_queries \
    --references dense/1/0 t1_dense_first/1/0 kv/1/0
python scripts/summarize_selective_scale.py --runs a95_cold_native --out s95_native \
    --references dense/1/0 t1_dense_first/1/0 kv/1/0
python scripts/match_selective_scale.py --runs a95_cold_queries a95_cold_native --out matched_95
```

## 真实支持行、检索和输入组的消融

a96–a101 的同表比较继续使用上述逐层记录与汇总方式。短表开发套件保留两个划分。
支持集内的度量和逻辑回归仅在目标表的训练划分拟合。冻结基础模型，不用验证或测试标签
做这两种拟合。表内可拟合 16 步的邻居度量和 6 步的读出系数，不等同于零适配。
a102 新增同精度的全量 KV 对照及 64 行查询。缓存读出在 fit 内一次性校准。
保留原有 A95 的无缓存冷启动路径。

```sh
RUNNER=study_selective_fair GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a96_fair --profiles 1/4 \
    1/2 1/8 --sample_seeds 17 71 209 --selectors impact --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_groups GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a97_groups --profiles \
    1/4 1/2 --sample_seeds 17 71 209 --selectors impact sample --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_trust GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a98_trust --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors impact sample --encoder first --balance_jobs --limit 4096
GPUS=0,1,2,3,4,5,6,7 bash scripts/profile_selective.sh a99_cost --caps 2048 0 --reps 3 --points \
    t1_dense_first/1/0 t1_impact_first/1/f25 t1_sample_first/1/f50 a1_impact_conditional_4096_first/1/f25 \
    a1_impact_conditional_4096_first/1/f50 a1_sample_conditional_4096_first/1/f25 \
    a1_impact_conditional_1024_first/1/f25
RUNNER=study_selective_trust GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a100_small --profiles \
    1/4 1/2 --sample_seeds 17 71 --selectors impact sample --encoder first --small_validation --limit 4096
RUNNER=study_selective_groups GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a100_groups --profiles \
    1/4 1/2 --sample_seeds 17 71 --selectors impact sample --encoder first --small_validation --limit 4096 \
    --modes base axis joint
RUNNER=study_selective_groups GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a101_gate --profiles \
    1/4 1/2 1/8 --sample_seeds 17 71 209 312 873 --selectors sample guard guided weak strong --encoder \
    first --balance_jobs --limit 4096 --modes base axis
RUNNER=study_selective_groups GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a101_small --profiles \
    1/4 1/2 --sample_seeds 17 71 --selectors guided weak strong --encoder first --small_validation --limit \
    4096 --modes base axis
python -u scripts/queue_selective_scale.py --name a102_cache --cases queries/0/0/amp native/0/2048/amp \
    point/0/64/amp --timed --repeats 3 --sample_seeds 17 --points dense/1/0 kv/1/0 t1_dense_first/1/0 \
    t1_kv_first/1/0 t1_impact_first/1/f25 a1_impact_conditional_4096_first/1/f25 \
    a1_impact_condkv_4096_first/1/f25 a1_sample_condkv_4096_first/1/f25 t1_impact_first/1/f50 \
    a1_impact_conditional_4096_first/1/f50 a1_impact_condkv_4096_first/1/f50 \
    a1_sample_condkv_4096_first/1/f50
```

## 固定行输入、输出与缓存对照的复现命令（a103–a110）

开发实验继续仅使用 longdev 的 train/val。汇总脚本与前述 a101、a102 相同，
批次检查另用 study_selective_stability.py。日志和输出使用唯一目录，每个程序完成后再启动下一个。

```sh
RUNNER=study_selective_groups GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a103_null --profiles \
    1/4 1/2 1/8 --sample_seeds 17 71 209 312 873 --selectors guided --encoder first --balance_jobs --limit \
    4096 --modes base zero code shuffle axis pair joint
python -u scripts/queue_selective_scale.py --name a103_speed --cases queries/0/0/amp native/0/2048/amp \
    --timed --repeats 3 --sample_seeds 17 --points dense/1/0 kv/1/0 t1_dense_first/1/0 t1_kv_first/1/0 \
    t1_sample_first/1/f25 t1_sample_first/1/f35 t1_sample_first/1/f40 t1_sample_first/1/f50 \
    t1_sample_first/1/f60 t1_sample_first/1/f70 t1_sample_first/1/f80 t1_sample_first/1/f90 \
    t1_impact_first/1/f25 t1_impact_first/1/f35 t1_impact_first/1/f40 t1_impact_first/1/f50 \
    t1_impact_first/1/f60 t1_impact_first/1/f70 t1_impact_first/1/f80 t1_impact_first/1/f90 \
    a1_guided_hold_4096_first/1/f25 a1_guided_inputraw_4096_first/1/f25 \
    a1_guided_conditional_4096_first/1/f25 a1_guided_input_4096_first/1/f25 \
    a1_guided_inputkv_4096_first/1/f25 a1_guided_joint_4096_first/1/f25 a1_guided_hold_4096_first/1/f50 \
    a1_guided_inputraw_4096_first/1/f50 a1_guided_conditional_4096_first/1/f50 \
    a1_guided_input_4096_first/1/f50 a1_guided_inputkv_4096_first/1/f50 a1_guided_joint_4096_first/1/f50 \
    a1_guided_input_4096_first/1/f35 a1_guided_input_1024_first/1/f25
GPUS=0,1,2,3,4,5,6,7 bash scripts/profile_selective.sh a103_cost --caps 2048 0 --reps 3 --points \
    t1_dense_first/1/0 a1_guided_hold_4096_first/1/f25 a1_guided_inputraw_4096_first/1/f25 \
    a1_guided_conditional_4096_first/1/f25 a1_guided_input_4096_first/1/f25 \
    a1_guided_input_4096_first/1/f50
RUNNER=study_selective_frequency GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a104_freq --profiles \
    1/4 1/2 --sample_seeds 17 71 209 --selectors guided --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_frequency GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a104_bins --profiles \
    1/4 1/8 --sample_seeds 17 71 209 --selectors guided --encoder first --balance_jobs --limit 4096 --bins \
    4 --depth 7 --modes axis dual shuffle
python -u scripts/queue_selective_scale.py --name a105_index --cases queries/0/0/amp native/0/2048/amp \
    point/0/64/amp --timed --repeats 3 --sample_seeds 17 --points kv/1/0 t1_kv_first/1/0 \
    a1_guided_inputkv_4096_first/1/f25 a1_guided_inputidx_4096_first/1/f25 \
    a1_guided_condkv_4096_first/1/f25 a1_guided_condidx_4096_first/1/f25 \
    a1_guided_inputkv_4096_first/1/f50 a1_guided_inputidx_4096_first/1/f50 \
    a1_guided_condkv_4096_first/1/f50 a1_guided_condidx_4096_first/1/f50
RUNNER=study_selective_agreement GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a106_exact \
    --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors guided --encoder first --balance_jobs --limit \
    4096
RUNNER=study_selective_agreement GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a106_coarse \
    --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors guided --encoder first --balance_jobs --limit \
    4096 --columns 8 --bins 6 --modes axis dual shuffle
RUNNER=study_selective_ivf GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a107_ivf --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors guided --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_ivf GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a107_upper --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors guided --encoder first --balance_jobs --limit 4096 \
    --max_train 32768 --max_test 4096 --modes axis dual exhaustive
RUNNER=study_selective_probe GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a108_states --profiles \
    1/4 1/2 --sample_seeds 17 71 209 --selectors guided --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_probe GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a108_probe --profiles \
    1/4 1/8 --sample_seeds 17 71 209 --selectors guided --encoder first --balance_jobs --limit 1024
RUNNER=study_selective_stability GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a109_batch --draws \
    128
RUNNER=study_selective_duplicates GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a110_dup --profiles \
    1/4 1/2 --sample_seeds 17 71 209 312 873 --selectors guided --encoder first --balance_jobs --limit \
    4096
```

## 真实行写回和交叉读取复现（a161–168）

a161 使用 summarize_selective_scale.py 与 match_selective_scale.py。a162、a164、a165、
a166 和 a168 先用各自的研究脚本汇总，输出目录为将开头 a 改成 st。a167 用 profile_selective.py
汇总。a163 只汇总 a158 和 a160。a162 额外审计要求原始空探针和支持行签名。a162_small
验证协议覆盖额外短表，未纳入独立性评测。

```sh
python -u scripts/queue_selective_scale.py --name a161_write --cases queries/0/0/amp --timed --repeats 3 \
    --sample_seeds 17 --points dense/1/0 t1_codes_first/1/0 t1_codeskv_first/1/0 \
    a1_guided_codesfast_4096_first/1/f25 a1_guided_codesproject_4096_first/1/f25 \
    a1_guided_codesprojectidx_4096_first/1/f25 a1_guided_codesprojectbase_4096_first/1/f25 \
    a1_guided_codesprojectlocal_4096_first/1/f25 a1_guided_codesprojectonly_4096_first/1/f25 \
    a1_guided_codesprojectfloor_4096_first/1/f25 a1_guided_codesprior_4096_first/1/f25 \
    a1_guided_codesposterior_4096_first/1/f25 a1_guided_codesposterioridx_4096_first/1/f25 \
    a1_guided_codesposteriorfloor_4096_first/1/f25 a1_guided_codesdualmemory_4096_first/1/f25 \
    a1_guided_codesproject_4096_first/1/bp1250 a1_guided_codesproject_4096_first/1/f50 \
    a1_guided_codesposterior_4096_first/1/bp1250 a1_guided_codesposterior_4096_first/1/f50 \
    t1_codessample_first/1/f25 t1_codessample_first/1/f35 t1_codessample_first/1/f45 t1_codessample_first/1/f50 \
    t1_codessample_first/1/f55 t1_codessample_first/1/f65 t1_codessample_first/1/f75 t1_codessample_first/1/f85 \
    t1_codessample_first/1/f95
RUNNER=study_selective_restored GPUS=3,4,5,6,7 bash scripts/study_selective.sh a162_restore --profiles 1/4 1/8 \
    1/2 --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs --limit 4096 --inner \
    wide
RUNNER=study_selective_restored GPUS=3,4,5,6,7 bash scripts/study_selective.sh a162_extra --profiles 1/4 1/8 1/2 \
    --sample_seeds 312 873 901 902 903 904 905 906 907 908 --selectors guided floor --encoder first \
    --balance_jobs --limit 4096 --inner wide
RUNNER=study_selective_restored GPUS=1,2 bash scripts/study_selective.sh a162_medium --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs --limit 4096 --inner wide \
    --max_train 16384
RUNNER=study_selective_restored GPUS=1,2 bash scripts/study_selective.sh a162_short --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs --limit 4096 --inner wide \
    --max_train 8192
RUNNER=study_selective_restored GPUS=1,2,3,4,5,6,7 bash scripts/study_selective.sh a162_small --profiles 1/4 1/2 \
    --sample_seeds 17 71 --selectors guided floor --encoder first --small_validation --limit 4096 --inner wide
RUNNER=study_selective_directions GPUS=1,2 bash scripts/study_selective.sh a164_geometry --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors guided --encoder first --balance_jobs --limit 4096 --inner wide
RUNNER=study_selective_support_scale GPUS=1,2 bash scripts/study_selective.sh a165_projection --projections
RUNNER=study_selective_polar GPUS=3,4,5,6,7 bash scripts/study_selective.sh a166_polar --profiles 1/4 1/2 1/8 \
    --sample_seeds 17 71 209 --selectors guided --encoder first --balance_jobs --limit 4096 --inner wide
GPUS=0 bash scripts/profile_selective.sh a167_cost --caps 0 2048 --reps 3 --points t1_codes_first/1/0 \
    a1_guided_codesfast_4096_first/1/f25 a1_guided_codesproject_4096_first/1/f25 \
    a1_guided_codesprojectlocal_4096_first/1/f25 a1_guided_codesprojectonly_4096_first/1/f25 \
    a1_guided_codesposterior_4096_first/1/f25 a1_guided_codesdualmemory_4096_first/1/f25 \
    a1_guided_codesproject_4096_first/1/f50 a1_guided_codesproject_4096_first/1/bp1250
RUNNER=study_selective_shared_bank GPUS=3,4,5,6,7 bash scripts/study_selective.sh a168_share --profiles 1/4 1/2 \
    1/8 --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs --limit 1024 --inner \
    wide
RUNNER=study_selective_shared_bank GPUS=1,2 bash scripts/study_selective.sh a168_medium --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs --limit 1024 --inner wide \
    --max_train 16384
RUNNER=study_selective_shared_bank GPUS=1,2 bash scripts/study_selective.sh a168_short --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs --limit 1024 --inner wide \
    --max_train 8192
python scripts/summarize_selective_path.py --runs st162_restore st162_extra --out st162_floorrawhalf --selector \
    floor --method rawhalf --vs base shallowhalf raworiginal rawrestored rawfold shifthalf dualoriginal \
    dualrestored dualhalf baseblendhalf
python scripts/summarize_selective_path.py --runs st162_restore st162_extra --out st162_floordualhalf --selector \
    floor --method dualhalf --vs base shallowhalf raworiginal rawrestored rawfold rawhalf shifthalf dualoriginal \
    dualrestored baseblendhalf
python scripts/summarize_selective_path.py --runs st162_restore st162_extra --out st162_guidedrawhalf --selector \
    guided --method rawhalf --vs base shallowhalf raworiginal rawrestored rawfold shifthalf dualoriginal \
    dualrestored dualhalf baseblendhalf
python scripts/summarize_selective_path.py --runs st162_restore st162_extra --out st162_guideddualhalf \
    --selector guided --method dualhalf --vs base shallowhalf raworiginal rawrestored rawfold rawhalf shifthalf \
    dualoriginal dualrestored baseblendhalf
```

## 后验和真实行写入的复核（a155–160、a163）

此前“训练只使用合成任务”指跨任务共享模型参数。新增的表内监督学习包括距离、轴、
分裂、浅层标签后验、正则线性投影和校准系数。每张表从该表训练支持重新拟合并计入开销，
没有跨任务保存这些参数。带有表内拟合的模型不能称为零拟合分类器。测试标签只在评分时使用。
a155 的标识为 a155_search_queries，汇总名称为 s155_queries。a156、159 用
`study_selective_fair.py` 汇总，a157、158 用各自脚本，a160 用 `study_selective_anchor.py`。
加上 `--name` 和 `--summary`，例如 a160_extra 和 st160_extra。a163 需要服务器保留
a160 的原始 trace。诊断不在复用中间结果的多臂运行上计算速度比。

```sh
python -u scripts/queue_selective_scale.py --name a155_search --cases queries/0/0/amp --timed --repeats 3 \
    --sample_seeds 17 --points dense/1/0 kv/1/0 t1_codes_first/1/0 t1_codeskv_first/1/0 \
    a1_guided_codesalign_4096_first/1/f25 a1_guided_codeswide_4096_first/1/f25 t1_codessample_first/1/bp1250 \
    t1_codessample_first/1/f25 t1_codessample_first/1/f35 t1_codessample_first/1/f45 \
    t1_codessample_first/1/f50 t1_codessample_first/1/f55 t1_codessample_first/1/f65 \
    t1_codessample_first/1/f75 t1_codessample_first/1/f85 t1_codessample_first/1/f95 \
    a1_guided_codesfast_4096_first/1/bp1250 a1_guided_codessearch_4096_first/1/bp1250 \
    a1_guided_codesfast_4096_first/1/bp1875 a1_guided_codessearch_4096_first/1/bp1875 \
    a1_guided_codesfast_4096_first/1/f25 a1_guided_codessearch_4096_first/1/f25 \
    a1_guided_codesscan_4096_first/1/f25 a1_guided_codessearchidx_4096_first/1/f25 \
    a1_guided_codesfastidx_4096_first/1/f25 a1_guided_codesalignidx_4096_first/1/f25 \
    a1_guided_codesfast_4096_first/1/f50 a1_guided_codessearch_4096_first/1/f50
RUNNER=study_selective_posterior GPUS=3,4,5,6,7 bash scripts/study_selective.sh a156_posterior --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 --inner wide
RUNNER=study_selective_posterior GPUS=3,4,5,6,7 bash scripts/study_selective.sh a156_lite --profiles 1/4 1/8 \
    1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 --inner none
RUNNER=study_selective_support_scale GPUS=1,2 bash scripts/study_selective.sh a157_lengths
RUNNER=study_selective_dual_share GPUS=3,4,5,6,7 bash scripts/study_selective.sh a158_roles --profiles 1/4 1/2 \
    1/8 --sample_seeds 17 71 209 --selectors floor half most guided --encoder first --balance_jobs --limit \
    4096 --inner wide
RUNNER=study_selective_dual_share GPUS=3,4,5,6,7 bash scripts/study_selective.sh a158_extra --profiles 1/4 1/2 \
    1/8 --sample_seeds 312 873 901 902 903 904 905 906 907 908 --selectors floor guided --encoder first \
    --balance_jobs --limit 4096 --inner wide
RUNNER=study_selective_pullback GPUS=0,1,2 bash scripts/study_selective.sh a159_pullback --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 --inner wide
RUNNER=study_selective_probe_free GPUS=0,1,2 bash scripts/study_selective.sh a160_noprobe --profiles 1/4 1/8 \
    1/2 --sample_seeds 17 71 209 --selectors guided half floor --encoder first --balance_jobs --limit 4096 \
    --inner wide
RUNNER=study_selective_probe_free GPUS=3,4,5,6,7 bash scripts/study_selective.sh a160_extra --profiles 1/4 1/8 \
    1/2 --sample_seeds 312 873 901 902 903 904 905 906 907 908 --selectors guided floor --encoder first \
    --balance_jobs --limit 4096 --inner wide
RUNNER=study_selective_probe_free GPUS=0,1,2 bash scripts/study_selective.sh a160_lite --profiles 1/4 1/8 1/2 \
    --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs --limit 4096 --inner none
```

```sh
python scripts/summarize_selective_path.py --runs st160_noprobe st160_extra --out st163_project --selector \
    guided --method alignraw --vs subset baseraw shuffledraw nocolraw liftraw alignblend baseblend
python scripts/summarize_selective_path.py --runs st160_noprobe st160_extra --out st163_blend --selector \
    guided --method alignblend --vs subset baseraw shuffledraw nocolblend liftblend alignraw baseblend
python scripts/summarize_selective_path.py --runs st160_noprobe st160_extra --out st163_floor --selector floor \
    --method aligndual --vs subset baseraw shuffledraw nocoldual liftdual alignraw basedual
python scripts/summarize_selective_path.py --runs st158_roles st158_extra --out st163_roles --selector guided \
    --method alignraw --vs baseraw alignonly baseonly alignlate baselate shallowprior
python scripts/summarize_selective_path.py --runs st158_roles st158_extra --out st163_posterior --selector \
    guided --method alignonly --vs baseraw alignraw baseonly alignlate baselate shallowprior
```

## 选行、隐状态、图重放与树学习器的对照（a150–154）

a150、a151 和 a154 均用 `study_selective_fair.py` 汇总。
a152c、a153 用各自入口的 `--name`、`--summary` 模式汇总。
图重放需要三项修复 174250f、82057d1 中的图内掩码、主机索引和设备长度标量。
本节命令中的名称是原实验目录，复跑要换新名称。

```sh
RUNNER=study_selective_quota_swaps GPUS=3,4,5,6,7 bash scripts/study_selective.sh a150_exchange --profiles 1/4 \
    1/8 1/2 --sample_seeds 17 71 209 --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_quota_swaps GPUS=0,1,2 bash scripts/study_selective.sh a150_extra --profiles 1/4 1/8 \
    1/2 --sample_seeds 312 873 901 902 903 904 905 906 907 908 --encoder first --balance_jobs --limit 4096 \
    --selectors floor safe swap path combined
RUNNER=study_selective_press GPUS=3,4,5,6,7 bash scripts/study_selective.sh a151_ridge --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_press GPUS=3,4,5,6,7 bash scripts/study_selective.sh a151_light --profiles 1/4 1/8 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 --local --ridge .25
RUNNER=study_selective_press GPUS=3,4,5,6,7 bash scripts/study_selective.sh a151_extra --profiles 1/4 1/2 \
    --sample_seeds 312 873 901 902 903 904 905 906 907 908 --selectors floor --encoder first --balance_jobs \
    --limit 4096
RUNNER=study_selective_query_graph GPUS=3,4,5,6,7 bash scripts/study_selective.sh a152c_cache
RUNNER=study_selective_distinct_ivf GPUS=0,1,2 bash scripts/study_selective.sh a153_search --profiles 1/4 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_tree_control GPUS=0,1,2 bash scripts/study_selective.sh a154_control --profiles 1/4 \
    --sample_seeds 17 --selectors floor --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_tree_control GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a154_extra --profiles \
    1/4 1/2 1/8 --sample_seeds 71 209 312 873 --selectors floor --encoder first --balance_jobs --limit 4096
```

## 复核记忆路径、表示写入和端到端耗时（a140–149）

下列命令按组独立运行，前一组退出后才使用相同显卡。st148_path 使用合并前已校验的 st141_path 和 st141_extra。

```sh
python -u scripts/queue_selective_scale.py --name a140_deploy --cases queries/0/0/amp --timed --repeats 3 \
    --sample_seeds 17 --points dense/1/0 kv/1/0 t1_codes_first/1/0 t1_codeskv_first/1/0 \
    a1_guided_codes_4096_first/1/f25 a1_guided_codesdistinct_4096_first/1/f25 \
    a1_guided_codesmass_4096_first/1/f25 a1_guided_codeslow_4096_first/1/f25 \
    a1_guided_codestree_4096_first/1/f25 a1_guided_codesalign_4096_first/1/f25 \
    a1_guided_codeswide_4096_first/1/f25 a1_guided_codeslong_4096_first/1/f25 \
    a1_guided_codeseager_4096_first/1/f25 a1_guided_codesalignidx_4096_first/1/f25 \
    a1_guided_codesalign_4096_first/1/bp1250 a1_guided_codesalignidx_4096_first/1/bp1250 \
    a1_guided_codeswide_4096_first/1/bp1250 a1_guided_codesalign_4096_first/1/f50 \
    a1_guided_codesalignidx_4096_first/1/f50 a1_guided_codeswide_4096_first/1/f50 \
    t1_codessample_first/1/bp1250 t1_codessample_first/1/f25 t1_codessample_first/1/f35 \
    t1_codessample_first/1/f45 t1_codessample_first/1/f50 t1_codessample_first/1/f55 \
    t1_codessample_first/1/f65 t1_codessample_first/1/f75 t1_codessample_first/1/f85 \
    t1_codessample_first/1/f95
python -u scripts/queue_selective_scale.py --name a140_resident --devices 0 1 2 --cases queries/0/0/amp \
    --timed --preloaded --repeats 3 --sample_seeds 17 --points dense/1/0 kv/1/0 t1_codes_first/1/0 \
    t1_codeskv_first/1/0 a1_guided_codesalign_4096_first/1/bp1250 a1_guided_codesalignidx_4096_first/1/bp1250 \
    a1_guided_codesalign_4096_first/1/f25 a1_guided_codesalignidx_4096_first/1/f25 \
    a1_guided_codesalign_4096_first/1/f50 a1_guided_codesalignidx_4096_first/1/f50 \
    a1_guided_codesdistinct_4096_first/1/f25 t1_codessample_first/1/bp1250 t1_codessample_first/1/f25 \
    t1_codessample_first/1/f35 t1_codessample_first/1/f45 t1_codessample_first/1/f50 \
    t1_codessample_first/1/f55 t1_codessample_first/1/f65 t1_codessample_first/1/f75 \
    t1_codessample_first/1/f85 t1_codessample_first/1/f95 t1_codesimpact_first/1/bp1250 \
    t1_codesimpact_first/1/f25 t1_codesimpact_first/1/f35 t1_codesimpact_first/1/f45 \
    t1_codesimpact_first/1/f50 t1_codesimpact_first/1/f55 t1_codesimpact_first/1/f65 \
    t1_codesimpact_first/1/f75 t1_codesimpact_first/1/f85 t1_codesimpact_first/1/f95
GPUS=1,2 bash scripts/profile_selective.sh a140_cost --caps 2048 0 --reps 3 --points t1_codes_first/1/0 \
    a1_guided_codes_4096_first/1/f25 a1_guided_codesdistinct_4096_first/1/f25 \
    a1_guided_codesalign_4096_first/1/f25 a1_guided_codeswide_4096_first/1/f25 \
    a1_guided_codesalign_4096_first/1/bp1250 a1_guided_codesalign_4096_first/1/f50
python -u scripts/queue_selective_scale.py --name a140_cached --devices 0 1 2 --cases tiny/0/64/amp \
    small/0/2048/amp --timed --preloaded --repeats 3 --sample_seeds 17 --points kv/1/0 t1_codeskv_first/1/0 \
    a1_guided_codesidx_4096_first/1/f25 a1_guided_codesalignidx_4096_first/1/bp1250 \
    a1_guided_codesalignidx_4096_first/1/f25 a1_guided_codesalignidx_4096_first/1/f50
RUNNER=study_selective_path GPUS=3,4,5,6,7 bash scripts/study_selective.sh a141_path --profiles 1/4 1/8 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_path GPUS=3,4,5,6,7 bash scripts/study_selective.sh a141_extra --profiles 1/4 1/8 1/2 \
    --sample_seeds 312 873 901 902 903 904 905 906 907 908 --selectors floor --encoder first --balance_jobs \
    --limit 4096
RUNNER=study_selective_path GPUS=1,2 bash scripts/study_selective.sh a141_wide --profiles 1/4 1/8 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 --budget wide
RUNNER=study_selective_path GPUS=0,1,2 bash scripts/study_selective.sh a141_select --profiles 1/4 1/8 1/2 \
    --sample_seeds 17 71 209 --selectors impact sample guided --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_contrast GPUS=3,4,5,6,7 bash scripts/study_selective.sh a142_contrast --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_contrast GPUS=3,4,5,6,7 bash scripts/study_selective.sh a142_axis --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 --source axis
RUNNER=study_selective_rank_codes GPUS=3,4,5,6,7 bash scripts/study_selective.sh a143_codes --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_intervention GPUS=3,4,5,6,7 bash scripts/study_selective.sh a144_write --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_intervention GPUS=3,4,5,6,7 bash scripts/study_selective.sh a144_gain --profiles 1/4 \
    1/8 1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 --gain 1.5
RUNNER=study_selective_intervention GPUS=3,4,5,6,7 bash scripts/study_selective.sh a144_labels --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 --target labels
RUNNER=study_selective_intervention GPUS=3,4,5,6,7 bash scripts/study_selective.sh a144_posterior --profiles \
    1/4 1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 --target \
    posterior
RUNNER=study_selective_histogram GPUS=1,2 bash scripts/study_selective.sh a145b_histogram
RUNNER=study_selective_tangent GPUS=3,4,5,6,7 bash scripts/study_selective.sh a146_move --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_tangent GPUS=3,4,5,6,7 bash scripts/study_selective.sh a146_local --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 --local
RUNNER=study_selective_tree_budget GPUS=3,4,5,6,7 bash scripts/study_selective.sh a147_budget --profiles 1/4 \
    1/8 1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_tree_budget GPUS=3,4,5,6,7 bash scripts/study_selective.sh a147_extra --profiles 1/4 \
    1/8 1/2 --sample_seeds 312 873 901 902 903 904 905 906 907 908 --selectors floor --encoder first \
    --balance_jobs --limit 4096
python scripts/summarize_selective_path.py --runs st141_path st141_extra --out st148_path --selector floor \
    --method both --vs subset input output wronginput wrongoutput wrongboth shallowboth shallowplain shallowN \
    fullboth fullplain notree noreplay counts countsout
RUNNER=study_selective_address GPUS=0,1,2 bash scripts/study_selective.sh a149_address --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096
```

## 设备端变换、重复地址及定点树对照

```sh
python -u scripts/queue_selective_scale.py --name a132_device --cases queries/0/0/amp --timed --repeats 3 \
    --sample_seeds 17 --points dense/1/0 kv/1/0 t1_dense_first/1/0 t1_codes_first/1/0 t1_codeskv_first/1/0 \
    t1_kv_first/1/0 t1_device_first/1/0 a1_guided_hybrid_4096_first/1/f25 a1_guided_device_4096_first/1/f25 \
    a1_guided_codes_4096_first/1/bp1250 a1_guided_codesidx_4096_first/1/bp1250 \
    a1_guided_codes_4096_first/1/f25 a1_guided_codesidx_4096_first/1/f25 a1_guided_codes_4096_first/1/f50 \
    a1_guided_codesidx_4096_first/1/f50 t1_codessample_first/1/bp1250 t1_codessample_first/1/f25 \
    t1_codessample_first/1/f35 t1_codessample_first/1/f45 t1_codessample_first/1/f50 \
    t1_codessample_first/1/f55 t1_codessample_first/1/f65 t1_codessample_first/1/f75 \
    t1_codessample_first/1/f85
GPUS=1,2 bash scripts/profile_selective.sh a132_cost --caps 2048 0 --reps 3 --points t1_codes_first/1/0 \
    t1_codessample_first/1/f25 a1_guided_codesraw_4096_first/1/f25 a1_guided_codes_4096_first/1/bp1250 \
    a1_guided_codes_4096_first/1/f25 a1_guided_codes_4096_first/1/f50
python -u scripts/queue_selective_scale.py --name a132_resident --cases queries/0/0/amp --timed --preloaded \
    --repeats 3 --sample_seeds 17 --points dense/1/0 kv/1/0 t1_codes_first/1/0 t1_codeskv_first/1/0 \
    a1_guided_codes_4096_first/1/bp1250 a1_guided_codesidx_4096_first/1/bp1250 \
    a1_guided_codes_4096_first/1/f25 a1_guided_codesidx_4096_first/1/f25 a1_guided_codes_4096_first/1/f50 \
    a1_guided_codesidx_4096_first/1/f50 t1_codessample_first/1/bp1250 t1_codessample_first/1/f25 \
    t1_codessample_first/1/f35 t1_codessample_first/1/f45 t1_codessample_first/1/f50 \
    t1_codessample_first/1/f55 t1_codessample_first/1/f65 t1_codessample_first/1/f75 \
    t1_codessample_first/1/f85 t1_codesimpact_first/1/bp1250 t1_codesimpact_first/1/f25 \
    t1_codesimpact_first/1/f35 t1_codesimpact_first/1/f45 t1_codesimpact_first/1/f50 \
    t1_codesimpact_first/1/f55 t1_codesimpact_first/1/f65 t1_codesimpact_first/1/f75 \
    t1_codesimpact_first/1/f85
RUNNER=study_selective_multiplicity GPUS=1,2 bash scripts/study_selective.sh a114b_runs
RUNNER=study_selective_ties GPUS=3,4,5,6,7 bash scripts/study_selective.sh a133_ties --profiles 1/4 1/8 1/2 \
    --sample_seeds 17 71 209 312 873 --selectors floor2048 --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_ties GPUS=3,4,5,6,7 bash scripts/study_selective.sh a133_extra --profiles 1/4 1/8 1/2 \
    --sample_seeds 901 902 903 904 905 906 907 908 --selectors floor2048 --encoder first --balance_jobs \
    --limit 4096
RUNNER=study_selective_boost GPUS=3,4,5,6,7 bash scripts/study_selective.sh a134_boost --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor2048 --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_boost GPUS=3,4,5,6,7 bash scripts/study_selective.sh a134_deep --profiles 1/4 1/8 1/2 \
    --sample_seeds 17 71 209 --selectors floor2048 --encoder first --balance_jobs --limit 4096 --stages 4 16 \
    48 --depth 7 --rate 0.25 --sample 16384 --bins 64 --channels base guided shuffle
RUNNER=study_selective_boost GPUS=1,2 bash scripts/study_selective.sh a134_extra --profiles 1/4 1/8 1/2 \
    --sample_seeds 312 873 901 902 903 904 905 906 907 908 --selectors floor2048 --encoder first \
    --balance_jobs --limit 4096 --stages 4 16 48 --depth 7 --rate 0.25 --sample 16384 --bins 64 --channels \
    base guided
RUNNER=study_selective_conditional GPUS=3,4,5,6,7 bash scripts/study_selective.sh a135_gate --profiles 1/4 1/8 \
    1/2 --sample_seeds 17 71 209 312 873 --selectors floor2048 --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_leaf GPUS=3,4,5,6,7 bash scripts/study_selective.sh a136_leaf --profiles 1/4 1/8 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_leaf GPUS=3,4,5,6,7 bash scripts/study_selective.sh a136_extra --profiles 1/4 1/8 1/2 \
    --sample_seeds 312 873 901 902 903 904 905 906 907 908 --selectors floor --encoder first --balance_jobs \
    --limit 4096
RUNNER=study_selective_leaf GPUS=1,2,3 bash scripts/study_selective.sh a136_low --profiles 1/4 1/8 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 --depth 6 --bins 32 \
    --sample 8192 --stages 2 6 16 --rate 0.35
RUNNER=study_selective_leaf GPUS=1,2 bash scripts/study_selective.sh a136_wide --profiles 1/4 1/8 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 --depth 8 --bins \
    128 --stages 4 12 32 --rate 0.30
RUNNER=study_selective_leaf GPUS=4,5,6,7 bash scripts/study_selective.sh a136_long --profiles 1/4 1/8 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 --stages 8 32 96 \
    --rate 0.2
RUNNER=study_selective_leaf GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a136_small --profiles 1/4 1/2 \
    --sample_seeds 17 71 --selectors floor --encoder first --small_validation --limit 4096
RUNNER=study_selective_latency GPUS=3,4,5,6,7 bash scripts/study_selective.sh a137_latency
RUNNER=study_selective_graph GPUS=0 bash scripts/study_selective.sh a138_graph
RUNNER=study_selective_tree_precision GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a139_precision
```

## 短表压力、种子、列序与预处理（a124 补充、a127–131）

a124、a127、a129 用 study_selective_anchor.py 汇总，a130–131 用 study_selective_device.py。

```sh
RUNNER=study_selective_attribution GPUS=1,2,3,4,5,6,7 bash scripts/study_selective.sh a124_small --profiles \
    1/4 1/2 --sample_seeds 17 71 --selectors floor --encoder first --small_validation --limit 4096
RUNNER=study_selective_innovation GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a127_extra --profiles \
    1/4 1/8 1/2 --sample_seeds 901 902 903 904 905 906 907 908 --selectors floor2048 --encoder first \
    --balance_jobs --limit 4096
python -u scripts/queue_selective_scale.py --name a128_resident --cases queries/0/0/amp --timed --preloaded \
    --repeats 3 --sample_seeds 17 --points dense/1/0 kv/1/0 repr/1/0 t1_dense_first/1/0 t1_kv_first/1/0 \
    a1_guided_hybrid_4096_first/1/bp1250 a1_guided_hybrididx_4096_first/1/bp1250 \
    a1_guided_hybrid_4096_first/1/f25 a1_guided_hybrididx_4096_first/1/f25 a1_guided_hybrid_4096_first/1/f50 \
    a1_guided_hybrididx_4096_first/1/f50 t1_sample_first/1/bp1250 t1_sample_first/1/f25 t1_sample_first/1/f35 \
    t1_sample_first/1/f45 t1_sample_first/1/f55 t1_sample_first/1/f65 t1_sample_first/1/f75 \
    t1_sample_first/1/f85
RUNNER=study_selective_permutation GPUS=1,2,3,4,5,6,7 bash scripts/study_selective.sh a129_c131 --profiles 1/4 \
    1/8 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 --column_seed \
    131
RUNNER=study_selective_permutation GPUS=1,2,3,4,5,6,7 bash scripts/study_selective.sh a129_c714 --profiles 1/4 \
    1/8 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 --column_seed \
    714
RUNNER=study_selective_permutation GPUS=1,2,3,4,5,6,7 bash scripts/study_selective.sh a129_labels --profiles \
    1/4 1/8 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 \
    --class_seed 99
RUNNER=study_selective_permutation GPUS=1,2,3,4,5,6,7 bash scripts/study_selective.sh a129_both --profiles 1/4 \
    1/8 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 --column_seed \
    311 --class_seed 311
RUNNER=study_selective_device GPUS=1,2,3,4,5,6,7 bash scripts/study_selective.sh a130_device
RUNNER=study_selective_device GPUS=1,2,3,4,5,6,7 bash scripts/study_selective.sh a131_device
```

## 独立计时及固定行归因（a123–127）

a123_hybrid_queries 用 summarize_selective_scale.py 及 match_selective_scale.py 汇总。
a124 使用 study_selective_fair.py，a125–127 使用 study_selective_anchor.py。
同名命令输出禁止复用。不同预算独立留出和选行。a127 的种子变化仅作重复性检查。

```sh
python -u scripts/queue_selective_scale.py --name a123_hybrid --cases queries/0/0/amp --timed --repeats 3 \
    --sample_seeds 17 --points dense/1/0 kv/1/0 t1_dense_first/1/0 t1_kv_first/1/0 t1_sample_first/1/f25 \
    t1_sample_first/1/f35 t1_sample_first/1/f40 t1_sample_first/1/f50 t1_sample_first/1/f60 \
    t1_sample_first/1/f70 t1_sample_first/1/f80 t1_sample_first/1/f90 t1_impact_first/1/f25 \
    t1_impact_first/1/f35 t1_impact_first/1/f40 t1_impact_first/1/f50 t1_impact_first/1/f60 \
    t1_impact_first/1/f70 t1_impact_first/1/f80 t1_impact_first/1/f90 a1_guided_floor_4096_first/1/f25 \
    a1_guided_hybrid_4096_first/1/f25 a1_guided_hybrididx_4096_first/1/f25 a1_guided_normal_4096_first/1/f25 \
    a1_guided_hybridbase_4096_first/1/f25 a1_guided_floorraw_4096_first/1/f25 \
    a1_guided_subsetraw_4096_first/1/f25 a1_guided_floor_4096_first/1/f50 a1_guided_hybrid_4096_first/1/f50 \
    a1_guided_hybrididx_4096_first/1/f50 a1_guided_normal_4096_first/1/f50 \
    a1_guided_hybridbase_4096_first/1/f50 a1_guided_floorraw_4096_first/1/f50 \
    a1_guided_subsetraw_4096_first/1/f50
RUNNER=study_selective_attribution GPUS=4,5,6,7 bash scripts/study_selective.sh a124_attr --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 312 873 --selectors floor --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_attribution GPUS=4,5,6,7 bash scripts/study_selective.sh a124_low --profiles 1/8 1/16 \
    --sample_seeds 17 71 209 312 873 --selectors floor --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_attribution GPUS=4,5,6,7 bash scripts/study_selective.sh a124_sel --profiles 1/4 1/8 \
    --sample_seeds 17 71 209 312 873 --selectors sample impact guided --encoder first --balance_jobs --limit \
    4096
RUNNER=study_selective_attribution GPUS=4,5,6,7 bash scripts/study_selective.sh a124_p512 --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 512
RUNNER=study_selective_attribution GPUS=4,5,6,7 bash scripts/study_selective.sh a124_p1024 --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 1024
RUNNER=study_selective_attribution GPUS=4,5,6,7 bash scripts/study_selective.sh a124_p2048 --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 2048
RUNNER=study_selective_attribution GPUS=4,5,6,7 bash scripts/study_selective.sh a124_p8192 --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 8192
RUNNER=study_selective_branches GPUS=1,2,3 bash scripts/study_selective.sh a125_branches --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor2048 --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_oblique GPUS=1,2,3 bash scripts/study_selective.sh a126_oblique --profiles 1/4 1/8 \
    --sample_seeds 17 71 209 --selectors floor2048 --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_innovation GPUS=1,2,3 bash scripts/study_selective.sh a127_diff --profiles 1/4 1/8 1/2 \
    --sample_seeds 17 71 209 312 873 --selectors floor2048 --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_innovation GPUS=1,2,3 bash scripts/study_selective.sh a127_s131 --profiles 1/4 1/8 1/2 \
    --sample_seeds 17 71 209 --selectors floor2048 --encoder first --balance_jobs --limit 4096 --seed 131
RUNNER=study_selective_innovation GPUS=1,2,3 bash scripts/study_selective.sh a127_s714 --profiles 1/4 1/8 1/2 \
    --sample_seeds 17 71 209 --selectors floor2048 --encoder first --balance_jobs --limit 4096 --seed 714
```

## 从采样到跨视图的补充复现命令（a110_low、a111–117）

用同名研究脚本执行 --summary。a115 必须用 study_selective_projection.py 汇总以检查
查询额外读到的键值数。a117 为不计时的预筛，四个视图对照与单视图参照分别配对。

```sh
RUNNER=study_selective_duplicates GPUS=2,3,4,5,6,7 bash scripts/study_selective.sh a110_low --profiles 1/8 \
    1/16 --sample_seeds 17 71 209 312 873 --selectors guided --encoder first --balance_jobs --limit 4096 \
    --modes axis gated shuffle
RUNNER=study_selective_systematic GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a111_order --profiles \
    1/4 1/2 --sample_seeds 17 71 209 --selectors sample guided equal level local geometry linear gateequal \
    gatelevel gatelocal gategeometry gatelinear --encoder first --balance_jobs --limit 4096
python -u scripts/queue_selective_scale.py --name a112_repeat --cases queries/0/0/amp native/0/2048/amp \
    --timed --repeats 3 --sample_seeds 17 --points dense/1/0 kv/1/0 t1_dense_first/1/0 t1_kv_first/1/0 \
    t1_sample_first/1/f25 t1_sample_first/1/f35 t1_sample_first/1/f40 t1_sample_first/1/f50 \
    t1_sample_first/1/f60 t1_sample_first/1/f70 t1_sample_first/1/f80 t1_sample_first/1/f90 \
    t1_impact_first/1/f25 t1_impact_first/1/f35 t1_impact_first/1/f40 t1_impact_first/1/f50 \
    t1_impact_first/1/f60 t1_impact_first/1/f70 t1_impact_first/1/f80 t1_impact_first/1/f90 \
    a1_guided_input_4096_first/1/f25 a1_guided_repeats_4096_first/1/f25 a1_guided_repeatsidx_4096_first/1/f25 \
    a1_guided_input_4096_first/1/f35 a1_guided_repeats_4096_first/1/f35 a1_guided_repeatsidx_4096_first/1/f35 \
    a1_guided_input_4096_first/1/f50 a1_guided_repeats_4096_first/1/f50 a1_guided_repeatsidx_4096_first/1/f50 \
    a1_guided_repeatsraw_4096_first/1/f25
GPUS=0,1,2,3,4,5,6,7 bash scripts/profile_selective.sh a112_cost --caps 2048 0 --reps 3 --points \
    t1_dense_first/1/0 a1_guided_hold_4096_first/1/f25 a1_guided_repeatsraw_4096_first/1/f25 \
    a1_guided_conditional_4096_first/1/f25 a1_guided_repeats_4096_first/1/f25 \
    a1_guided_repeats_4096_first/1/f50
RUNNER=study_selective_rank_moments GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a113_moments \
    --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors guided --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_multiplicity GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a114_runs
RUNNER=study_selective_projection GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a115_query --profiles \
    1/4 1/2 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 32768 \
    --max_test 4096
RUNNER=study_selective_floor GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a116_floor --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 312 873 --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_floor GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a116_low --profiles 1/8 1/16 \
    --selectors guided floor512 floor2048 --sample_seeds 17 71 209 312 873 --encoder first --balance_jobs \
    --limit 4096
RUNNER=study_selective_floor GPUS=1,2,3,4,5,6,7 bash scripts/study_selective.sh a116_small --profiles 1/4 1/2 \
    --sample_seeds 17 71 --encoder first --small_validation --selectors guided floor32 floor128 floor2048 \
    --limit 4096
RUNNER=study_selective_floor GPUS=1,2,3,4,5,6,7 bash scripts/study_selective.sh a116_diagonal --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 312 873 --encoder first --balance_jobs --selectors guided floor2048 --adapt 0 \
    --limit 4096
python -u scripts/queue_selective_scale.py --name a117_views --cases pilot/32768/4096/amp --sample_seeds 17 71 \
    209 --points dense/1/0 av_first/1/0 dense/4/0 av_first/4/0 a1_guided_repeats_4096_first/1/f25 \
    a1_guided_repeats_4096_first/1/f50 am_guided_repeats_4096_first/4/f12 ash_guided_repeats_4096_first/4/f12 \
    am_sample_repeats_4096_first/4/f12 acy_sample_repeats_4096_first/4/f12 acy_sample_hold_4096_first/4/f12 \
    am_guided_repeatsraw_4096_first/4/f12 am_guided_repeats_4096_first/4/f25 \
    ash_guided_repeats_4096_first/4/f25 am_sample_repeats_4096_first/4/f25 acy_sample_repeats_4096_first/4/f25 \
    acy_sample_hold_4096_first/4/f25 am_guided_repeatsraw_4096_first/4/f25 am_guided_repeats_4096_first/4/f50 \
    ash_guided_repeats_4096_first/4/f50 am_sample_repeats_4096_first/4/f50 acy_sample_repeats_4096_first/4/f50 \
    acy_sample_hold_4096_first/4/f50 am_guided_repeatsraw_4096_first/4/f50
```

## 类别与检索的补充复现命令（a118–122）

a119 用 study_selective_tail.py 汇总。其余用 study_selective_anchor.py 汇总。
a120b 为修正显存问题后的复跑，不能把首次失败的 a120_prior 混入汇总。

```sh
RUNNER=study_selective_allocation GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a118_power --profiles \
    1/4 1/2 --sample_seeds 17 71 209 312 873 --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_tail GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a119_tail
RUNNER=study_selective_prior GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a120b_prior --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors floor2048 --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_metric GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a121_metric --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors floor2048 --encoder first --balance_jobs --limit 4096
RUNNER=study_selective_occupancy GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a122_occupancy \
    --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors floor2048 --encoder first --balance_jobs --limit \
    4096
```

## 单库留一、标签来源和单视图成本（a169–175）

同前在独立部署目录运行。按完整运行名保存原始输出。若复跑改名，同步替换汇总中的输入名称。
标签来源的配对审核将 3 个种子与另外 10 个不重复种子合并，只接受活跃行签名相同的观测。

```sh
python -u scripts/queue_selective_scale.py --name a169_cross --cases queries/0/0/amp --timed --repeats 3 \
    --sample_seeds 17 --points dense/1/0 t1_codes_first/1/0 t1_codeskv_first/1/0 \
    a1_guided_codesfast_4096_first/1/f25 a1_guided_codescross_4096_first/1/f25 \
    a1_guided_codescrossshift_4096_first/1/f25 a1_guided_codescrossblend_4096_first/1/f25 \
    a1_guided_codescrossblendidx_4096_first/1/f25 a1_guided_codescrossbase_4096_first/1/f25 \
    a1_guided_codescrossfree_4096_first/1/f25 a1_guided_codescrossmix_4096_first/1/f25 \
    a1_guided_codesmix_4096_first/1/f25 a1_guided_codescrosslocal_4096_first/1/f25 \
    a1_guided_codescrossbare_4096_first/1/f25 a1_guided_codesproject_4096_first/1/f25 \
    a1_guided_codescrossblend_4096_first/1/bp1250 a1_guided_codescrossblend_4096_first/1/f50 \
    a1_guided_codescrossmix_4096_first/1/f50 t1_codessample_first/1/f25 t1_codessample_first/1/f35 \
    t1_codessample_first/1/f45 t1_codessample_first/1/f50 t1_codessample_first/1/f55 \
    t1_codessample_first/1/f65 t1_codessample_first/1/f75 t1_codessample_first/1/f85 \
    t1_codessample_first/1/f95
python scripts/summarize_selective_scale.py --runs a169_cross_queries --out s169_queries --references \
    dense/1/0 t1_codes_first/1/0 t1_codeskv_first/1/0 a1_guided_codesfast_4096_first/1/f25
python scripts/match_selective_scale.py --runs a169_cross_queries --out matched_169
RUNNER=study_selective_exclusion GPUS=3,4,5,6,7 bash scripts/study_selective.sh a170_delete --profiles 1/4 1/2 \
    1/8 --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs --limit 4096 --inner \
    wide
python scripts/study_selective_exclusion.py --name a170_delete --summary st170_delete
RUNNER=study_selective_exclusion GPUS=1,2 bash scripts/study_selective.sh a170_medium --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs --limit 4096 --inner wide \
    --max_train 16384
python scripts/study_selective_exclusion.py --name a170_medium --summary st170_medium
RUNNER=study_selective_exclusion GPUS=1,2 bash scripts/study_selective.sh a170_short --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs --limit 4096 --inner wide \
    --max_train 8192
python scripts/study_selective_exclusion.py --name a170_short --summary st170_short
RUNNER=study_selective_prevalence GPUS=3,4,5,6,7 bash scripts/study_selective.sh a171_count --profiles 1/4 1/2 \
    1/8 --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs --limit 4096 --inner \
    wide
python scripts/study_selective_prevalence.py --name a171_count --summary st171_count
RUNNER=study_selective_prevalence GPUS=1,2 bash scripts/study_selective.sh a171_medium --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs --limit 4096 --inner wide \
    --max_train 16384
python scripts/study_selective_prevalence.py --name a171_medium --summary st171_medium
RUNNER=study_selective_prevalence GPUS=1,2 bash scripts/study_selective.sh a171_short --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs --limit 4096 --inner wide \
    --max_train 8192
python scripts/study_selective_prevalence.py --name a171_short --summary st171_short
RUNNER=study_selective_label_source GPUS=3,4,5,6,7 bash scripts/study_selective.sh a172_source --profiles 1/4 \
    1/2 1/8 --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs --limit 4096 \
    --inner wide
python scripts/study_selective_label_source.py --name a172_source --summary st172_source
RUNNER=study_selective_label_source GPUS=5,6,7 bash scripts/study_selective.sh a172_extra --profiles 1/4 1/2 \
    1/8 --sample_seeds 312 873 901 902 903 904 905 906 907 908 --selectors guided floor --encoder first \
    --balance_jobs --limit 4096 --inner wide
python scripts/study_selective_label_source.py --name a172_extra --summary st172_extra
python scripts/summarize_selective_path.py --runs st172_source st172_extra --out st172_floortruebothraw \
    --selector floor --method truebothraw --vs nonebase truebase trueactiveraw truesizeraw trueomittedraw \
    truewrongraw nonebothraw nullwrongraw truebothshift truebothdual
python scripts/summarize_selective_path.py --runs st172_source st172_extra --out st172_floortruebothdual \
    --selector floor --method truebothdual --vs nonefixed truefixed trueactivedual truesizedual \
    trueomitteddual truewrongdual nonebothdual nullwrongdual truebothonly truebothshift shallowboth
python scripts/summarize_selective_path.py --runs st172_source st172_extra --out st172_guidedtruebothraw \
    --selector guided --method truebothraw --vs nonebase truebase trueactiveraw truesizeraw trueomittedraw \
    truewrongraw nonebothraw nullwrongraw truebothshift truebothdual
python scripts/summarize_selective_path.py --runs st172_source st172_extra --out st172_guidedtruebothdual \
    --selector guided --method truebothdual --vs nonefixed truefixed trueactivedual truesizedual \
    trueomitteddual truewrongdual nonebothdual nullwrongdual truebothonly truebothshift shallowboth
```

生产代码选项 `cross_read="loo"` 对应单库，`prior_shift="both"` 分别修正深层和浅层先验。
按表上限的计时保留原生查询，不与固定查询数结果合并。

```sh
python -u scripts/queue_selective_scale.py --name a173_one --cases queries/0/0/amp --timed --repeats 3 \
    --sample_seeds 17 --devices 0 3 4 --points dense/1/0 t1_codes_first/1/0 t1_codeskv_first/1/0 \
    a1_guided_codescrossblend_4096_first/1/f25 a1_guided_codescrossboth_4096_first/1/f25 \
    a1_guided_codescrossbothidx_4096_first/1/f25 a1_guided_codesloo_4096_first/1/f25 \
    a1_guided_codeslooshift_4096_first/1/f25 a1_guided_codeslooblend_4096_first/1/f25 \
    a1_guided_codeslooboth_4096_first/1/f25 a1_guided_codesloobothidx_4096_first/1/f25 \
    a1_guided_codesloobase_4096_first/1/f25 a1_guided_codesloolocal_4096_first/1/f25 \
    a1_guided_codesloolow_4096_first/1/f25 a1_guided_codeslooboth_4096_first/1/bp1250 \
    a1_guided_codeslooboth_4096_first/1/f50 a1_guided_codeslooshift_4096_first/1/f50 \
    t1_codessample_first/1/f25 t1_codessample_first/1/f35 t1_codessample_first/1/f45 \
    t1_codessample_first/1/f50 t1_codessample_first/1/f55 t1_codessample_first/1/f65 \
    t1_codessample_first/1/f75 t1_codessample_first/1/f85 t1_codessample_first/1/f95
python scripts/summarize_selective_scale.py --runs a173_one_queries --out s173_queries --references dense/1/0 \
    t1_codes_first/1/0 t1_codeskv_first/1/0 a1_guided_codescrossblend_4096_first/1/f25
python scripts/match_selective_scale.py --runs a173_one_queries --out matched_173
python -u scripts/queue_selective_scale.py --name a173_caps --cases small/8192/0/amp medium/16384/0/amp \
    long/32768/0/amp --timed --repeats 3 --sample_seeds 17 --devices 1 2 --points dense/1/0 t1_codes_first/1/0 \
    t1_codeskv_first/1/0 a1_guided_codeslooboth_4096_first/1/f25 a1_guided_codesloobothidx_4096_first/1/f25 \
    a1_guided_codesloo_4096_first/1/f25 a1_guided_codeslooshift_4096_first/1/f25 \
    a1_guided_codesloolocal_4096_first/1/f25 a1_guided_codesloolow_4096_first/1/f25 \
    a1_guided_codeslooboth_4096_first/1/bp1250 a1_guided_codeslooboth_4096_first/1/f50 \
    a1_guided_codesfast_4096_first/1/f25 a1_guided_codescrossboth_4096_first/1/f25 \
    a1_guided_codesproject_4096_first/1/f25 t1_codessample_first/1/f25 t1_codessample_first/1/f50 \
    t1_codessample_first/1/f75 t1_codessample_first/1/f90 t1_codessample_first/1/f95
python scripts/summarize_selective_scale.py --runs a173_caps_small --out s173caps_small --references dense/1/0 \
    t1_codes_first/1/0 t1_codeskv_first/1/0
python scripts/summarize_selective_scale.py --runs a173_caps_medium --out s173caps_medium --references \
    dense/1/0 t1_codes_first/1/0 t1_codeskv_first/1/0
python scripts/summarize_selective_scale.py --runs a173_caps_long --out s173caps_long --references dense/1/0 \
    t1_codes_first/1/0 t1_codeskv_first/1/0
python scripts/match_selective_scale.py --runs a173_caps_small a173_caps_medium a173_caps_long --out \
    matched_173caps
RUNNER=study_selective_channels GPUS=1,2 bash scripts/study_selective.sh a174_channels --profiles 1/4 1/8 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --limit 4096 --inner wide
python scripts/study_selective_channels.py --name a174_channels --summary st174_channels
RUNNER=study_selective_reserve GPUS=3,4 bash scripts/study_selective.sh a175_candidates --profiles 1/4 1/8 \
    --sample_seeds 17 71 209 --encoder first --balance_jobs --limit 4096 --inner wide
python scripts/study_selective_reserve.py --name a175_candidates --summary st175_candidates
```

## 同一批真实行的可学习门控、资源与检索项（a176–181）

先准备长先验的 `rars_long02_rows` 及其对应原始先验。服务器缓存放在
`/data/yzk/tableicl/graph_enc/rars_<缓存名>`。每次训练使用独立且不存在的目录，
运行前确认已取得训练授权。a176_gate 是早先中断的残留缓存，
下列命令明确使用通过校验的 a176b_gate。复跑需要同时更换输入、输出和下游权重名称。
先验证 2 步，再运行短训与真实迁移。不要重用 checkpoint 目录。非交互运行用 tmux。

```sh
GPUS=0 bash scripts/cache_selective_gate.sh a176_smoke 1 1
GPUS=0,3,4,5,6,7 bash scripts/cache_selective_gate.sh a176b_gate 192 6
GPUS=1,2 CACHE=a176_smoke STEPS=2 VAL_STEPS=1 bash scripts/train_selective_gate.sh a177_smoke 0 0
GPUS=0,1,2,3,4,5,6,7 CACHE=a176b_gate STEPS=192 SAVE=96 VAL_STEPS=6 bash scripts/train_selective_gate.sh \
    a177_gate 0 0
GPUS=0,1,2,3,4,5,6,7 CACHE=a176b_gate STEPS=192 SAVE=96 VAL_STEPS=6 bash scripts/train_selective_gate.sh \
    a177_joint 2 0.1
```

`a178_test` 使用四个冻结快照。以实际调用的 ICL 副本核算全部深层行。
对齐同 ID 和空探针后复核成对收益。a179 仅用随机数据，a180 和 a181 只使用开发表。

```sh
RUNNER=study_selective_gate GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a178_test --profiles 1/4 1/2 \
    1/8 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --grid --weights \
    a177_gate/96 a177_gate/192 a177_joint/96 a177_joint/192
python scripts/study_selective_gate.py --name a178_test --summary st178_test
RUNNER=study_selective_gate GPUS=4,5,6,7 bash scripts/study_selective.sh a178_medium --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --weights a177_gate/192 \
    a177_joint/192 --max_train 16384
python scripts/study_selective_gate.py --name a178_medium --summary st178_medium
RUNNER=study_selective_gate GPUS=4,5,6,7 bash scripts/study_selective.sh a178_short --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --weights a177_gate/192 \
    a177_joint/192 --max_train 8192
python scripts/study_selective_gate.py --name a178_short --summary st178_short
RUNNER=study_selective_gate GPUS=4,5,6,7 bash scripts/study_selective.sh a178_val --profiles 1/4 1/2 \
    --sample_seeds 17 71 --selectors floor --encoder first --weights a177_gate/192 a177_joint/192 \
    --small_validation
python scripts/study_selective_gate.py --name a178_val --summary st178_val
python scripts/summarize_selective_path.py --runs st178_test --out st178_testaudit --selector floor --method \
    fixeddual --vs a177gates192gatedual a177joints192jointdual a177joints192headdual a177joints192gatedual \
    basedual fixedshift fixedraw
python scripts/summarize_selective_path.py --runs st178_medium --out st178_mediumaudit --selector floor \
    --method fixeddual --vs a177gates192gatedual a177joints192jointdual a177joints192headdual \
    a177joints192gatedual basedual fixedshift fixedraw
python scripts/summarize_selective_path.py --runs st178_short --out st178_shortaudit --selector floor --method \
    fixeddual --vs a177gates192gatedual a177joints192jointdual a177joints192headdual a177joints192gatedual \
    basedual fixedshift fixedraw
python scripts/summarize_selective_path.py --runs st178_val --out st178_valaudit --selector floor --method \
    fixeddual --vs a177gates192gatedual a177joints192jointdual a177joints192headdual a177joints192gatedual \
    basedual fixedshift fixedraw
RUNNER=study_selective_stress GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a179_stress
GPUS=0,1,2,3 bash scripts/profile_selective.sh a180_cost --caps 0 --train_caps 8192 16384 32768 0 --reps 3 \
    --points t1_codes_first/1/0 a1_guided_codeslooboth_4096_first/1/f25 a1_guided_codesloolow_4096_first/1/f25 \
    a1_guided_codesloolocal_4096_first/1/f25 a1_guided_codeslooboth_4096_first/1/f50 \
    a1_guided_codeslooboth_4096_first/1/bp1250
python scripts/profile_selective.py --name a180_cost --summary c180_cost
RUNNER=study_selective_families GPUS=4,5,6,7 bash scripts/study_selective.sh a181_parts --profiles 1/4 1/8 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs
python scripts/study_selective_families.py --name a181_parts --summary st181_parts
```

## a181 补充至 a189 的复现实验

a184_hist 需要检出 7256724，其余融合直方图用 7661042 的四路求和顺序。
a182 两次队列分别用于准确性和常驻计时，不能将无计时的 13 种子当作重复计时。
a186 未混合的输出、末端混合和增强过的全量参照共用同一份 S。

```sh
RUNNER=study_selective_families GPUS=4,5,6 bash scripts/study_selective.sh a181_medium --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --max_train 16384
python scripts/study_selective_families.py --name a181_medium --summary st181_medium
RUNNER=study_selective_families GPUS=4,5,6 bash scripts/study_selective.sh a181_short --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --max_train 8192
python scripts/study_selective_families.py --name a181_short --summary st181_short
RUNNER=study_selective_families GPUS=4,5,6 bash scripts/study_selective.sh a181_low --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs --inner low
python scripts/study_selective_families.py --name a181_low --summary st181_low
GPUS=0,1,2,3 bash scripts/replicate_selective_loo.sh a182_select
python scripts/summarize_selective_scale.py --runs a182_select_queries --out s182_queries --references \
    dense/1/0 t1_codes_first/1/0 a1_guided_codesloobase_4096_first/1/f25
GPUS=4,5,6,7 MODE=resident bash scripts/replicate_selective_loo.sh a182_resident
python scripts/summarize_selective_scale.py --runs a182_resident_queries --out s182r_queries --references \
    dense/1/0 t1_codes_first/1/0 t1_codeskv_first/1/0
python scripts/summarize_selective_scale.py --runs a182_resident_long --out s182r_long --references dense/1/0 \
    t1_codes_first/1/0 t1_codeskv_first/1/0
python scripts/summarize_selective_scale.py --runs a182_resident_medium --out s182r_medium --references \
    dense/1/0 t1_codes_first/1/0 t1_codeskv_first/1/0
python scripts/match_selective_scale.py --runs a182_resident_queries a182_resident_long a182_resident_medium \
    --out matched_182r
RUNNER=study_selective_grouped GPUS=0,1,2,3 bash scripts/study_selective.sh a183_grouped --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs
python scripts/study_selective_grouped.py --name a183_grouped --summary st183_grouped
RUNNER=study_selective_fused_histogram GPUS=7 bash scripts/study_selective.sh a184_hist --budgets low wide \
    --repeats 5
RUNNER=study_selective_fused_histogram GPUS=7 bash scripts/study_selective.sh a185_hist --budgets low wide \
    --repeats 5
RUNNER=study_selective_loo GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a186_sample --profiles 1/4 1/2 \
    1/8 --sample_seeds 17 71 209 312 873 901 902 903 904 905 906 907 908 --selectors sample --encoder first \
    --balance_jobs
python scripts/study_selective_loo.py --name a186_sample --summary st186_sample
RUNNER=study_selective_loo GPUS=4,5,6,7 bash scripts/study_selective.sh a186_medium --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 16384
python scripts/study_selective_loo.py --name a186_medium --summary st186_medium
RUNNER=study_selective_loo GPUS=4,5,6,7 bash scripts/study_selective.sh a186_short --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 8192
python scripts/study_selective_loo.py --name a186_short --summary st186_short
RUNNER=study_selective_loo GPUS=4,5,6,7 bash scripts/study_selective.sh a186_val --profiles 1/4 1/2 \
    --sample_seeds 17 71 --selectors sample --encoder first --small_validation
python scripts/study_selective_loo.py --name a186_val --summary st186_val
python scripts/summarize_selective_path.py --runs st186_sample --out st186_sampledual --selector sample \
    --method dual --vs subset count only columnsfix late suppdual querydual baredual mismatchdual wrongdual \
    shift fullblend shallow
python scripts/summarize_selective_path.py --runs st186_sample --out st186_sampleboth --selector sample \
    --method both --vs subset count columns support query barewrite mismatch wrong late only fullblend shallow
RUNNER=study_selective_tied_address GPUS=0,1,2,3 bash scripts/study_selective.sh a187_address --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_tied_address.py --name a187_address --summary st187_address
RUNNER=study_selective_backend GPUS=0,1,2,3 bash scripts/study_selective.sh a188_backend --caps 16384 0 \
    --repeats 3 --preloaded
python scripts/study_selective_backend.py --name a188_backend --summary c188_backend
RUNNER=study_selective_joint_quota GPUS=4,5,6,7 bash scripts/study_selective.sh a189_quota --profiles 1/4 1/8 \
    1/2 --sample_seeds 17 71 209 --encoder first --balance_jobs
python scripts/study_selective_joint_quota.py --name a189_quota --summary st189_quota
RUNNER=study_selective_joint_quota GPUS=4,5,6,7 bash scripts/study_selective.sh a189_medium --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --encoder first --balance_jobs --max_train 16384
python scripts/study_selective_joint_quota.py --name a189_medium --summary st189_medium
RUNNER=study_selective_joint_quota GPUS=4,5,6,7 bash scripts/study_selective.sh a189_short --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --encoder first --balance_jobs --max_train 8192
python scripts/study_selective_joint_quota.py --name a189_short --summary st189_short
RUNNER=study_selective_joint_quota GPUS=4,5,6,7 bash scripts/study_selective.sh a189_val --profiles 1/4 1/2 \
    --sample_seeds 17 71 --encoder first --small_validation
python scripts/study_selective_joint_quota.py --name a189_val --summary st189_val
```

## 单库的系统成本与可迁移性检查（a190–202）

以上一节确定的分层选择主方案做测试。不同表计时使用独占设备，吞吐和精度分开报告。
原生、截长、缓存、真新进程、常驻和多视图不混合。a196 中 fresh 指新进程，首次初始化
CUDA，隔离 Triton 编译目录。a197 与 a202 中固定已选 ID 后才改标签，另检查同样查询规模下的
调序与替换。a200 的 --single_bank 同时作用于评估与汇总，重新抽取支持行，不改查询。

```sh
GPUS=0,1,2,3 bash scripts/time_selective_loo.sh a190_wall
python scripts/summarize_selective_scale.py --runs a190_wall_queries --out s190_queries --references dense/1/0 \
    t1_codes_first/1/0 t1_codeskv_first/1/0 a1_sample_codesloobase_4096_first/1/f25
python scripts/summarize_selective_scale.py --runs a190_wall_medium --out s190_medium --references dense/1/0 \
    t1_codes_first/1/0 t1_codeskv_first/1/0 a1_sample_codesloobase_4096_first/1/f25
python scripts/match_selective_scale.py --runs a190_wall_queries a190_wall_medium --out matched_190
RUNNER=study_selective_tied_scores GPUS=4,5,6,7 bash scripts/study_selective.sh a192_address --profiles 1/4 \
    1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_tied_scores.py --name a192_address --summary st192_address
RUNNER=study_selective_tied_scores GPUS=4,5,6,7 bash scripts/study_selective.sh a192_medium --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 16384
python scripts/study_selective_tied_scores.py --name a192_medium --summary st192_medium
RUNNER=study_selective_tied_scores GPUS=4,5,6,7 bash scripts/study_selective.sh a192_short --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 8192
python scripts/study_selective_tied_scores.py --name a192_short --summary st192_short
RUNNER=study_selective_tied_scores GPUS=4,5,6,7 bash scripts/study_selective.sh a192_val --profiles 1/4 1/2 \
    --sample_seeds 17 71 --selectors sample --encoder first --small_validation
python scripts/study_selective_tied_scores.py --name a192_val --summary st192_val
python -u scripts/queue_selective_scale.py --name a193_views --cases native/0/0/amp --timed --repeats 3 \
    --sample_seeds 17 --devices 0 1 2 3 --points dense/1/0 dense/2/0 dense/4/0 av_first/2/0 av_first/4/0 \
    t1_codes_first/1/0 a1_sample_codeslooboth_4096_first/1/f25 a1_sample_looboth_4096_first/1/f25 \
    am_sample_looboth_4096_first/2/bp625 am_sample_count_4096_first/2/bp625 \
    am_sample_looboth_4096_first/2/bp1250 am_sample_count_4096_first/2/bp1250 \
    am_sample_looboth_4096_first/2/f25 am_sample_count_4096_first/2/f25 am_sample_loobase_4096_first/2/f25 \
    ash_sample_looboth_4096_first/2/f25 am_sample_looboth_4096_first/4/bp625 \
    am_sample_count_4096_first/4/bp625 am_sample_looboth_4096_first/4/bp1250 \
    am_sample_count_4096_first/4/bp1250 am_sample_looboth_4096_first/4/f25 am_sample_count_4096_first/4/f25 \
    am_sample_loobase_4096_first/4/f25 ash_sample_looboth_4096_first/4/f25
python scripts/summarize_selective_scale.py --runs a193_views_native --out s193_native --references dense/1/0 \
    dense/4/0 av_first/4/0 a1_sample_codeslooboth_4096_first/1/f25
python -u scripts/queue_selective_scale.py --name a193_fused --cases queries/0/0/amp medium/16384/0/amp \
    long/32768/0/amp --timed --preloaded --repeats 3 --sample_seeds 17 --devices 4 5 6 7 --points dense/1/0 \
    t1_codes_first/1/0 t1_codeskv_first/1/0 a1_sample_codeslooboth_4096_first/1/f25 \
    a1_sample_codesloofused_4096_first/1/bp1250 a1_sample_codesloofused_4096_first/1/f25 \
    a1_sample_codesloofused_4096_first/1/f50 a1_sample_codesloofusedshift_4096_first/1/bp1250 \
    a1_sample_codesloofusedshift_4096_first/1/f25 a1_sample_codesloofusedshift_4096_first/1/f50 \
    a1_sample_codescount_4096_first/1/bp1250 a1_sample_codescount_4096_first/1/f25 \
    a1_sample_codescount_4096_first/1/f50 a1_sample_codesloofusedidx_4096_first/1/f25 \
    a1_sample_codesloofusedbase_4096_first/1/f25 a1_sample_codescut_4096_first/1/f25 \
    t1_codessample_first/1/bp1250 t1_codessample_first/1/f20 t1_codessample_first/1/f25 \
    t1_codessample_first/1/f30 t1_codessample_first/1/f35 t1_codessample_first/1/f40 \
    t1_codessample_first/1/f45 t1_codessample_first/1/f50 t1_codessample_first/1/f55 \
    t1_codessample_first/1/f60 t1_codessample_first/1/f65 t1_codessample_first/1/f70 \
    t1_codessample_first/1/f75 t1_codessample_first/1/f80 t1_codessample_first/1/f85 \
    t1_codessample_first/1/f90 t1_codessample_first/1/f95
python scripts/summarize_selective_scale.py --runs a193_fused_queries --out s193b_queries --references \
    dense/1/0 t1_codes_first/1/0 t1_codeskv_first/1/0 a1_sample_codesloofusedbase_4096_first/1/f25
python scripts/summarize_selective_scale.py --runs a193_fused_medium --out s193b_medium --references dense/1/0 \
    t1_codes_first/1/0 t1_codeskv_first/1/0 a1_sample_codesloofusedbase_4096_first/1/f25
python scripts/summarize_selective_scale.py --runs a193_fused_long --out s193b_long --references dense/1/0 \
    t1_codes_first/1/0 t1_codeskv_first/1/0 a1_sample_codesloofusedbase_4096_first/1/f25
python scripts/match_selective_scale.py --runs a193_fused_queries a193_fused_medium a193_fused_long --out \
    matched_193b
RUNNER=study_selective_anchor_refit GPUS=4,5,6,7 bash scripts/study_selective.sh a194_refit --profiles 1/4 1/2 \
    1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_anchor_refit.py --name a194_refit --summary st194_refit
RUNNER=study_selective_anchor_refit GPUS=4,5,6,7 bash scripts/study_selective.sh a194_medium --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 16384
python scripts/study_selective_anchor_refit.py --name a194_medium --summary st194_medium
RUNNER=study_selective_anchor_refit GPUS=4,5,6,7 bash scripts/study_selective.sh a194_short --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 8192
python scripts/study_selective_anchor_refit.py --name a194_short --summary st194_short
RUNNER=study_selective_anchor_refit GPUS=4,5,6,7 bash scripts/study_selective.sh a194_val --profiles 1/4 1/2 \
    --sample_seeds 17 71 --selectors sample --encoder first --small_validation
python scripts/study_selective_anchor_refit.py --name a194_val --summary st194_val
RUNNER=study_selective_balance GPUS=4,5,6,7 bash scripts/study_selective.sh a195_balance --profiles 1/4 1/8 \
    1/2 --sample_seeds 17 71 209 --encoder first --balance_jobs
python scripts/study_selective_balance.py --name a195_balance --summary st195_balance
RUNNER=study_selective_disagreement GPUS=4,5,6,7 bash scripts/study_selective.sh a198_disagreement --profiles \
    1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_disagreement.py --name a198_disagreement --summary st198_disagreement
RUNNER=study_selective_balance GPUS=4,5,6,7 bash scripts/study_selective.sh a195_medium --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --encoder first --balance_jobs --max_train 16384
python scripts/study_selective_balance.py --name a195_medium --summary st195_medium
RUNNER=study_selective_disagreement GPUS=4,5,6,7 bash scripts/study_selective.sh a198_medium --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 16384
python scripts/study_selective_disagreement.py --name a198_medium --summary st198_medium
RUNNER=study_selective_balance GPUS=4,5,6,7 bash scripts/study_selective.sh a195_short --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --encoder first --balance_jobs --max_train 8192
python scripts/study_selective_balance.py --name a195_short --summary st195_short
RUNNER=study_selective_disagreement GPUS=4,5,6,7 bash scripts/study_selective.sh a198_short --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 8192
python scripts/study_selective_disagreement.py --name a198_short --summary st198_short
RUNNER=study_selective_balance GPUS=4,5,6,7 bash scripts/study_selective.sh a195_val --profiles 1/4 1/2 \
    --sample_seeds 17 71 --encoder first --small_validation
python scripts/study_selective_balance.py --name a195_val --summary st195_val
RUNNER=study_selective_disagreement GPUS=4,5,6,7 bash scripts/study_selective.sh a198_val --profiles 1/4 1/2 \
    --sample_seeds 17 71 --selectors sample --encoder first --small_validation
python scripts/study_selective_disagreement.py --name a198_val --summary st198_val
RUNNER=study_selective_cold GPUS=1,2,3 bash scripts/study_selective.sh a196_cold --repeats 2
python scripts/study_selective_cold.py --name a196_cold --summary st196_cold
RUNNER=study_selective_independence GPUS=1,2,3 bash scripts/study_selective.sh a197_independence --repeats 3
python scripts/study_selective_independence.py --name a197_independence --summary st197_independence
RUNNER=study_selective_independence GPUS=4,5,6,7 bash scripts/study_selective.sh a202_amp --repeats 3 \
    --precision amp
python scripts/study_selective_independence.py --name a202_amp --summary st202_amp
RUNNER=study_selective_independence GPUS=4,5,6,7 bash scripts/study_selective.sh a202_float --repeats 3 \
    --precision fp32
python scripts/study_selective_independence.py --name a202_float --summary st202_float
RUNNER=study_selective_crossfit GPUS=1,2,3 bash scripts/study_selective.sh a201_crossfit --profiles 1/4 1/2 \
    1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_crossfit.py --name a201_crossfit --summary st201_crossfit
RUNNER=study_selective_crossfit GPUS=1,2,3 bash scripts/study_selective.sh a201_medium --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 16384
python scripts/study_selective_crossfit.py --name a201_medium --summary st201_medium
RUNNER=study_selective_crossfit GPUS=1,2,3 bash scripts/study_selective.sh a201_short --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 8192
python scripts/study_selective_crossfit.py --name a201_short --summary st201_short
RUNNER=study_selective_crossfit GPUS=1,2,3 bash scripts/study_selective.sh a201_val --profiles 1/4 1/2 \
    --sample_seeds 17 71 --selectors sample --encoder first --small_validation
python scripts/study_selective_crossfit.py --name a201_val --summary st201_val
python -u scripts/queue_selective_scale.py --name a199_full --cases queries/0/0/amp --timed --repeats 3 \
    --sample_seeds 17 --devices 0 1 2 3 --points dense/1/0 t1_codes_first/1/0 t1_codesboth_first/1/0 \
    t1_codesbothfused_first/1/0 a1_sample_codeslooboth_4096_first/1/f25 \
    a1_sample_codesloofused_4096_first/1/f25 a1_sample_codesloofusedshift_4096_first/1/f25 \
    a1_sample_codesloofusedbase_4096_first/1/f25 a1_sample_codescut_4096_first/1/f25 \
    a1_sample_codescount_4096_first/1/f25 t1_codessample_first/1/f25
python scripts/summarize_selective_scale.py --runs a199_full_queries --out s199_queries --references dense/1/0 \
    t1_codes_first/1/0 t1_codesboth_first/1/0 t1_codesbothfused_first/1/0
RUNNER=study_selective_support_scale GPUS=4,5,6,7 bash scripts/study_selective.sh a200_draw --single_bank
python scripts/study_selective_support_scale.py --name a200_draw --summary st200_draw --single_bank
```

## 交叉拟合、输入核验与未选标签干预

以下全部为开发集或仿造形状。a203 的第一个命令只读既有目录元数据，验证任务划分，不执行预测。
在仓库对应提交版本运行，a208 用未改动过的运行队列。

```sh
python scripts/queue_selective_transfer.py --name meta203 --suites tabarena talent --cases long/16384/0 \
    medium/8193/16383 --timed --points dense/1/0 t1_codes_first/1/0 t1_codesboth_first/1/0 \
    a1_sample_codeslooboth_4096_first/1/f25
python -u scripts/queue_selective_transfer.py --name a203_verify --suites longdev --cases full/16384/0 --mode \
    fp32 --devices 0 1 2 3 --sample_seeds 17 71 209 --points dense/1/0 t1_codes_fp32/1/0 t1_codesboth_fp32/1/0 \
    a1_sample_codeslooboth_4096_fp32/1/f25 a1_sample_codesloo_4096_fp32/1/f25 \
    a1_sample_codeslooshift_4096_fp32/1/f25 a1_sample_codesloobase_4096_fp32/1/f25 \
    a1_sample_codescount_4096_fp32/1/f25 a1_sample_codescut_4096_fp32/1/f25 t1_codessample_fp32/1/f25 \
    --execute
python scripts/summarize_selective_scale.py --runs a203_verify_full_longdev --out s203_full_longdev \
    --references dense/1/0 t1_codes_fp32/1/0 t1_codesboth_fp32/1/0
RUNNER=study_selective_coordinates GPUS=4,5,6,7 bash scripts/study_selective.sh a204_coordinates --profiles \
    1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_coordinates.py --name a204_coordinates --summary st204_coordinates
RUNNER=study_selective_coordinates GPUS=4,5,6,7 bash scripts/study_selective.sh a204_medium --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 16384
python scripts/study_selective_coordinates.py --name a204_medium --summary st204_medium
RUNNER=study_selective_coordinates GPUS=4,5,6,7 bash scripts/study_selective.sh a204_short --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 8192
python scripts/study_selective_coordinates.py --name a204_short --summary st204_short
RUNNER=study_selective_coordinates GPUS=4,5,6,7 bash scripts/study_selective.sh a204_val --profiles 1/4 1/2 \
    --sample_seeds 17 71 --selectors sample --encoder first --small_validation
python scripts/study_selective_coordinates.py --name a204_val --summary st204_val
RUNNER=study_selective_fold_bank GPUS=0,1,2,3 bash scripts/study_selective.sh a205_fold_bank --profiles 1/4 \
    1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_fold_bank.py --name a205_fold_bank --summary st205_fold_bank
RUNNER=study_selective_fold_bank GPUS=0,1,2,3 bash scripts/study_selective.sh a205_extra --profiles 1/4 1/2 \
    1/8 --sample_seeds 312 873 901 902 903 904 905 906 907 908 --selectors sample --encoder first \
    --balance_jobs
python scripts/study_selective_fold_bank.py --name a205_extra --summary st205_extra
RUNNER=study_selective_fold_bank GPUS=0,1,2,3 bash scripts/study_selective.sh a205_medium --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 16384
python scripts/study_selective_fold_bank.py --name a205_medium --summary st205_medium
RUNNER=study_selective_fold_bank GPUS=0,1,2,3 bash scripts/study_selective.sh a205_short --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 8192
python scripts/study_selective_fold_bank.py --name a205_short --summary st205_short
RUNNER=study_selective_fold_bank GPUS=0,1,2,3 bash scripts/study_selective.sh a205_val --profiles 1/4 1/2 \
    --sample_seeds 17 71 --selectors sample --encoder first --small_validation
python scripts/study_selective_fold_bank.py --name a205_val --summary st205_val
RUNNER=study_selective_native GPUS=4,5,6,7 bash scripts/study_selective.sh a206_native --suites longdev \
    --sample_seeds 17 71 209
python scripts/study_selective_native.py --name a206_native --summary st206_native
RUNNER=study_selective_reclaim GPUS=4,5,6,7 bash scripts/study_selective.sh a207_reclaim --profiles 1/4 1/2 \
    1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_reclaim.py --name a207_reclaim --summary st207_reclaim
RUNNER=study_selective_reclaim GPUS=4,5,6,7 bash scripts/study_selective.sh a207_medium --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 16384
python scripts/study_selective_reclaim.py --name a207_medium --summary st207_medium
RUNNER=study_selective_reclaim GPUS=4,5,6,7 bash scripts/study_selective.sh a207_short --profiles 1/4 1/2 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 8192
python scripts/study_selective_reclaim.py --name a207_short --summary st207_short
RUNNER=study_selective_reclaim GPUS=4,5,6,7 bash scripts/study_selective.sh a207_val --profiles 1/4 1/2 \
    --sample_seeds 17 71 --selectors sample --encoder first --small_validation
python scripts/study_selective_reclaim.py --name a207_val --summary st207_val
python -u scripts/queue_selective_scale.py --name a208_wall --cases queries/0/0/amp medium/16384/0/amp \
    short/8192/0/amp --timed --repeats 3 --sample_seeds 17 --devices 0 1 2 3 --points dense/1/0 \
    t1_codes_first/1/0 t1_codeskv_first/1/0 t1_codesfold_first/1/0 a1_sample_codeslooboth_4096_first/1/f25 \
    t1_codesboth_first/1/0 a1_sample_codesfold_4096_first/1/f25 a1_sample_codesfoldidx_4096_first/1/f25 \
    a1_sample_codesfoldbase_4096_first/1/f25 a1_sample_codesfoldplain_4096_first/1/f25 \
    a1_sample_codesfoldshift_4096_first/1/f25 a1_sample_codesfoldfused_4096_first/1/f25 \
    a1_sample_codesloobase_4096_first/1/f25 a1_sample_codeslooshift_4096_first/1/f25 \
    a1_sample_codescut_4096_first/1/f25 a1_sample_codescount_4096_first/1/f25 \
    a1_sample_codesfold_4096_first/1/bp1250 a1_sample_codesfold_4096_first/1/f50 \
    a1_sample_codeslooboth_4096_first/1/bp1250 a1_sample_codeslooboth_4096_first/1/f50 \
    t1_codessample_first/1/bp1250 t1_codessample_first/1/f25 t1_codessample_first/1/f35 \
    t1_codessample_first/1/f40 t1_codessample_first/1/f45 t1_codessample_first/1/f50 \
    t1_codessample_first/1/f55 t1_codessample_first/1/f60 t1_codessample_first/1/f65 \
    t1_codessample_first/1/f70 t1_codessample_first/1/f75 t1_codessample_first/1/f80 \
    t1_codessample_first/1/f85 t1_codessample_first/1/f90 t1_codessample_first/1/f95
python scripts/summarize_selective_scale.py --runs a208_wall_queries --out s208_queries --references dense/1/0 \
    t1_codes_first/1/0 t1_codeskv_first/1/0 t1_codesfold_first/1/0 a1_sample_codeslooboth_4096_first/1/f25
python scripts/summarize_selective_scale.py --runs a208_wall_medium --out s208_medium --references dense/1/0 \
    t1_codes_first/1/0 t1_codeskv_first/1/0 t1_codesfold_first/1/0 a1_sample_codeslooboth_4096_first/1/f25
python scripts/summarize_selective_scale.py --runs a208_wall_short --out s208_short --references dense/1/0 \
    t1_codes_first/1/0 t1_codeskv_first/1/0 t1_codesfold_first/1/0 a1_sample_codeslooboth_4096_first/1/f25
python scripts/match_selective_scale.py --runs a208_wall_queries a208_wall_medium a208_wall_short --out \
    matched_208
RUNNER=study_selective_native GPUS=4,5,6,7 bash scripts/study_selective.sh a209_fold --suites longdev \
    --sample_seeds 17 71 209 --reader fold
python scripts/study_selective_native.py --name a209_fold --summary st209_fold
RUNNER=study_selective_native GPUS=4,5,6,7 bash scripts/study_selective.sh a209_local --suites longdev \
    --sample_seeds 17 71 209 --reader fold --memory local
python scripts/study_selective_native.py --name a209_local --summary st209_local
RUNNER=study_selective_native GPUS=4,5,6,7 bash scripts/study_selective.sh a209_omitted --suites longdev \
    --sample_seeds 17 71 209 --memory local
python scripts/study_selective_native.py --name a209_omitted --summary st209_omitted
RUNNER=study_selective_support_scale GPUS=4,5,6,7 bash scripts/study_selective.sh a210_draw --fold_bank
python scripts/study_selective_support_scale.py --name a210_draw --summary st210_draw --fold_bank
RUNNER=study_selective_global_columns GPUS=0,1,2,3 bash scripts/study_selective.sh a211_columns --profiles 1/4 \
    1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_global_columns.py --name a211_columns --summary st211_columns
RUNNER=study_selective_global_columns GPUS=0,1,2,3 bash scripts/study_selective.sh a211_held --profiles 1/4 \
    1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --reader loo
python scripts/study_selective_global_columns.py --name a211_held --summary st211_held
RUNNER=study_selective_global_columns GPUS=0,1,2,3 bash scripts/study_selective.sh a211_medium --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 16384
python scripts/study_selective_global_columns.py --name a211_medium --summary st211_medium
RUNNER=study_selective_global_columns GPUS=0,1,2,3 bash scripts/study_selective.sh a211_short --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 8192
python scripts/study_selective_global_columns.py --name a211_short --summary st211_short
RUNNER=study_selective_global_columns GPUS=0,1,2,3 bash scripts/study_selective.sh a211_val --profiles 1/4 1/2 \
    --sample_seeds 17 71 --selectors sample --encoder first --small_validation
python scripts/study_selective_global_columns.py --name a211_val --summary st211_val
RUNNER=study_selective_independence GPUS=4,5,6,7 bash scripts/study_selective.sh a213_fold --reader fold \
    --repeats 3 --precision amp
python scripts/study_selective_independence.py --name a213_fold --summary st213_fold
RUNNER=study_selective_independence GPUS=4,5,6,7 bash scripts/study_selective.sh a213_float --reader fold \
    --repeats 3 --precision fp32
python scripts/study_selective_independence.py --name a213_float --summary st213_float
RUNNER=study_selective_independence GPUS=4,5,6,7 bash scripts/study_selective.sh a213_loo --reader loo \
    --repeats 3 --precision amp
python scripts/study_selective_independence.py --name a213_loo --summary st213_loo
RUNNER=study_selective_fold_projection GPUS=4,5,6,7 bash scripts/study_selective.sh a214_fold_projection \
    --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_fold_projection.py --name a214_fold_projection --summary st214_fold_projection
RUNNER=study_selective_fold_projection GPUS=4,5,6,7 bash scripts/study_selective.sh a214_medium --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 16384
python scripts/study_selective_fold_projection.py --name a214_medium --summary st214_medium
RUNNER=study_selective_fold_projection GPUS=4,5,6,7 bash scripts/study_selective.sh a214_short --profiles 1/4 \
    1/2 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs --max_train 8192
python scripts/study_selective_fold_projection.py --name a214_short --summary st214_short
RUNNER=study_selective_fold_projection GPUS=4,5,6,7 bash scripts/study_selective.sh a214_val --profiles 1/4 \
    1/2 --sample_seeds 17 71 --selectors sample --encoder first --small_validation
python scripts/study_selective_fold_projection.py --name a214_val --summary st214_val
RUNNER=study_selective_stress GPUS=4,5,6,7 bash scripts/study_selective.sh a215_shapes --structured --shapes 0 \
    1 2 3 4 --points t1_codesfold_first/1/0 a1_sample_codesfold_4096_first/1/f25 \
    a1_sample_codesfoldidx_4096_first/1/f25 a1_sample_codesfold_4096_first/1/f50 \
    a1_sample_codesfold_4096_first/1/bp1250
GPUS=0,1,2,3 bash scripts/profile_selective.sh a216_cost --caps 0 --train_caps 8192 16384 32768 0 --reps 3 \
    --points t1_codes_first/1/0 t1_codessample_first/1/f25 a1_sample_codeslooboth_4096_first/1/f25 \
    a1_sample_codesfold_4096_first/1/f25 a1_sample_codesfold_4096_first/1/f50 \
    a1_sample_codesfold_4096_first/1/bp1250
python scripts/profile_selective.py --name a216_cost --summary c216_cost
RUNNER=study_selective_native GPUS=4,5,6,7 bash scripts/study_selective.sh a218_trace --suites longdev \
    --sample_seeds 17 --reader fold
python -u scripts/queue_selective_transfer.py --name a218_wall --suites longdev --cases long/16384/0 --mode \
    amp --devices 4 5 6 7 --sample_seeds 17 --timed --repeats 1 --points t1_codes_first/1/0 \
    t1_codesfold_first/1/0 a1_sample_codesfold_4096_first/1/f25 a1_sample_codesfold_4096_first/1/bp1250 \
    a1_sample_codesfold_4096_first/1/f50 a1_sample_codesfoldbase_4096_first/1/f25 \
    a1_sample_codesfoldshift_4096_first/1/f25 a1_sample_codesfoldplain_4096_first/1/f25 \
    a1_sample_codescut_4096_first/1/f25 a1_sample_codescount_4096_first/1/f25 --execute
python scripts/audit_selective_transfer.py --native a218_trace --runs a218_wall_long_longdev --out audit_218
```

## 同折映射、干预与绝对行数（a219–a225）

下列命令在独立部署目录下执行。复用目录时使用新的运行名和输出名。a225 只算质量和层数。
完整独立检验及各项统计口径见[冻结方案](selective_transfer_plan.md)。

```sh
python -u scripts/queue_selective_transfer.py --name a219_wall --suites longdev --cases long/16384/0 --mode \
    amp --devices 0 1 2 3 --sample_seeds 17 --timed --repeats 3 --points dense/1/0 t1_codes_first/1/0 \
    t1_codesfold_first/1/0 a1_sample_codespaired_4096_first/1/f25 a1_sample_codespaired_4096_first/1/bp1250 \
    a1_sample_codespaired_4096_first/1/f50 a1_sample_codespairedbase_4096_first/1/f25 \
    a1_sample_codespairedshift_4096_first/1/f25 a1_sample_codespairedplain_4096_first/1/f25 \
    a1_sample_codescut_4096_first/1/f25 a1_sample_codescount_4096_first/1/f25 t1_codeskv_first/1/0 \
    a1_sample_codespairedidx_4096_first/1/f25 a1_sample_codesfold_4096_first/1/f25 \
    a1_sample_codeslooboth_4096_first/1/f25 a1_guided_codespaired_4096_first/1/f25 \
    a1_impact_codespaired_4096_first/1/f25 t1_codesimpact_first/1/f25 t1_codessample_first/1/f25 \
    t1_codessample_first/1/bp1250 t1_codessample_first/1/f50 --execute
python scripts/summarize_selective_scale.py --runs a219_wall_long_longdev --out s219_long_longdev --references \
    dense/1/0 t1_codes_first/1/0 t1_codeskv_first/1/0 t1_codesfold_first/1/0 \
    a1_sample_codesfold_4096_first/1/f25
python scripts/match_selective_scale.py --runs a219_wall_long_longdev --out matched_219
python -u scripts/queue_selective_scale.py --name a219_resident --cases all/0/0/amp short/8192/0/amp \
    medium/16384/0/amp --timed --preloaded --repeats 3 --sample_seeds 17 --devices 1 2 3 --points dense/1/0 \
    t1_codes_first/1/0 t1_codesfold_first/1/0 t1_codeskv_first/1/0 a1_sample_codespaired_4096_first/1/f25 \
    a1_sample_codespairedidx_4096_first/1/f25 a1_sample_codespairedfused_4096_first/1/f25 \
    a1_sample_codespaired_4096_first/1/f50 a1_sample_codespaired_4096_first/1/bp1250 \
    t1_codessample_first/1/f25
python scripts/summarize_selective_scale.py --runs a219_resident_all --out s219r_all --references dense/1/0 \
    t1_codes_first/1/0 t1_codeskv_first/1/0 t1_codesfold_first/1/0
python scripts/summarize_selective_scale.py --runs a219_resident_short --out s219r_short --references \
    dense/1/0 t1_codes_first/1/0 t1_codeskv_first/1/0 t1_codesfold_first/1/0
python scripts/summarize_selective_scale.py --runs a219_resident_medium --out s219r_medium --references \
    dense/1/0 t1_codes_first/1/0 t1_codeskv_first/1/0 t1_codesfold_first/1/0
RUNNER=study_selective_native GPUS=4,5,6,7 bash scripts/study_selective.sh a220_trace --suites longdev \
    --sample_seeds 17 71 209 312 873 --reader paired --original_delta
python scripts/study_selective_native.py --name a220_trace --summary st220_trace
python scripts/audit_selective_transfer.py --native a220_trace --runs a219_wall_long_longdev --out audit_220
RUNNER=study_selective_stress GPUS=4,5,6,7 bash scripts/study_selective.sh a223_views --structured --all_views \
    --shapes 0 1 2 3 4 --points dense/4/0 av_first/4/0 am_sample_paired_4096_first/4/bp625 \
    am_sample_paired_4096_first/4/f25 am_sample_count_4096_first/4/bp625
python scripts/report_selective_transfer.py --native a220_trace --runs a219_wall_long_longdev --out report_224
bash scripts/run_selective_fixed.sh a225_fixed 0
python scripts/summarize_selective_scale.py --runs a225_fixed_long_longdev --out s225_long_longdev \
    --references t1_codes_first/1/0 a1_sample_codespaired_4096_first/1/f25
CUDA_VISIBLE_DEVICES=1 python -m pytest -q tests/test_selective*.py tests/test_prediction_consistency.py -k \
    'not regression' --disable-warnings --tb=short
```

## 写入信号、外部学习器及并发建库的开发对照

独立组的配置和批次故障处理见[冻结方案](selective_transfer_plan.md)。以下脚本只在原生 longdev
和它的截断版本上运行。a227 并发实现仅用于独立测时，未改动已锁定的估计器。
a231 额外计算的 K 行只有列和行编码。a232 用叶地址做稀疏校正，不增加神经支持行。

```sh
RUNNER=study_selective_backend GPUS=1 bash scripts/study_selective.sh a227_overlap --paired --caps 8192 16384 \
    0 --repeats 3 --preloaded
python scripts/study_selective_backend.py --paired --name a227_overlap --summary c227_overlap
RUNNER=study_selective_write_sources GPUS=3 bash scripts/study_selective.sh a228_dev --suites longdev --reader \
    paired --profiles 1/4 --sample_seeds 17 71 209
python scripts/study_selective_write_sources.py --name a228_dev --summary st228_dev
RUNNER=study_selective_boost_write GPUS=3 bash scripts/study_selective.sh a229_dev --suites longdev --reader \
    paired --profiles 1/4 --sample_seeds 17 71 209
python scripts/study_selective_boost_write.py --name a229_dev --summary st229_dev
python scripts/report_selective_mechanisms.py --native a220_trace --channels a228_dev --boost a229_dev --out \
    mechanisms_233_dev
RUNNER=study_selective_counterfactual GPUS=1 bash scripts/study_selective.sh a231_counterfactual --profiles \
    1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_counterfactual.py --name a231_counterfactual --summary st231_counterfactual
RUNNER=study_selective_leaf_newton GPUS=1 bash scripts/study_selective.sh a232_leaf_newton --profiles 1/4 1/2 \
    1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_leaf_newton.py --name a232_leaf_newton --summary st232_leaf_newton
python scripts/report_selective_caps.py --runs a225_fixed_long_longdev --out caps_234_dev
```

## 开发集中的固定状态校准、回归开销与增强全量

a235 的校准占用从 K 中扣除。a236 使用预加载权重，测同一台设备的替代执行方式。
a237、a239 与 a241 共享若干中间计算，用于机制归因。逐表隔离、短表与实际计数的命令另见
[独立检验方案](selective_transfer_plan.md)。

```sh
RUNNER=study_selective_budget_blend GPUS=2 bash scripts/study_selective.sh a235_blend --profiles 1/4 1/2 1/8 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_budget_blend.py --name a235_blend --summary st235_blend
RUNNER=study_selective_backend GPUS=2 bash scripts/study_selective.sh a236_batch --paired --batched --caps \
    8192 16384 0 --repeats 3 --preloaded
python scripts/study_selective_backend.py --paired --batched --name a236_batch --summary c236_batch
RUNNER=study_selective_projection_noise GPUS=3 bash scripts/study_selective.sh a237_noise --profiles 1/4 1/2 \
    1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_projection_noise.py --name a237_noise --summary st237_noise
RUNNER=study_selective_dense_reader GPUS=3 bash scripts/study_selective.sh a239_dev --suites longdev --reader \
    paired --profiles 1/4 --sample_seeds 17 71 209
python scripts/study_selective_dense_reader.py --name a239_dev --summary st239_dev
python scripts/audit_selective_dense_reader.py --native a220_trace --teacher a239_dev --out audit_240_dev
RUNNER=study_selective_spectral GPUS=3 bash scripts/study_selective.sh a241_spectral --profiles 1/4 1/2 1/8 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_spectral.py --name a241_spectral --summary st241_spectral
python scripts/report_selective_lengths.py --runs a219_wall_long_longdev --development --out lengths_242_dev
python scripts/render_selective_report.py --report report_224 --out preview_247
```

## 行状态、实际成本与证据分解

以下命令均在服务器已激活 tabicl 的独立研究目录执行。使用与主实验相同版本的源文件、
环境和官方权重。重现时给每个数据目录及相应的读取参数换成未使用的名称，卡号只作示例。
逐层等价、同源合并、增强全量及验证边界见[独立方案](selective_transfer_plan.md)。
精度主表由 a244_trace 提供，速度主表由 a230_wall 提供。a254 单独保留 a226_wall 的异常。
a247 要求已有 report_224 和 report_230。a255_smoke 先通过方可执行对应的规模对照。

```sh
RUNNER=study_selective_fixed_teacher GPUS=2 bash scripts/study_selective.sh a246_bridge --profiles 1/4 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_fixed_teacher.py --name a246_bridge --summary st246_bridge
RUNNER=study_selective_fold_queries GPUS=3 bash scripts/study_selective.sh a248_halves --profiles 1/4 1/2 1/8 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_fold_queries.py --name a248_halves --summary st248_halves
RUNNER=study_selective_source_length GPUS=3 bash scripts/study_selective.sh a250_length --profiles 1/4 1/2 1/8 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_source_length.py --name a250_length --summary st250_length
RUNNER=study_selective_write_paths GPUS=3 bash scripts/study_selective.sh a252_paths --profiles 1/4 1/2 1/8 \
    --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
python scripts/study_selective_write_paths.py --name a252_paths --summary st252_paths
RUNNER=study_selective_pools GPUS=2 bash scripts/study_selective.sh a245_pools
python scripts/study_selective_pools.py --name a245_pools --summary pools_245
python scripts/render_selective_report.py --report report_230 --out scorecard_247 --include_dev report_224
python scripts/audit_selective_retiming.py --original a226_wall --repeat a230_wall --out repeat_254
RUNNER=study_selective_backward GPUS=3 bash scripts/study_selective.sh a255_smoke --rows 4096 --features 10 \
    --repeats 2 --warmup 1
python scripts/study_selective_backward.py --name a255_smoke --summary smoke_255
RUNNER=study_selective_backward GPUS=3 bash scripts/study_selective.sh a255_train
python scripts/study_selective_backward.py --name a255_train --summary train_255
python scripts/report_selective_draws.py --trace a220_trace --out draws_257_dev
python scripts/report_selective_draws.py --trace a244_trace --out draws_257
```

```sh
python scripts/measure_selective_nested.py --name a249_dev --devices 3 --development --execute
python scripts/measure_selective_nested.py --name a249_dev --summary nested_249_dev --trace a220_trace \
    --teacher a239_dev
python scripts/measure_selective_nested.py --name a249_nested --devices 4 5 --execute
python scripts/measure_selective_nested.py --name a249_nested --summary nested_249 --trace a244_trace \
    --teacher a239_full
python scripts/study_selective_overlap_pairs.py --name a251_dev --devices 3 --development --execute
python scripts/study_selective_overlap_pairs.py --name a251_dev --summary overlap_251_dev --trace a220_trace
python scripts/study_selective_overlap_pairs.py --name a251_keys --devices 4 5 --execute
python scripts/study_selective_overlap_pairs.py --name a251_keys --summary overlap_251 --trace a244_trace
python scripts/study_selective_envelope.py --name a256_dev --devices 3 --development --execute
python scripts/study_selective_envelope.py --name a256_dev --summary envelope_256_dev --trace a220_trace
python scripts/study_selective_envelope.py --name a256_envelope --devices 4 5 --execute
python scripts/study_selective_envelope.py --name a256_envelope --summary envelope_256 --trace a244_trace
python scripts/study_selective_label_space.py --name a258_dev --devices 3 --development --execute
python scripts/study_selective_label_space.py --name a258_dev --summary space_258_dev --trace a220_trace
python scripts/study_selective_label_space.py --name a258_space --devices 4 5 --execute
python scripts/study_selective_label_space.py --name a258_space --summary space_258 --trace a244_trace
```

## 首轮结果之后的改进探索

统一使用原始表内顺序、相同划分和同一批深层行。a259、a261、a264、a267、a270 都在
开发表上用三个独立抽样，其他表默认只用 17，均为逐表进程。每个干预都核对原主方案的同表对照。
另外用 a263 及后续提交的独立估计器实测各自的全流程，不从共享中间状态的消融过程推导速度。
a269 只读独立随机生成的类别矩阵。它的容量结果不得解释为 UCI 效果。
a260 的档案和输入协议见[追加数据](selective_uci.md)。

```sh
python scripts/study_selective_signal_strength.py --name a259b_dev --devices 3 --development --sample_seeds 17 \
    71 209 --execute
python scripts/study_selective_signal_strength.py --name a259b_dev --summary signal_259_dev --trace a220_trace
python scripts/study_selective_key_memory.py --name a261_dev --devices 3 --development --sample_seeds 17 71 \
    209 --execute
python scripts/study_selective_key_memory.py --name a261_dev --summary keys_261_dev --trace a220_trace
python scripts/study_selective_class_moments.py --name a264_dev --devices 3 --development --sample_seeds 17 71 \
    209 --execute
python scripts/study_selective_class_moments.py --name a264_dev --summary moments_264_dev --trace a220_trace
python scripts/study_selective_bipartite.py --name a267_dev --devices 3 --development --sample_seeds 17 71 209 \
    --execute
python scripts/study_selective_bipartite.py --name a267_dev --summary walk_267_dev --trace a220_trace
python scripts/study_selective_transfer_gate.py --name a270_dev --devices 3 --development --sample_seeds 17 71 \
    209 --execute
python scripts/study_selective_transfer_gate.py --name a270_dev --summary gate_270_dev --trace a220_trace
RUNNER=study_selective_capacity GPUS=3 bash scripts/study_selective.sh a269_shape
python scripts/study_selective_capacity.py --name a269_shape --summary shape_269
python scripts/measure_selective_delivery.py --collection development --name a263_dev --devices 3 --points \
    full stock fullblend fullunion dual25 late25 subset25 only25 baredual25 resolution25 bareresolution25 \
    pairresolve25 barepairresolve25 barepairlate25 momentresolve25 baremomentresolve25 unionresolve25 \
    bareunionresolve25 bareunionlate25 barewalk25 bareroot25 barepolar25 bareunionroot25 bareunionpolar25 p25 \
    p40 p55 p70 p85 --seeds 17 --repeats 3 --execute
python scripts/measure_selective_delivery.py --name a263_dev --summary delivery_263_dev
python scripts/audit_selective_delivery.py --name a263_dev --out access_266_dev --traces a220_trace a259b_dev \
    a261_dev a264_dev a267_dev
```

`--development` 只选开发长表。省略该选项会执行 47 张已有独立表，此时只能作事后分析。
a266 的 near 以 10% 对称时长带匹配，no_slower 选择不超时的最大行预算，same_k 固定 K。
closest 不限时长差，仅用于审计覆盖。所有等时精度比较只用首种子 17，先按每个完整划分
的测时位置匹配，表内缺划分即不纳入该规则的差值均值，同时保留实际分母。

## 写回的可重复性和两路收益

a259 的原始失败目录保留，以下新命令及前文复核均使用 a259b_dev。a271、a275、a276、
a278、a280 的首轮开发实验均使用三个支持种子；a272 的计时实验使用 17。
按顺序先运行原 a220_trace、a244_trace 以及前文各依赖。一次只在空闲设备执行一个计时组。
不带 `--development` 的干预指已读过的 47 个任务，按原表单独标注探索性结果。

```sh
python scripts/study_selective_sorted_memory.py --name a271_dev --devices 3 --development --sample_seeds 17 71 \
    209 --execute
python scripts/study_selective_sorted_memory.py --name a271_dev --summary sorted_271_dev --trace a220_trace
python scripts/measure_selective_delivery.py --collection development --name a272_dev --devices 3 --points \
    full stock fullblend dual25 only25 subset25 bareresolution25 bareunionresolve25 bareunionroot25 ranklate25 \
    rankresolution25 rankroot25 statslate25 statsresolution25 statsroot25 fastlate25 fastresolution25 \
    fastroot25 p25 p40 p55 p70 p85 --seeds 17 --repeats 3 --execute
python scripts/measure_selective_delivery.py --name a272_dev --summary delivery_272_dev
python scripts/audit_selective_delivery.py --name a272_dev --out access_272_dev --traces a220_trace a259b_dev \
    a264_dev a271_dev
python scripts/report_selective_components.py --trace a220_trace --out parts_273_dev
python scripts/report_selective_components.py --trace a244_trace --out parts_273
python scripts/report_selective_dose.py --signal a259b_dev --walk a267_dev --gate a270_dev --out dose_274_dev
python scripts/study_selective_crossed_memory.py --name a275_dev --devices 3 --development --sample_seeds 17 \
    71 209 --execute
python scripts/study_selective_crossed_memory.py --name a275_dev --summary crossed_275_dev --trace a220_trace
python scripts/report_selective_crossed_memory.py --trace a275_dev --out crossover_275_dev
python scripts/study_selective_budget_split.py --name a276_dev --devices 3 --development --sample_seeds 17 71 \
    209 --execute
python scripts/study_selective_budget_split.py --name a276_dev --summary split_276_dev --trace a220_trace
RUNNER=study_selective_serial_pool GPUS=3 bash scripts/study_selective.sh a277_pool
python scripts/study_selective_serial_pool.py --name a277_pool --summary serial_277
python scripts/study_selective_repeatability.py --name a278_dev --devices 3 --development --sample_seeds 17 71 \
    209 --execute
python scripts/study_selective_repeatability.py --name a278_dev --summary repeatability_278_dev --trace \
    a220_trace
python scripts/report_selective_diversity.py --trace a220_trace --out diversity_279_dev
python scripts/report_selective_diversity.py --trace a244_trace --out diversity_279
python scripts/study_selective_label_chart.py --name a280_dev --devices 3 --development --sample_seeds 17 71 \
    209 --execute
python scripts/study_selective_label_chart.py --name a280_dev --summary chart_280_dev --trace a220_trace
```

a277 为串行分配器测试，每个模式重复 32 次。同形输入和四种尺寸轮换都要逐份核对
树参数摘要。不得把串行捕获池的结论直接用于异步多租户场景。
