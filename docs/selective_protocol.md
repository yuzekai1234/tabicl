# Read All, Reason Selectively · 研究协议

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
