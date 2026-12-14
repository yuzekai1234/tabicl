# 追加验证的七个 UCI 分类任务

在首次读取 a244 分数后，原有长表已经不能为新算法提供新的盲测。a260 单独保留以下任务。
选择依据为公开可下载、原生 2–10 类、至少 16384 个训练样本、有易于核对的文件和标签定义，
覆盖类别列、低维连续值、高维稀疏输入及大查询批次，未在本轮开发表或 a244 同名任务内。
该便利样本无法代表所有长表，也没有核实 TabICLv2 上游是否接触过这些表。保留原长表
结果，禁止把追加验证与首轮表平均以覆盖原结论。使用前必须另记模型、种子和计时方案。

## 来源和处理

数据由 UCI Machine Learning Repository 发布，各任务页均标注
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。原压缩包不随仓库分发。
作者与来源见下表。列名统一为位置标识，标签转成字符串，原特征顺序不变。
除表中所述分割与解析外，各方法沿用同一套支持侧预处理。
对独立文件直接使用原生训练与测试，单文件则用 scikit-learn 的
`train_test_split(test_size=.2, random_state=20261213, stratify=y)`，
保留产生的行序。此处的划分只用于本实验。

|任务与作者|来源|处理|
|---|---|---|
|Adult，Becker 与 Kohavi，1996|[UCI 2](https://archive.ics.uci.edu/dataset/2/adult) · [DOI](https://doi.org/10.24432/C5XW20)|两个文件，末列，略过测试文件说明，去掉类别末尾的句点，问号作缺失|
|Connect-4，Tromp，1995|[UCI 26](https://archive.ics.uci.edu/dataset/26/connect-4) · [DOI](https://doi.org/10.24432/C59P43)|单文件，末列，保留 42 个格子的类别值|
|Covertype，Blackard，1998|[UCI 31](https://archive.ics.uci.edu/dataset/31/covertype) · [DOI](https://doi.org/10.24432/C50K5N)|单文件，末列，使用本次分层划分，未采用原论文的小训练集|
|Poker Hand，Cattral 与 Oppacher，2002|[UCI 158](https://archive.ics.uci.edu/dataset/158/poker) · [DOI](https://doi.org/10.24432/C5KW38)|两个文件，末列，保留全部一百万条测试查询|
|MiniBooNE，Roe，2005|[UCI 199](https://archive.ics.uci.edu/dataset/199/miniboone%2Bparticle%2Bidentification) · [DOI](https://doi.org/10.24432/C5QC87)|单文件，首行给出两类事件数，按说明先信号后背景赋类，行位置不作输入|
|Skin Segmentation，Bhatt 与 Dhall，2009|[UCI 229](https://archive.ics.uci.edu/dataset/229/skin%2Bsegmentation) · [DOI](https://doi.org/10.24432/C5T30C)|单文件，末列，保留三个颜色值以及重复行|
|Dota2 Games Results，Tridgell，2016|[UCI 367](https://archive.ics.uci.edu/dataset/367/dota2%2Bgames%2Bresults) · [DOI](https://doi.org/10.24432/C5W593)|两个文件，首列为结果，其余列作特征|

棋局、牌型等任务具有确定的生成规则。同一像素值或相似地块可能跨越划分。这里只检验
未用于本轮选型的数据集上的原生分类目标，不能将它们全部解释为独立采集的自然观测。

## 可复现输入

1. 在本地仓库用 [PowerShell 脚本](../scripts/fetch_selective_uci.ps1) 下载原始压缩档到
   `_tmp_scripts/rars_uci/`，检查 SHA-256。仅将这七份档案以 scp 传到服务器研究目录下
   对应的空目录，不覆盖已有档案。
2. 在 A800 的 tabicl 环境执行 [a260 读取器](../scripts/_selective_uci.py)。
   读取器复核压缩档的逐字节摘要、行数、列数、类别及原始行号完整性。
   生成的清单只含划分指纹与元数据，未运行推理。使用新目录名重跑。

```sh
CUDA_VISIBLE_DEVICES='' python scripts/_selective_uci.py --manifest uci_260
```

|任务|训练 N|查询 Q|列|类别|行号 SHA-256|
|---|---:|---:|---:|---:|---|
|Adult|32561|16281|14|2|`f3da0abbc11a7999bda9cf0ba15cddae59e93bc369c53e46ec6c5e8c86993547`|
|Connect4|54045|13512|42|3|`e9d8ed1e6e3ed7c224ec7fae97db2d56394a63ff0dc3223208f5ea46128204b0`|
|Covertype|464809|116203|54|7|`696caed2185bd84ed874234b5f594e67388acf558c5565020b1002827c8105cd`|
|PokerHand|25010|1000000|10|10|`db6e4ef01b548cc14e92b4ab21f59e1271995e369403f746f1f2203914f57acc`|
|MiniBooNE|104051|26013|50|2|`e519ebf62dbf171c4cbc4b57c0817f7f85cd78cdb9829a6e468d99b13b5a570f`|
|SkinSegmentation|196045|49012|3|2|`2599c2b4a28b9c67a2daea5561fd019c3fdedc0e94fa5945daadce5c9b59fc77`|
|Dota2|92650|10294|116|2|`1ab8b74e699652d7042f128f82d79337f335b2d0392279035222ea4fd9dc32b9`|

## a286 追加验证的冻结方案

**冻结时点**　已读 a244、a228、a229 和前文开发结果。尚未打开 a259 之后新方法在
首轮 47 张表上的复测分数，也未进行下面的七表评测。全部设置锁定于代码 134e4e8。
首轮留出表已经用于提出弱信号和冗余写入的假说。以下追加独立结果只指这七张新表。
同一套脚本在先前 47 个任务上的运行统一作为事后分析。分开报告，不合并平均。

### 主问题与比较顺序

1. 固定四分之一的真实支持行和一个上下文，相对同精度优化全量 `full`，
   平均 ROC-AUC、log loss、最差表和首次预测墙钟时间如何变化。
   主候选固定为 `bareresolution25`，编程入口是
   [CalibratedAnchor](../scripts/_selective_calibrated.py)，不加额外列组，
   `rule="resolution"`，保持 32 棵浅层树、检索、支持折校准、原始标签和
   75/25 的深浅分数融合。写回量先按原方案求得，再乘支持侧预测概率的相对离散度平方根。
   只靠 K 和 U 估计衰减，具体公式见[方法](selective_method.md)。
2. 比较 `only25`，保持有序 K、浅层读数、列编码和输出一致，只关闭行写回。
   比较 `baredual25` 隔离衰减。比较 `subset25` 测整个机制的价值。
   另外以 `fullblend` 对照完整神经支持和同一份末端浅层证据。
   与 `stock` 的差异包含官方估计器与优化路径的其他差异，必须与主比较分别报告。
3. 选择这一候选基于保留原始列输入并在几乎常量的预测下缩小位移的假说。
   在八张开发长表三种子上其 ΔAUC 为 +0.175，原 `dual25` 为 +0.240。
   a263 单种子的冷启动加速分别为 1.57 和 1.52 倍。
   不能根据新表的结果将其他候选改称预先选定的模型。
4. 次要预算固定为 50%。同样比较 `bareresolution50`、`only50`、`subset50` 和
   `dual50`。`fullblend` 始终使用 25% 的浅层划分，不作为 50% 的完全同读出对照。
   额外列组搭配原写回、不写和衰减分别为 `dual25`、`late25`、`resolution25`。
   `bareunionresolve25` 加入精确列对和类条件矩，和相同证据不写的 `bareunionlate25`
   及对应全量 `fullunion` 比较。`bareroot25` 为后验行转移核的平方根对照。
   不使用额外探针、第二个神经视图、按表名的规则或按测试成绩选择参数。

### 统计、预算与耗时

- 同一分类检查点及特征视图，预处理种子 42，AMP、首个列模块 FP32。
  官方默认精度的 `stock` 另列。K 向上取整。每层恰有 K 个支持状态和 Q 个查询，
  K² 个支持对及 KQ 个查询对，12 层各调用一次。无摘要及额外支持探针。
  同一组主动干预的 K 行和顺序核对 SHA-256。每个种子的预测分别计分。
- 完整查询，先平均种子，再平均同一任务内划分，再等权平均任务。
  ΔAUC 为候选减参照乘 100，log loss 为自然对数之差，保留符号。报告胜表、
  中位、最差表、退化超过 0.2 和 0.5 点的数量及删掉增益最大一表后的均值。
  按整表配对重采样 20000 次和 95% 描述区间。七个任务样本量小，不做非劣性结论。
- 每张表独立进程。支持种子 17 的所有 27 点都预热一次并审计逐层 trace，
  再随机交错三次，从新建模型、加载本地权重、fit 至整批 predict_proba 返回。
  取划分内中位时间，汇总用配对速度比几何均值。数据下载和打分不在计时内。
  另外 71、209 只评估 16 个依赖选行的模型各一次，不重复计入速度。
  每个划分共 140 条记录，UCI 应为 980 条，复测为 9940 条。
- 时长参照为普通分层抽样使用 25、35、40、50、55、65、70、80、90% 和全量。
  只按首种子的实测时间在对称 10% 时长带内取最近点，另报不超时的最大支持行数。
  同 K 的普通分层与精确相同行的 `subset` 分开列。每张表任一划分无法匹配时，
  保留在覆盖率分母，排除出相应规则下的质量差均值。额外报告完整表数。
- 标准流程先试同尺寸人工输入。若需修复程序、设备容量或统计错误，保留原始记录，
  按原估计对象重新校验。不得从失败任务删掉困难样本或换参数。每张卡独立串行，
  具体空闲卡号与分配顺序可变。七表评测和复测可以按资源分开启动。

### 命令

在服务器独立部署目录，激活 tabicl 环境。[配方](../scripts/run_selective_external.sh)默认
只做元数据检查。实际执行用 tmux，换未使用的运行名并在各处一致引用。涉及 a259、
a264、a267 的复核在这些对照完备后执行。

```sh
bash scripts/run_selective_external.sh a286_uci uci 3,4 execute
python scripts/measure_selective_delivery.py --name a286_uci --summary external_286
python scripts/audit_selective_delivery.py --name a286_uci --out access_286
bash scripts/run_selective_external.sh a286_again followup 0,1,2,5 execute
python scripts/measure_selective_delivery.py --name a286_again --summary followup_286
python scripts/audit_selective_delivery.py --name a286_again --out access_286_followup --traces a244_trace \
    a259_signal a264_moments a267_walk
```
