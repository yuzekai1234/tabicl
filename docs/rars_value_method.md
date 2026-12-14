# 分类方法、账单与复现

[主协议](rars_value_protocol.md)　[简化方案的预先约定](rars_value_extension.md)　[机制对照](rars_value_interventions.md)　[上一阶段](rars_improvement.md)

## 一次预测经过哪些计算

目标是用同一批未进 ICL 的数据同时构造可读的预测分数和行间关系。原始输入分为有标签的训练表 $D$ 和无标签查询 $Q$。$N=|D|$，$K=\lceil N/4\rceil$，$A$ 表示有序的入选行，$U=D\setminus A$。只有 $A$ 和 $Q$ 进入冻结的列编码、行编码和 ICL，绝不在 ICL 中添加摘要行、复制行或未入选行。对超过十类的任务使用两个冻结分类头，共享同一批行，计费两次。

### 类内覆盖与分布偏差

[选行](../scripts/_rars_value_selection.py)先按 $\sqrt{n_c}$ 分配各类配额，约束在 $1$ 到 $\max(1,\lfloor n_c/2\rfloor)$，用余量补齐整数配额。先抽取初始行，接着在类内独立交换。每列的训练中秩被分到八个箱，每一列及其箱有一个固定抽样种子产生的 128 维高斯向量。行表示是所对应向量之和，除以 $\sqrt{128d}$。同类按约 4,096 行分块，块内建立高斯核 $K_{ij}=\exp(-\|h_i-h_j\|^2/2)$。设块大小 $b$，已入选数为 $s$，$r_i=\mathbf1_{i\in A}-s/b$。六轮随机配对，每次仅当下式小于 $-10^{-5}$ 才用未选的 $v$ 替换已选的 $u$。

$$
2[(Kr)_v-(Kr)_u]+K_{uu}+K_{vv}-2K_{uv}.
$$

这是 $r^\top K r$ 的实际差值，最终按训练行原位置升序排列。优化的是块内经验分布，不保证每张表的准确率上升。配额和交换读取了所有训练标签。后面所有可见比例均指这一步之后允许使用的数据量。

### 测量与校准

[原始测量](../scripts/_rars_value_read.py)对每个参考集和接收行产生若干按类排列的数值，所有标签来自当前参考集。

| 符号 | 统计 | 成本与限制 |
|---|---|---|
| G 和 C | 类条件矩的相对似然，白化局部密度、半径 | C 保留每类至多 8,192 个参考点 |
| N 和 V | 同一个监督对角度量上的连续核质量和近邻秩、距离 | 至多 24,576 个点。V 只用于部分单校准方案 |
| E、B 和 H | 等值键，留一筛选的单列及双列分箱，整行相等和至多一列不同的计数 | H 只用于部分单校准方案。参考计数和检索另有非矩阵代价 |
| R | 三次共享中心的拉普拉斯核岭估计，按函数梯度协方差更新距离 | 最多 3,072 个中心。求解和特征分解单列 |
| T 和 X | CatBoost 与 ExtraTrees 的对数类分数 | 树在表内监督拟合。T 为 320 步、深度 7，X 为 64 棵、深度上限 24 |

[类共享似然](../scripts/_rars_value_fit.py)将每类的各项测量看作同一条件对数似然的特征。设 $\phi_{igc}$ 是样本 $i$、组 $g$、类别 $c$ 的特征向量。非树组按校准集的类内均值居中，除以跨类平均方差的平方根及组宽的平方根，前一项下界为 0.1。树分数已有对数单位，减去平滑偏置 $b_c=\log(\widehat n_c+1)$ 的类中心化形式。用类间共享的系数 $w_g$ 和按类的截距 $\alpha_c$，优化

$$
z_{ic}=b_c+\alpha_c+\sum_g m_{igc},\quad m_{igc}=\phi_{igc}^{\top} w_g,
\quad \min \sum_i \omega_i[-z_{iy_i}+\log\sum_c e^{z_{ic}}]+2\|(\alpha,w)\|^2.
$$

权重 $\omega$ 把校准样本的类频率校正到目标总体，并归一化为均值 1。目标计数包括 U 实际计数及可见 A 校准折按接收比例放大的计数。六次带回溯的 Newton 更新。类别方向公共常数在 softmax 中抵消。参数只在当前表估计，TabICLv2 的权重始终不变。

- 把 A 分为两个接收折。A 的原始测量全部从 U 得到。给某个接收折计算校准系数时，只用另一折的 A 标签。U 的测量通过 U 内三折交叉拟合产生。给 Q 预测时可用 A 全体和 U 的折外测量来校准。没有用 Q 的标签或 Q 的总体分布拟合任何浅层参数。
- 锁定主方案按 G、N、C、E、R、B 和树分数组的顺序。第一套似然在可见的 A 校准折拟合，向 Q 外推时参考 U。第二套在该折与 U 折外测量上联合校准，向 Q 外推时参考 D。两组分数 $z$ 和贡献 $m$ 分别等权平均。
- [单一校准](../scripts/_rars_compact_score.py)把 G 与 C、N 与 V、E 与 B 与 H 分别合组，R 和树各自成组。可见 A 与 U 的折外测量各占一半总权重，拟合一套系数，对 Q 的两份原始测量先平均。单树方案只用 T，去核方案进一步去除 R。无树、增树以及分别去掉新增测量与分组的控制均重新估计。简化程度要同时考虑基本测量、底层估计器、参考集拟合次数和最终校准器，不能把同一似然的不同输入称作没有拟合浅层模型。
- 一次冷预测按 D、U 和 U 内三个子训练集计五次参考拟合，即使实验批量复用了 D。双总体设计一共解六个校准问题，单一校准解三个。交叉拟合保证接收行没有直接提供自己的测量标签。被选入 A 这一事实、配额和先验仍然依赖训练标签。在写回中使用了 A 上已知的总体类别比例，不能把整条路径称为与接收标签统计独立。

### 从分数到冻结行表示

[写回与解码](../scripts/_rars_value_write.py)只在进入第一层 ICL 之前做一次加法。对每个原生头分别计算。用 $M$ 表示联合类别映射到当前数字的边缘化矩阵。类别数不超过十时它只改变顺序。超十类时先用种子 42 的排列，序号 $j$ 的两位是 $j\bmod 10$ 与 $(j+\lfloor j/10\rfloor)\bmod 10$，再按 42、43 两个种子分别打乱十个位置。两位联合在 100 类以内单射。

设 $\Delta$ 为 D 与 A 加一平滑频数之比取对数后沿类居中的向量，用于补偿按平方根配额带来的偏差。把 $p_i=\mathrm{softmax}(z_i-\Delta)$ 转到支持行先验，$g_i=Mp_i$，$\pi$ 为 A 的该位经验频率。对第 $c$ 个原生类别，将冻结支持行未加标签的平均向量 $\bar h$ 与该标签嵌入相加。通过第一层的预归一化、值投影和输出投影形成字典，再沿类居中。

$$
B_c=\operatorname{center}_c\big(W_O W_V\operatorname{LN}(\bar h+e_c)\big).
$$

对原始组贡献按给定数字后的联合类后验加权，得到每个原生数字的贡献 $m'_{igc}$。这是边缘对数概率对原始类别分数变化的一阶传递，随后再对数字类别居中。定义

$$
R_i=(g_i-\pi)^\top B,\qquad
L_i=(\log g_i-\log\pi)^\top B,\qquad
D_i=\sum_g s_g\odot\big[(m'_{ig}-\overline m'_i)^\top B\big].
$$

这里 $\overline m'_i$ 是沿组维的均值。$s_{gd}=(-1)^{\mathrm{popcount}(g\mathbin{\&}d)}$ 为固定 Walsh 符号。对数的概率下界为 $10^{-4}$。组内中心化使各组之和为零，不意味着组残差与最终读出独立。分别把 L、D 的 Frobenius 范数匹配到 R。对于 A，每半折单独估计比例。对于 Q，仅用 A 全部折外行作比例参考。缩放分母下界 0.001，比例上限 100。最终写入量为两项缩放结果各乘 0.25 后相加。A 仍保留真实标签，冻结模型在两侧共同变化的表示上执行剩余全部推理。

原生分数先加相应数字的 $\Delta$。一位时，最终分数为 $0.40s+0.60z$。两位时，从 $z$ 的 softmax 出发做 12 次固定更新，约束联合分布及其两位边缘。目标为

$$
0.60\,\mathrm{KL}(q\Vert\mathrm{softmax}(z))
+0.40\sum_{j=1}^2\mathrm{KL}(M_j q\Vert\mathrm{softmax}(s_j)).
$$

有限更新不宣称精确求解。无输出融合的两位对照在合法码上将两位 logits 直接相加。写回和关闭写回两个分支共享 z、编码、权重和解码，另有权重曲线。只有这对分支的同权重比较能归因于写回。比较单独组残差时，还需报告同幅度共识对照。用独立类别映射或不同原始行的全量模型只作性能参考。

### 选行后能读多少行

[读取范围](../scripts/_rars_value_access.py)与主方法分开。在相同 A 上，用种子加 1217 打乱 U，嵌套地选取 $\lceil pN\rceil-K$ 行，与 A 合并后按原位置排序并物理切表。三档都是同一两个接收半折。对某一半折，将对面折的现有顺序再平分成 F 和 C。只用 F 和该档可见的 U 拟合原始测量，C 用于校准。给接收行和 Q 预测，两次 Q 的写回分数和贡献取均值。输出在该档全部可见行上重拟合测量，组合两套校准器的结果。每档共三次参考拟合。预处理、配额及最初选行读取完整训练表。100% 档只与同一套两折方法的较小档作读取量归因。

交叉对照另固定输出侧在完整训练表，变动写回侧。写回使用本档的先验转换，输出端重拟合及加到原生分数上的先验校正归输出侧。交叉档不是一条单预算推理。它们不进入正式三档的 FLOPs 表。

### 资源口径

冻结模型使用项目的 [上下文成本](../scripts/_selective_flop_context.py) 和原评测协议。读写和选行的矩阵乘法按每次乘加两次浮点运算计。加总选行、浅层测量与校准、表示写入、冻结神经网络得到单次预测的矩阵 FLOPs。总节省率是 $1-\sum_t F_t/\sum_t F_t^{\rm full}$，其中每张表先平均试验与划分。逐表节省率的算术均值另报。求解另按记账器口径计入扩展预算，特征分解另按 $10d^3$ 作估算。树拟合、树查询路由、排序、查找、归一化和访存不会被等同为矩阵 FLOPs。路由数量不能代表训练时间或等效 FLOPs。多种干预重跑费用属于评测开销。部署单次预测只走指定分支，不需要额外跑一遍对照。

## 运行方法

### 无测试标签入口

在 A800 的独立部署副本中，使用 [predict_rars.py](../scripts/predict_rars.py)。每次传入一张表的训练特征、训练标签及待预测特征，返回类别顺序、概率、入选位置、分数和原生调用次数。该函数不接收测试标签、表名、划分名、缓存或参考分数。训练列必须有有效变异，预算能覆盖全部类别，表内子折要满足所选估计器的拟合条件。代码覆盖原评测的 2 至 100 类配置。一个进程绑定一个 GPU。对于独立推理，不需要以下评测数据表与基准结果文件。

```python
from predict_rars import predict_rars

answer = predict_rars(X_train, y_train, X_query, seed=17, recipe="main", arm="proposed")
labels = answer.classes[answer.probabilities.argmax(axis=1)]
assert len(answer.indices) == (len(X_train) + 3) // 4
```

`seed` 是实际的表内随机种子。精确重放基准时从 draws.csv 取 seed，不能直接用 trial 代替。`recipe` 可取 main、cat、compact、lean、nonparametric、forest、without_shell、plain。`arm` 可取 raw、prior、write、direct、late、proposed。具体含义见主报告。出于数值可重复性，入口默认固定同位类别的求和顺序，单校准的近邻加权投票也固定求和顺序。原始配置可用 `fixed=False` 复现，极少量输出可能出现不同的末位。

### 部署依赖与基础检查

代码来自隔离分支 `codex/rars-improvement`。部署副本位于 `/data/yzk/tabicl_branches/rars-improvement/locked`，依赖在其同级 vendor 中，数据和权重沿用[前一阶段协议](rars_protocol.md)。只上传修改的源文件到独立副本相同相对路径。以下均为服务器命令，长作业在独立 tmux 会话中运行。各阶段必须使用新运行名，重做完整实验应在没有旧 results/value 的新隔离副本中执行，不能覆盖已完成的结果。

```sh
source /home/yzk/miniconda3/etc/profile.d/conda.sh
conda activate tabicl
cd /data/yzk/tabicl_branches/rars-improvement/locked
export PYTHONPATH="$PWD/../vendor:$PWD/src:$PWD:$PWD/scripts"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=4
mkdir -p logs/value results/value
python -m pytest -p no:cacheprovider -q tests/test_rars_value.py tests/test_rars_interventions.py tests/test_rars_audit.py
```

官方分类权重文件为 `tabicl-classifier-v2-20260212.ckpt`，SHA-256 为 `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0`。独立重放保留项目 v2.0.0 预测一致性夹具及其匹配权重，没有用夹具替代论文权重。测试使用独立 PYTHONPATH，确认导入的是隔离部署的 src。评测不更新任何基础模型权重。

### 重做正式复测

下方是较简单的分阶段重放顺序。实际运行将构建证据和已完成划分的推理并行安排，分别由多个会话用原子领取文件取得任务。单个阶段也可用相同参数串行重放。每个流程在完整 1,340 个划分上运行，单次试验号为 17、71、209。选行、读取与推理由 [主驱动](../scripts/study_rars_value.py) 分开，后续步骤只接受前一步完成的文件。数据清单及任务排序与之前的评估一致。

```sh
bash scripts/run_rars_value_full.sh reference 0 8
bash scripts/run_rars_value.sh builds 0 8 32 main
bash scripts/run_rars_value.sh scores 0 8 8 predict
bash scripts/run_rars_value.sh reads 0 8 32 access
bash scripts/run_rars_value.sh scopes 0 8 8 ratios
python scripts/report_rars_value.py --out results/value/report
```

运行参数依次为新名字、第一张 GPU 的物理编号、连续 GPU 数量、工作进程数和阶段。若证据仍在生成，后两类打分进程可加 `--watch 3600`，表示追平后等待新证据的秒数。失败领取记录不会自动当作成功，检查 logs/value 及 results/value/runs 中的逐任务日志，再用新名字和 `--indices` 指定要补跑的序号。汇总遇到缺表、重复划分、行顺序指纹变化或原始分数不一致都会停止。独立 [全量重放](../scripts/audit_rars_value_full.py) 遵循原协议的逐位 softmax 后还原类别再相乘的 FP32 顺序。上阶段的 [1,340 个划分清单与原分数](rars_value/reference/splits.csv) 已附，原服务器路径为 `results/report/splits.csv`。如果新副本没有上阶段输出，只在计分时将 `--history` 指向这份清单所在目录。上阶段的指标不参与任何预测。

### 读写核对及补充复测

```sh
python scripts/audit_rars_value_predictions.py 0 1
python scripts/audit_rars_value_predictions.py 0 1 --access
python scripts/report_rars_value_review.py --out results/value/review
python scripts/replay_rars_value.py --worker 0 --workers 1 --out results/value/sealed
bash scripts/run_rars_compact.sh trees 0 8 32 forest
bash scripts/run_rars_compact.sh single 0 8 8 score
python scripts/report_rars_compact.py --out results/value/compact/report
python scripts/replay_rars.py collect 0 1
python scripts/replay_rars.py compare 0 1
```

在独立的 [归档核对](../scripts/audit_rars_value_predictions.py) 中，评分端重新载入归档预测，计算分类翻转、查询与训练输入不完全相同的子集、调权和温度方向的无标签投影。[原版重放](../scripts/replay_rars_value.py) 和 [统一入口重放](../scripts/replay_rars.py) 的标签屏蔽操作都在内存内进行，TALENT 不打开查询标签文件。归档只在新预测已生成后用于比较。全部原始树输出和逐行 logits 留在服务器，不能把这些中间文件当成新任务的先验。

### 浮点加法和严格配对

原版在多个原始类映射到同一位时用 CUDA 的 index_add_。相同输入的不同执行会有浮点加法顺序差异。读出层和写入层都会发生，尤其是写回经过后续半精度计算，可能改变少量类别。保留全部原始分数，对所有 12 张超十类表统一改用固定次序求和进行敏感性复核，包含最初恰巧逐位相同的任务。没有根据测试结果选择是否重算。归档的原始证据和顺序不变。按表、划分和试验号记录各分支的最大概率差与类别翻转数，指标和差值不作舍入后再计算。

```sh
python scripts/audit_rars_coded.py main
python scripts/audit_rars_coded.py access
python scripts/audit_rars_votes.py 2
bash scripts/run_rars_stable.sh stable 0 8
python scripts/report_rars_value.py --fixed-codes --out results/value/fixed/report
python scripts/report_rars_compact.py --ordered --primary results/value/fixed/report --out results/value/fixed/compact_report
bash scripts/run_rars_interventions.sh splitmessage 0 8 8 components --native-only
bash scripts/run_rars_interventions.sh swapread 0 8 8 cross --native-only
python scripts/report_rars_interventions.py --out results/value/interventions/report
```

两项机制干预对原版要求逐位一致。原版归约顺序导致的不一致记录完整保留。对 12 张双位码表，机制报告只读取固定顺序下独立复算并完全匹配的结果，核对与原版差值。未编码的 226 张表沿用原计算。早期实现的机制驱动在遇到非确定的双位码归约时会留下失败票据。后续统计从独立的固定顺序目录读取这部分完整结果，任何其他未解释的不一致都会使汇总中止。

单校准在 V 上还有一处与位编码无关的求和漂移。[四次运行核对](../scripts/audit_rars_votes.py)固定所有树测量，在一次 46 类任务上重做原始测量两次。五种参考集里均只有 V 的指纹不同，四种使用 V 的估计发生改变。把逆距离权重按类别掩码在近邻轴上求和后，两次独立计算的全部上游测量、校准分数和下游输出逐位一致。整数计数和最小距离不变。没有把这项变化归因于类别编码或写回。

因此保留原始单校准结果，另用 [稳定复算](../scripts/audit_rars_stable.py) 对全部 1,340 个划分、每个试验、每个删减版本各算两遍，先核对两次估计完全相同，再比较与原来的偏移。原始投票的顺序无法从已保存的原始 logits 唯一还原。两种不用 V 的方案仍须精确复现原始校准指纹。所有方案都保留原始树测量、行和标签编码，不改变矩阵乘法次数。早期只改双位码的补充核对脚本保留作问题记录，不用于生成稳定复算报告。

```sh
python scripts/replay_rars.py collect 0 1 --ordered --recipes compact
python scripts/replay_rars.py compare 0 1 --ordered --recipes compact
python scripts/audit_rars_boundaries.py scan --out results/value/boundaries
python scripts/audit_rars_boundaries.py score --out results/value/boundaries
```

最后两条对应[输入边界检查](rars_value_boundaries.md)。扫描只用输入及官方索引，评分只对原预测叠加布尔筛选，不重新预测。行掩码、校准后的逐行分数和节点级测量只留在隔离服务器。

### 统计单位

TabArena 为 38 表的 10 次重复三折，30 张二分类表报告 AUC，8 张多分类表报告自然对数损失。TALENT 为 200 表的固定测试集，主要看准确率。各次先算指标，再平均三个试验、同一表的所有划分，最后等权平均各表。两套件都报告准确率。原始 CSV 中准确率为 0 到 1 的值，差异用百分点，AUC 用原值，Log Loss 改善按对照值减试验值。跨单位只合并胜平负。绝对差不超过 $10^{-12}$ 视作平。表级成对 bootstrap 为 30,000 次，种子 20261213。双侧符号检验去掉平局，未做多重比较校正。表间相关、内部开发反复访问同一表、不同重复之间共用原始样本都会限制区间的解释。TALENT 的三次抽样反映同一官方划分的选行稳定性。
