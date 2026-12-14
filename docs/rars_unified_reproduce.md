# 统一方案的复现、归档和故障记录

[结果入口](rars_unified.md) · [锁定稿](rars_unified_protocol.md) · [汇总独立核算](rars_unified/verification/verified.csv) · [逐档胜负复核](rars_unified/verification/increments.csv) · [校验清单](rars_unified/archives.csv)

## 1 使用哪个版本

正式方案按提交 `9cf860e` 的预先约定执行。代码位于独立工作树 `C:/Users/Administrator/.codex/worktrees/rars-improvement/tabicl`，分支 `codex/rars-improvement`。服务器 `A800-80G-8` 的私有部署根目录为 `/data/yzk/tabicl_branches/rars-improvement/locked`。不需要训练，不生成新检查点。回归原分支保留，研究代码只在本工作树集成。原回归实验 e0ce98f 的作业和数据目录只读。

论文汇总使用[统一变换](../scripts/_rars_unified.py)、[共同配方](../scripts/_rars_rei_recipe.py)、[分类入口](../scripts/predict_rars.py)、[回归入口](../scripts/predict_rars_continuous.py)。复用当前冻结权重。以下示意代码在服务器、当前工作树的 `scripts` 可导入时执行。`x` 和 `query` 是同列同序的 pandas DataFrame，`y` 是只含训练标签的一维数组。`seed` 应填逐次表里记录的实际种子。`17,71,209` 是生成种子时使用的试验号，两者不可互换。

```python
from predict_rars import predict_rars as classify
from predict_rars_continuous import predict_rars as regress

result = classify(x, y, query, seed=seed, recipe="union", arm="proposed", fixed=True)
prediction = result.classes[result.probabilities.argmax(axis=1)]
no_write = classify(x, y, query, seed=seed, recipe="union", arm="late", fixed=True)

mean_single = regress(x, y, query, seed=seed, n_estimators=1)
mean_multi = regress(x, y, query, seed=seed, n_estimators=requested_views)
```

两种任务各自传入对应的训练表。分类入口保留了旧配方默认值，要显式指定 `union`。确保 K 足以覆盖全部类别并能完成折外拟合。回归多视图按 TabArena 8、TALENT 32 请求，实际数受原生实现与变量数限制。部署只需一个预测分支。论文中分类严格配对另用同一次运行里共用的浅层分数，回归固定宽度供体使用[正式驱动](../scripts/study_rars_reg_union.py)，两次独立的部署调用不能实现锁死逐查询融合权重。

## 2 服务器环境与只读前置

- Python 3.10.22，tabicl 2.3.0.dev0，torch 2.13.0+cu129，CUDA 12.9，NumPy 2.2.6，pandas 2.3.3，SciPy 1.15.3，scikit-learn 1.7.2，CatBoost 1.2.8，XGBoost 3.2.0。绘图用独立路径的 Matplotlib 3.10.9。模型和研究代码以项目源文件为准，不依赖同名的其他部署。
- 分类权重 `/data/yzk/tableicl/checkpoints/official/tabicl-classifier-v2-20260212.ckpt`，SHA-256 为 `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0`。
- 回归权重 `$TABICL_CHECKPOINT_DIR/tabicl-regressor-v2-20260212.ckpt`，SHA-256 为 `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a`。预测一致性测试另用原有 v2.0.0 夹具与匹配权重。
- TabArena 由 `RARS_BENCH` 下的划分与数据确定，分类 TALENT 位于 `/data/yzk/tabicl/_tmp_scripts/paper250115/talent/data`。历史分类划分参照为 `/data/yzk/tabicl/results/selective/paper_clf346/selective_paper_splits.csv`。回归 TALENT 用下方路径。原回归输出 `/data/yzk/tableicl/rars_reg_1213/{paper_v2,check_v2,read25_v2,read50_v2,read100_v2}` 含旧版预测、原生 Full 和对照。新运行只读它们以逐值比对，既不改写也不用于新配方选参。缺少这些项目私有数据时，独立预测入口仍可用，不能直接复刻本文完整对照与审计。

### 环境

只在服务器运行下列命令。部署仅按路径上传改过的脚本和测试，不上传日志和结果。先进入独立 tmux 会话。示例使用 GPU 4–7。下文命令给出**干净副本的顺序重放**。已归档根目录里的实验名、报告目录和任务领取标记不能再次占用。向新部署迁移时先同步调整各启动器顶部固定的根路径和原数据依赖，保留已封存实验。只做核对时直接读取下文归档即可。

```sh
source /home/yzk/miniconda3/etc/profile.d/conda.sh
conda activate tabicl
cd /data/yzk/tabicl_branches/rars-improvement/locked
export PYTHONPATH="$PWD/../vendor:$PWD/src:$PWD:$PWD/scripts"
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=4 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export RARS_RESULTS="$PWD/results/unified/reg"
export RARS_BENCH=/data/yzk/tableicl/benchmark
export RARS_TALENT=/data/yzk/tabicl_rars_reg_1213/data/talent/data
export TABICL_CHECKPOINT_DIR=/data/yzk/tableicl/checkpoints/verify_selective_20261213_0245
mkdir -p logs/value logs/unified results/value "$RARS_RESULTS"
python -c "import tabicl; print(tabicl.__file__)"
```

## 3 分类

若已有经过审核的 `results/value/fixed/{report,compact_report}`、`results/value/compact/scores`、`results/value/frame` 和对应原生与测量缓存，可直接进入统一复测。否则先重放[选行与旧版参考](rars_protocol.md)和[单校准读取](rars_value_method.md)。下方依次重建旧版对照、全量、浅层与固定的类别编码和概率求和顺序。旧版的 `main`、`forest` 与后续的 `union` 是不同配方。

```sh
bash scripts/run_rars_joint.sh previous final 8
python scripts/report_rars_joint.py --run results/previous --out results/report
bash scripts/run_rars_value_full.sh reference 4 4
bash scripts/run_rars_value.sh builds 4 4 12 main
bash scripts/run_rars_value.sh scores 4 4 4 predict
bash scripts/run_rars_value.sh reads 4 4 12 access
bash scripts/run_rars_value.sh scopes 4 4 4 ratios
python scripts/report_rars_value.py --out results/value/report
bash scripts/run_rars_compact.sh trees 4 4 12 forest
bash scripts/run_rars_compact.sh single 4 4 4 score
python scripts/report_rars_compact.py --out results/value/compact/report
bash scripts/run_rars_stable.sh stable 4 4
python scripts/report_rars_value.py --fixed-codes --out results/value/fixed/report
python scripts/report_rars_compact.py --ordered --primary results/value/fixed/report --out results/value/fixed/compact_report
bash scripts/run_rars_frame.sh framefull 4 4
python scripts/report_rars_frame.py --out results/value/frame/report
```

正式分类使用 1,340 个划分，每个 3 次抽样。六种主要读出逐次核验。`secondary` 生成同类码及主指标对照。`envelope` 在预测封存后才用标签计算只调权重的可达界，不作为推理规则。

```sh
bash scripts/run_rars_union.sh union01 4 4 2
python scripts/report_rars_union.py --verify-logits --out results/value/union/report
python scripts/report_rars_union_secondary.py --out results/value/union_secondary
python scripts/audit_rars_envelope.py 0 1 --recipe union
python scripts/report_rars_envelope.py --root results/value/union_bounds --primary results/value/union/report --out results/value/union_bounds/report
```

## 4 回归

先准备折外测量。`study_rars_reg_bank.py` 复用 e0ce98f 配方的选择和提取，以训练数据、试验号和输入摘要确定缓存。每个表的 3 次抽样共用相同划分。验证数据与正式数据独立汇报。多视图和单视图分别完成 490 个正式划分。每份报告使用独立保存的原生和历史预测核验输入、端点及成本。不能先看某个臂的测试结果再删掉负例。

```sh
bash scripts/run_rars_unified.sh bank01 4 4 1 study_rars_reg_bank.py --panels check formal
bash scripts/run_rars_unified.sh urcheck01 4 4 1 study_rars_reg_union.py --panels check
python scripts/report_rars_reg_union.py --panel check --out ujcheck1
python scripts/report_rars_reg_envelope.py --source ujcheck1 --out ujcheck_bounds
bash scripts/run_rars_unified.sh urpaper01 4 4 1 study_rars_reg_union.py --protocols paper
bash scripts/run_rars_unified.sh ursingle01 4 4 1 study_rars_reg_union.py --protocols single
python scripts/report_rars_reg_union.py --protocols paper --out uj_paper
python scripts/report_rars_reg_union.py --protocols single --out uj_single
python scripts/report_rars_reg_envelope.py --source uj_paper --out uj_paper_bounds
python scripts/report_rars_reg_envelope.py --source uj_single --out uj_single_bounds
```

## 5 读取比例、通路交叉和原始输入对照

注意回归构建三档的脚本名末尾是复数 `banks`，它与第 4 节构建原配方测量的 `bank` 区别在于统一两折交叉拟合。[分类与回归方案差别](rars_unified_read.md)单列。先在每种读出规则内完成所有供体和接收者，固定遍历顺序与实际初始视图。只把同一权重对相减叫作写回的净增益。

```sh
bash scripts/run_rars_unified.sh uaccess01 4 4 1 study_rars_union_banks.py
bash scripts/run_rars_unified.sh uadose01 4 4 1 study_rars_union_access.py --watch 7200
python scripts/report_rars_union_access.py --out results/value/union_access/report
bash scripts/run_rars_unified.sh uraccess01 4 4 1 study_rars_reg_banks.py
bash scripts/run_rars_unified.sh uradose01 4 4 1 study_rars_reg_union_access.py --watch 5400
python scripts/report_rars_reg_union_access.py --sources uj_single uj_paper --out uj_access
python scripts/verify_rars_unified.py --out uj_cross02
python scripts/report_rars_read_paths.py --out uj_paths
bash scripts/run_rars_unified.sh ucinput01 4 4 1 study_rars_union_inputs.py
python scripts/report_rars_union_inputs.py --task classification --out uj_columns
bash scripts/run_rars_unified.sh urinput01 4 4 1 study_rars_reg_union_inputs.py --protocols paper single --watch 7200
python scripts/report_rars_union_inputs.py --task regression --out uj_regcolumns
```

## 6 独立重放与图表

[脚本](../scripts/run_rars_integrity.sh)在新的进程中分别生成和比较预测。禁用增量缓存后重新调用公开预测入口。分类使用 11 组预定输入，每组重算 6 个分支。[66 项分类核验](rars_unified/replay_classification.csv)的 logits 和概率最大差为 0，决策全部相同。[20 项回归核验](rars_unified/replay_regression.csv)的预测最大差为 0。另用[独立计算](../scripts/verify_rars_unified.py)从表级结果核查 64 条主效果或读取档位和 8 组递增统计。这个核对不以单张卡的重放样例代替全基准。

```sh
bash scripts/run_rars_integrity.sh ujreplay01 collect
bash scripts/run_rars_integrity.sh ujmatch01 compare
python -m pytest -p no:cacheprovider -q -rs tests/test_rars_*.py /data/yzk/tabicl/tests/test_prediction_consistency.py
```

机制分析的复现命令和每种干预的辨识限制分别见[路径移植](rars_unified_mediation.md)、[前馈与符号](rars_cascade.md)、[共同方向](rars_geometry.md)、[相似性](rars_similarity.md)和[双边交互](rars_bilinear.md)。训练内分类每 3 个抽样号组成一组，原始 `reproduce.sh` 包含对应命令。方法冻结前的[开发账本](rars_unified_development.md)和此后的[补充比较](rars_unified_followup.md)使用不同的索引。机制统计与正式预测相互独立。服务器保有对应结果目录时运行下列绘图命令。图中每个点的数据和误差条已与 SVG、PDF 一起存入 [figures](rars_unified/figures/)。

```sh
export MPLCONFIGDIR="$PWD/../figvendor/.mpl"
export PYTHONPATH="$PWD/../figvendor:$PYTHONPATH"
python scripts/plot_rars_unified.py --out ufig5 --panels mechanism matching formal access
```

## 7 从结论找到原始记录

工作树 `docs/rars_unified/` 中的表格与图形可直接查看。体积较大的日志、逐划分及逐抽样记录用 scp 拉回 `results/rars_value`，分类开发为 `results/rars_write`。这些目录按项目规范由 Git 忽略。打包文件按同名子目录解开，目录内仍保留服务器相对路径。归档清单中的 `local` 相对于工作树，`remote` 相对于部署根目录。压缩包均核对两端字节的 SHA-256。[清单](rars_unified/archives.csv)记录这些外部文件，不能靠一次 Git clone 得到全部附件。逐次张量、输入缓存和原始概率文件保留在 A800 的相应实验目录，未作为论文数据公开。

| 资料 | 压缩包名（省略 .tgz） | 主要内容 |
|---|---|---|
| 分类主结果 | `uclass1`、`usecond1`、`uclass_bound` | `results/value/union/report/` 的逐次分数、计费、同码全量和调权界 |
| 回归验证 | `ujcheck1`、`ucheckenv` | 检查面板和权重界 |
| 回归正式 | `uj_paper`、`uj_single`、`up_bounds`、`us_bounds` | `results/unified/uj_paper/` 等目录的 draws、splits、receipts 和资源分解 |
| 浅层读取 | `uadose1`、`uj_access`、`uj_paths` | 嵌套访问、固定输出、两路交叉 |
| 拼列 | `uj_columns`、`uj_regcolumns` | 输入对照与完整的同宽控制 |
| 复核 | `ureplay1`、`uj_cross02`、`ufig5` | 独立预测重放、逐表重算、最终四组图 |
| 路径与方向 | `ujroute1`、`uared`、`uj_cascade`、`uj_rot2`、`uj_gram` | 原生轨迹、汇总和等距变换对照 |
| 相似性 | `uj_similarity`、`uj_boost`、`uj_read`、`uj_scale`、`uj_bilinear` | 双边项重放、近似、替换和干预 |
| 开发 | `dev134` 起、`uj_dev` 及各回归作业报告 | 分类三划分的完整逐表结果、各臂的训练内统计与命令 |

路径示例为 `results/rars_value/uj_paper/results/unified/uj_paper/draws.csv`。分类开发可用 `results/rars_write/dev180/results/write/uroute1/part_0.jsonl` 对照[命令表](rars_unified/development/classification_runs.csv)。需要恢复日志时按清单校验后只解开相应压缩包。历史分类最早的基线另存于 `results/rars/bundle.tar.gz`。

### 阶段性归档

[文件清单](rars_unified/archives.csv)列本阶段已核对的 391 份压缩包（1,328,437,981 字节），按本地相对路径、独立部署相对路径与 SHA-256 逐份对应。Git 内保留论文数据和必要复核表，完整逐次档案在工作树忽略目录与服务器。归档包括预检和旧版本，不能把归档数视为独立试验数。另有[离线逐表检阅](rars_unified/review.html)及其[数据核验记录](rars_unified/review_manifest.json)。

- [分类局部核](rars_near_official.md)使用 uj_near_official、uncfdata、uj_near_boundaries。原始主方法和补充互相独立地保留。
- [样条核](rars_spline_kernel.md)使用 uj_splk、uj_splk_repeat 和 uj_spline_check。后者是回归 20 表核对集。分类样条正式补充未纳入。
- [独立推理接口](rars_inference.md)的归档为 uj_runtime1。最后一次合并范围的 A800 测试在新增补充脚本之前，553 通过、6 跳过。后续单独核验包括分类局部核 5 项、样条单候选 4 项、样条回归 3 项、样条分类 5 项、键质量 9 项、组内外分配 7 项，均通过。本次交付时按停止扩展的要求未重新执行整个测试集。已完成和未纳入的作业分别见[补充比较](rars_unified_followup.md)。

### 未纳入结论的异常

- 一次回归开发任务 `rm03` 申请 GPU 2 时，自动审批按原来的 4–7 卡限制拒绝了启动。后续按 4–7 卡分配重提，成功结果来自获准的作业。没有把拒绝记录当成试验。
- 一次扩展机制的源文件命名与已有 `_rars_transfer.py` 冲突，`qphase1` 导入失败。恢复原文件后逐字节核对 SHA-256 `f6b918dbe79371def5581ebf0d23b3d9f3274b76319000197613c59e239d5722`，新模块改名 `_rars_trace_gain.py`。`qrot` 三个面板共 714 次从头运行，回归 `rscale02` 的 198 次与 `rscale01` 全部复核。正式预测不受影响。
- `uj_trs1` 打包时重复带入额外日志，仅保留作追溯。`uj_trs1clean` 为重新整理的版本，相似性统计使用 `uj_scale`。绘图和报告多次预检，清单也保留这些中间文件。除标明为正式的结果外，不作为额外独立试验。
