# RARS 回归复现手册

[实验解读](rars_regression.md) · [冻结协议](rars_regression_protocol.md) · [逐表结果](rars_regression_tables.csv)

## 1 实验边界

运行地点为 A800-80G-8。物理卡限于 0、1、2、3。服务器基础工程路径为 `/data/yzk/tabicl_rars_reg_1213`，结果根目录为 `/data/yzk/tableicl/rars_reg_1213`。所有新运行都用独立实验名和 tmux 名。已有结果可直接校验，无需重跑。复现时不要写回已有实验，不要修改共享工程、权重或数据。

主配方的推理和计分程序冻结在 Git 提交 `13bb6503f82ba53fb98724c53d9bbca5a216ba70`。补充实验分别在 `1703240` 和 `d5d325b` 固定。复现全部材料使用本分支最终代码。代码指纹覆盖模型、数据读取、抽样和执行路径，见[协议第 5 节](rars_regression_protocol.md#5-冻结标识)。实际使用 `PYTHONPATH` 优先从私有部署载入代码。重新部署时在同一基线的独立副本用 scp 按相对路径更新分支变动的源码、脚本和测试。不要上传 `results/`、`logs/` 或整棵目录。

### 环境

| 项目 | 版本或路径 |
|---|---|
| GPU | NVIDIA A800-SXM4-80GB，驱动 550.90.12 |
| Python、Torch | 3.10.22、2.13.0+cu129，CUDA 12.9 |
| NumPy、SciPy、pandas | 2.2.6、1.15.3、2.3.3 |
| scikit-learn、PyArrow | 1.7.2、25.0.1 |
| CatBoost | 1.2.8，部署目录内的 `_tmp_scripts/vendor`，只用于训练表的临时读取 |
| 权重 | `/data/yzk/tableicl/checkpoints/verify_selective_20261213_0245/tabicl-regressor-v2-20260212.ckpt` |
| TabArena | `$RARS_BENCH/splits/tabarena_reg.csv`、`$RARS_BENCH/tabarena/<did>_<name>.parquet` 和同前缀 `_splits.json` |
| OpenML 开发数据 | `$RARS_BENCH/splits/val_reg.csv`、`$RARS_BENCH/val_tabpfn_reg/<did>_*.parquet`，用于开发与跨表同源核查 |
| TALENT | `$RARS_TALENT/<name>/info.json` 及 `N_*.npy`、`C_*.npy`、`y_*.npy`，不要求数值和类别文件同时存在 |

TALENT 的[发布包](https://drive.google.com/drive/folders/1j1zt3zQIo8dO6vkO-K-WE6pSrl71bf0z?usp=drive_link)及回归权重按协议中的 SHA-256 核验。原始文件的摘要另存于 `paper_v2/audit/sources.csv`。CatBoost 使用本地下载、scp 送到私有部署的 `catboost-1.2.8-cp310-cp310-manylinux2014_x86_64.whl`，SHA-256 为 `5ac7c03a619d8eb86d70ec5748c1c9f09d4085033e3a760bf2f7c2892513c8a8`。仅在全新的独立部署缺少该包时，在激活的环境执行 `python -m pip install --no-index --no-deps --target _tmp_scripts/vendor _tmp_scripts/catboost-1.2.8-cp310-cp310-manylinux2014_x86_64.whl`。模型预测时不联网。

本地可用 `git diff --name-only 08c5c54..HEAD -- src scripts tests` 列出需要检查的相对路径。服务端运行时依赖 `scripts/_rars_reg_card.html`，只上传 Python 文件会使发布步骤缺少模板。保留 `scripts/run_rars_regression.sh` 的 LF 换行。现有同名服务器目录已经部署，重算时无需再次上传。

## 2 建立复现会话

以下命令均在服务器执行。在本机用 `ssh A800-80G-8` 登录，创建一个有新名字的 tmux 会话。在该会话内执行后续各段。

```bash
tmux new-session -s rars_reg_replay_01
```

```bash
set -euo pipefail
source /home/yzk/miniconda3/etc/profile.d/conda.sh
conda activate tabicl
cd /data/yzk/tabicl_rars_reg_1213
export RARS_RESULTS=/data/yzk/tableicl/rars_reg_1213
export RARS_BENCH=/data/yzk/tableicl/benchmark
export RARS_TALENT="$PWD/data/talent/data"
export TABICL_CHECKPOINT_DIR=/data/yzk/tableicl/checkpoints/verify_selective_20261213_0245
export PYTHONPATH=src:.:scripts:_tmp_scripts/vendor
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=3
export HF_HUB_OFFLINE=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=0
export TMPDIR="$RARS_RESULTS/test_tmp"
mkdir -p "$TMPDIR"
tag=reg_replay_01
python -c 'import tabicl, catboost; print(tabicl.__file__, catboost.__version__)'
```

`CUDA_VISIBLE_DEVICES=0` 限定单进程指令。四卡启动器在每个子进程内重新指定一张物理卡。脚本在 Linux 使用文件锁和原子写入，按完整划分分工，处理完分片后帮助其他进程。中断后用原命令恢复，已有文件要通过配置及源码校验。实际运行期间，`read100` 在 GPU 0、1、3 各增加一个进程，`read50` 在 GPU 0 至 3 各增加一个进程，协助处理剩余划分。进程数只影响调度，档案按完整划分加锁。重复评分须用新的 `--report` 名字。

## 3 快速核对与独立预测

在 A800 的会话中执行回归、分类兼容性和 v2.0.0 固定样例核对。样例测试另用同目录的 `tabicl-classifier-v2-20260212.ckpt`。CPU 与 CUDA 均检查。本次 223 项通过，6 项因这台主机不提供 XPU 和 MPS 而跳过。

```bash
python -m pytest -q -rs \
    tests/test_rars_regression*.py \
    tests/test_selective_tiled.py \
    tests/test_selective_neural_flops.py \
    tests/test_selective_shallow_flops.py \
    tests/test_selective_anchor_ensemble.py \
    tests/test_selective_anchor_weighted.py \
    tests/test_selective_flop_context.py \
    tests/test_selective_global_columns.py \
    tests/test_selective_anchor_pullback.py \
    tests/test_selective_signal.py \
    tests/test_selective_residual_geometry.py \
    tests/test_selective_posterior_gate.py \
    tests/test_selective_gate_study.py \
    tests/test_selective_disagreement.py \
    tests/test_selective_budget_split.py \
    tests/test_prediction_consistency.py
```

独立接口 [predict_rars](../scripts/compare_rars_regression.py) 接收两张列名相同的数据框和一维训练标签，返回原目标单位的点预测。默认抽一次 25%，每个视图执行一次 ICL，不运行截断、Full、Localized 或消融。调用方传入的是实际随机种子。以下示例使用开发划分，不加载查询标签。

```bash
python - <<'PY'
from _rars_reg_data import inputs, seed_for, tasks
from compare_rars_regression import predict_rars

job = tasks("tune")[-1]
data, _ = inputs(job)
pred = predict_rars(data.x, data.y, data.query, seed=seed_for(job.name, job.split, 17))
assert pred.shape == (len(data.query),)
print(job.name, pred.shape)
PY
```

要使用分块秩核对照，可以用同一个示例中的 `data` 和 `job` 调用以下接口。它仍需主环境中的 CatBoost 包用于导入，但不拟合树。

```python
from _rars_reg_model import Frozen
from study_rars_reg_reader import predict_blocks

pred = predict_blocks(Frozen(), data, seed=seed_for(job.name, job.split, 17))
```

若训练表只有类别列（例如 `sensory`），标准化空数值块时 PyTorch 会报告一次 `std_mean` 自由度警告。该块没有进入计算，示例已在 A800 核对，92 条输出均有效。为保留与原实验相同的代码指纹，这里保留原路径。

接口面向与本次基准相似、有变化的表格，要求至少 13 条训练行、有限标签和至少一个在入选集上有变化的可编码特征。类别列建议显式使用 pandas 的 `category`。传入 `engine=Frozen()` 可在请求间复用冻结权重，表内读取器仍会重新拟合。

## 4 从盲预测到汇总

主实验可一次跑完。这里将盲核验和取标签计分分开，便于审计。

```bash
base="${tag}_main"
bash scripts/run_rars_regression.sh "$base" main
python scripts/audit_rars_regression.py --out "$base" --inputs-only
python scripts/check_rars_reg_overlap.py --out "$base"
python scripts/report_rars_regression.py --out "$base" --check-only --report blind
python scripts/replay_rars_regression.py --out "$base"
python scripts/replay_rars_regression.py --out "$base" --native
python scripts/report_rars_regression.py --out "$base"
python scripts/_rars_reg_review.py --run "$base"
python scripts/audit_rars_regression.py --out "$base" --score-unseen
python scripts/analyze_rars_regression.py --out "$base"
python scripts/check_rars_reg_precision.py --out "$base"
```

- `main` 与先 `reference` 再 `quarter` 产生相同的任务清单。实际运行曾让这两部分在独立会话中重叠，二者不共享预测信息。首次部署期间的临时输出 `frozen_v1` 因分类辅助源码版本不同而弃用，未参与任何表格。正式使用独立空目录 `paper_v2`，主干源码指纹对齐后才启动。
- `blind/files.csv` 与 `report/files.csv` 应逐字节一致。490 个划分，每个划分 2 种协议，各 1 份参考及 3 份独立抽样，合计 3,920 个预测档案。每种协议在每个划分中有 2 个参考结果和 3 × 11 个抽样结果，共 34,300 行原始分数。
- `replay` 与 `native` 分别对照独立预测接口和原生 sklearn 接口。`audit` 的完整文件清单按字节算摘要，预测路径不读取 TALENT 测试标签。`unseen` 仅根据完整输入特征是否在训练集中出现过，对已固定的输出复算误差。它不重新推理，也不缩减计算量分母。
- `precision` 将原生接口的预测差异换算成 RMSE 变化上界。若归一化差异超过预设阈值，则在屏蔽查询标签的条件下重复推理，把列投影改为原生批形状，检查对应行表示以及输出的差异。只有诊断副本做这一替换。
- `diagnostics` 在打分后只读相同的固定向量，分解抽样方差和各查询对误差差值的贡献。重新核对 3,920 份档案的摘要与本项分析中八种输出的 R²。每个视图协议、每张表、每个对照只导出一行统计量。

以下是正式评分后补充的[单列查表与训练风险检查](rars_regression_analysis.md#训练表里的单列查表关系)。仅用首个划分的训练标签与原始抽样，核查 113 张表、339 次抽样。输出到单独目录。记录见 [train_signals3 逐次表](rars_regression_signal_draws.csv)和[分表汇总](rars_regression_signals.csv)，未混入主发布包。

```bash
python scripts/check_rars_train_signals.py --out "$base" --dest "${tag}_signals"
```

同一预算的截断与 RARS 共用有序索引。改变保留比例或抽样方式时，重算相应截断，复用全量参考。下面每个分支只有单视图，各新增 1,470 份预测档案。

```bash
for mode in eighth half uniform; do
    run="${tag}_$mode"
    bash scripts/run_rars_regression.sh "$run" "$mode"
    python scripts/report_rars_regression.py --study --protocols single \
        --reference "$base" --out "$run"
    python scripts/_rars_reg_review.py --run "$run"
done
```

开发与确认结果使用独立目录。此处复现锁定版本，早期探索不参与正式计分。

```bash
bash scripts/run_rars_regression.sh "${tag}_check" main check
python scripts/report_rars_regression.py --out "${tag}_check" --suites check
for suite in dev tune; do
    bash scripts/run_rars_regression.sh "${tag}_dev" main "$suite"
done
python scripts/report_rars_regression.py --out "${tag}_dev" --suites dev tune --protocols single
```

去树与分块实验共用主实验所有抽样索引和截断基线。[扩展评分器](../scripts/report_rars_reg_reader.py)在取标签前对每个截断向量作逐元素精确比较。主实验必须已经生成匹配的 `report`。

```bash
bash scripts/run_rars_regression.sh "${tag}_no_tree" no_tree
python scripts/report_rars_reg_reader.py --out "${tag}_no_tree" --matched "$base" --protocols single
bash scripts/run_rars_regression.sh "${tag}_blocks" blocks
python scripts/report_rars_reg_reader.py --out "${tag}_blocks" --matched "$base"
```

最后在固定的 25% 入选行上，改变浅层真正能用的训练数据范围。每个比例都用相同的两折拟合方案，见[补充实验第 4 节](rars_regression_supplement.md#4-只改变浅层可读的训练行)。`files.csv` 另有 `visible` 和 `visible_sha` 字段，便于逐次核对。

```bash
for pct in 25 50 100; do
    run="${tag}_read$pct"
    bash scripts/run_rars_regression.sh "$run" "read$pct"
    python scripts/report_rars_reg_reader.py --access --out "$run" --matched "$base"
done
```

## 5 生成检阅材料

[发布脚本](../scripts/publish_rars_regression.py)只读通过摘要和独立复核的报告，按套件、协议和分组生成主表、控制臂、逐次抽样、分项成本及图。可用以下命令一并重建。

```bash
python scripts/publish_rars_regression.py \
    --main "$base" \
    --eighth "${tag}_eighth" \
    --half "${tag}_half" \
    --uniform "${tag}_uniform" \
    --no-tree "${tag}_no_tree" \
    --blocks "${tag}_blocks" \
    --read25 "${tag}_read25" \
    --read50 "${tag}_read50" \
    --read100 "${tag}_read100" \
    --check "${tag}_check" \
    --dev "${tag}_dev" \
    --dest "${tag}_release"
```

### 无需推理即可重建结果

完整的复核有三个层级，以上命令对应第三级。

1. **发布包复算。** 在第 2 节的 A800 环境中执行下方第一行，仅从 `$RARS_RESULTS/release1` 下的 `rars_regression_evidence.zip` 和 `docs/rars_regression/manifest.json` 重建材料。脚本在独立临时目录中恢复 11 个实验和 8 项核查的分数与清单。它逐个校验摘要、抽样、指标聚合和计算量，重新生成 CSV、两张图及离线页，最后比较发布清单的 SHA-256。无需原始训练表、查询标签、逐条预测或模型权重。该步骤只复核存档分数如何得到发布结果，不能取代预测重放。
2. **原始报告复算。** 下方第二行直接读取服务器已有的 19 份报告，核对生成它们的推理指纹。两行可以任选其一，使用不同的新目录名。
3. **从数据与权重起算。** 使用前文的独立目录名完成推理和评分，再指定全部 11 个实验目录名。重跑环境和实验名会记入清单。数值一致的重跑也可能有不同的清单摘要。

```bash
python scripts/publish_rars_regression.py --from-release release1 --dest reg_from_zip_01
python scripts/publish_rars_regression.py --dest reg_from_reports_01
```

已在 A800 的隔离目录 `rebuild_fresh` 完成第一种复算。只放入上述两个输入文件，将数据和权重环境变量指向不存在的目录，命令返回 `Exact release match package`。本地对取回的 26 个发布文件、24 个脚本和模板、19 份内层清单及 79 份压缩包内的 CSV 逐个核验。发布清单自身的 SHA-256 为 `aa47d66a647018ead483250e278a655e2b72d7f547771641b2c7155340627333`。

### 服务器目录与文件

| 本次目录名 | 协议 | 独立划分 | 预测档案数量 |
|---|---|---:|---:|
| `paper_v2` | 主表，单视图与多视图 | 490 | 3,920 |
| `eighth_v2`、`half_v2`、`uniform_v2` | 各自单视图 | 各 490 | 各新增 1,470 |
| `no_tree_v2`、`blocks_v2` | 去树单视图，分块两个协议 | 各 490 | 新增 1,470、2,940 |
| `read25_v2`、`read50_v2`、`read100_v2` | 固定深层行数，浅层读取比例对照，两个协议 | 各 490 | 各新增 2,940 |
| `check_v2` | 确认用验证集，两个协议 | 20 | 160 |
| `dev_lock1` | 开发集，单视图 | 66 | 新增 198，参考 66 份来自 `dev_build1` |

正式测试的九个目录合计 21,560 份互不重复的预测档案。每种方法有独立的计算账单。共享参考档案只保存一份，各对照的报告也给出引用路径和哈希。复现时开发集的参考可以直接保存在新开发目录。历史开发版本及多视图回查另见[版本比较表与复算代码](rars_regression_development.md#4-核对开发结果)。仅使用开发档案的[输出稳定性探索](rars_regression_development.md#5-正式评分后在原开发表上探索输出稳定性)另存为 `dev_guard3`，并在 `dev_guard5` 核对了同一份摘要。[局部误差估计](rars_regression_development.md#6-让相似训练行决定查询的校准强度)记录在 `dev_local2`。这两项开发探索都不在正式发布包中。两套基准的正式预测总共使用 13 张 TabArena 表的 390 个划分，以及 100 张 TALENT 表的 100 个划分。

服务端每个实验目录下有 `<suite>/<split_key>/<protocol>.<part>.npz`。其中 `part` 为 `reference` 或试验号。用 `report/files.csv` 由数据集名查定位键。实际结果的绝对位置是 `$RARS_RESULTS` 加上该 CSV 的 `file` 字段。主实验的每个抽样档案同时包含 11 个输出向量以及那一次的有序入选索引。预测档案留在服务器。

发布目录下保留两种材料。

- `docs/` 包含 [逐表 CSV](rars_regression_tables.csv)、[四法汇总](rars_regression_summary.csv)、[离线检阅页](rars_regression.html)、两张矢量图和 [rars_regression/](rars_regression/) 内的明细。将这些路径原样用 scp 取回。离线页直接打开即可。说明链接依赖同一分支内的 Markdown。
- `rars_regression_evidence.zip` 收录所有正式分数表、确认与冻结版单视图开发对照、盲核验、输入核查、隔离重放和未见查询结果。压缩包不包含模型、原始数据行、逐行标签或预测数组。本机保存在独立 worktree 的 `results/`，未纳入 Git。压缩包的 SHA-256 记录在[发布清单](rars_regression/manifest.json)的 `evidence` 中。

本地归档保存在该 worktree 的 `results/` 目录。ZIP 可用于上面的第一种复算。主实验日志单独打包，含正式运行、确认、辅助核查、打包与测试的 165 个日志及退出状态文件。日志不参与复算，没有收录所有早期探索。另有一份补充包，包含后续开发探索、训练集查表检查、[旧版 TALENT 与跨任务对照](rars_regression_catalog.md#复现与原始记录)的分数与清单，以及最终测试 `fullchecks17.log`。共 10 份清单、32 份 CSV 和 24 份日志与退出状态文件。

| 本地归档 | SHA-256 |
|---|---|
| `rars_regression_evidence.zip` | `7f7c0159e61a11e0c5f20df889bb3b609d6f7a4f759fcaf637cb6a22ee14f7a5` |
| `rars_regression_logs.tgz` | `c068e766fd3b90177d0f3eac039a9de08b849bf80768ebef5aa20529c8b60193` |
| `rars_regression_supplement.tgz` | `62cecde695cf78f9380ad0e77afba357ddf79779823acf0f4224e4b9d9b15890` |

补充包还提供 `dev_build1/multi` 与 `dev_paper2/report`。配合主 ZIP 的 `dev` 目录即可逐表复算开发版本比较。两版 TALENT 的 129 个条目及来源见[版本核对](rars_regression_catalog_inventory.csv)。主发布包内的 19 份报告不依赖补充包。

### 解读原始报告

| 文件 | 单位 | 用途 |
|---|---|---|
| `manifest.json` | 一次报告 | 代码版本、配置、硬件、权重与 CSV 校验和 |
| `files.csv` | 一份预测档案 | 输入、索引及档案 SHA-256 |
| `scores.csv` | 一个协议、划分、试验与方法 | 原量纲误差、工作量和校准诊断 |
| `tables.csv` | 一个协议、数据集与方法 | 先平均试验、再平均划分的结果 |
| `summary.csv` | 一个套件、协议、分组与方法 | 等权精度、尾部与集合计费 |
| `paired.csv` | 同一组中完整 RARS 对一种参照 | 胜平负、配对区间和未校正符号检验 |
| `stages.csv` | 四法在套件内的合计 | 单次完整请求的各阶段成本按表均摊后求和 |

原始报告使用 `method=ours` 指各实验自己的完整配方。例如 `blocks/summary.csv` 中的 `ours` 指分块秩核，`read100` 中的 `ours` 指可用全表的两折方案。主表只取 `main`。离线页对展示值作舍入，论文计算使用原始报告的双精度记录。预测可受算子顺序、设备及依赖版本影响。跨环境核对优先比较数据、入选行、视图和数值误差，不能只看压缩包是否字节相同。

### 读取聚合表

多数文件的键为 `suite`、`protocol` 和 `dataset`。单视图及多视图分别使用 `single` 和 `paper`。在分组表中先筛选 `scope=all` 再比较主结果。分组之间有包含关系。源报告中的 `name`、`folds` 在面向读者的逐表 CSV 中改为 `dataset`、`splits`。

- [四法总表](rars_regression_tables.csv)每行一个数据集和一种视图设置，共 226 行。`*_k` 为每次深层交互的训练行数，Localized 列是每个查询用的邻居数。`*_flops` 对应 `*_neural` + `*_aux`。`*_gap_pct` 是四法内部的 Improvability。
- [机制](rars_regression/mechanism.csv)、[浅层读取范围对照](rars_regression/access_pairs.csv)和[跨视图](rars_regression/view_tradeoffs.csv)都按末项减首项或末项除以首项计算。前两者的 `signed_pct` 为 RMSE 有界差，负值有利于末项。各表的 `r2_delta` 都是越大越好。
- [主方法配对](rars_regression/paired.csv)和[替换读取器配对](rars_regression/reader_pairs.csv)则按待评方法减去 `vs`。读取器表中的待评方法固定为主配方。`paired.csv` 中用 `experiment` 指定配方。
- [固定比例上界](rars_regression/blend_bounds.csv)、[跨视图分析](rars_regression/view_tradeoffs.csv)和[查询误差分解](rars_regression/losses.csv)在正式计分后补充。它们仅从已封存的预测、分数、查询真值与计费记录推导，不参与方法选择，不产生新的查询预测。

### 在本地核验下载

以下 PowerShell 命令在本地独立 worktree 根目录执行，只比对文件字节。原始 CSV 也可用压缩包内各目录的清单独立核验。

```powershell
$meta = Get-Content -Raw -Encoding UTF8 docs/rars_regression/manifest.json | ConvertFrom-Json
$meta.docs.PSObject.Properties | ForEach-Object {
    $file = Join-Path 'docs' $_.Name
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $_.Value) { throw "Mismatch $file" }
}
$zip = 'results/rars_regression_evidence.zip'
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $meta.evidence.'rars_regression_evidence.zip') {
    throw "Mismatch $zip"
}
```

## 6 整合注意事项

独立分支为 `codex/rars-regression`，从 `08c5c54` 分出。除回归专用文件外，复用并小幅修改了 [tiled_rows](../src/tabicl/_model/_tiled_context.py) 与[神经网络计量](../scripts/_selective_neural_flops.py)，增加连续标签的单维输入，保留分类逻辑。整合分支时优先检查这两个共用文件。使用 `git diff --stat 08c5c54..codex/rars-regression` 查看所有改动，使用 `git log --oneline 08c5c54..codex/rars-regression` 查看实验演进。分类论文的未提交文件不在本分支，回归入口可以单独使用。若整合后的主干指纹变化，应保留冻结提交与原始报告的对应关系，并用新目录另做行为验证。
