# 两类冻结推理的最小入口

[统一方法](rars_unified.md) · [从原始源码导出](../scripts/export_rars_inference.py) · [接口实现](../scripts/predict_rars_frozen.py) · [打包清单](rars_unified/runtime/manifest.json)

为便于独立复核，提供可直接导入的 Python 源码包。它对应主表锁定的联合写回和强输出融合。打包只保留计算依赖和明确列出的源码声明，不包含表名与划分映射、实验搜索或评分驱动、归档预测、数据和权重。仍需项目 fork 的 `src/tabicl`、两份指定的冻结权重和相应的 Python 环境。下文均在 A800 独立部署根目录操作。

## 1 构建及使用

```bash
source /home/yzk/miniconda3/etc/profile.d/conda.sh
conda activate tabicl
cd /data/yzk/tabicl_branches/rars-improvement/locked
export CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
export RARS_CLASSIFIER=/data/yzk/tableicl/checkpoints/official/tabicl-classifier-v2-20260212.ckpt
export TABICL_CHECKPOINT_DIR=/data/yzk/tableicl/checkpoints/verify_selective_20261213_0245
export PYTHONPATH=../vendor:src:.:scripts
python scripts/export_rars_inference.py --out results/unified/my_release
sha256sum results/unified/my_release/rars_frozen.zip
export PYTHONPATH=results/unified/my_release/rars_frozen.zip:../vendor:src
```

`--out` 需要一个新目录。推理进程开始前设置环境变量，分类直接指定文件，回归指定包含 `tabicl-regressor-v2-20260212.ckpt` 的目录。读取权重时核验摘要。请在独立进程中串行使用，每个进程可见一张 GPU。分类前向临时替换进程内的注意力调用，不能与其他前向并发。运行环境需有 PyTorch、scikit-learn、CatBoost、NumPy、pandas 和此项目依赖。

```python
from rars_frozen import Frozen, classify, regress

# 训练和查询均为原始 DataFrame，列名与顺序一致。查询没有标签。
out = classify(x_train, labels, x_query, seed=17)
predicted_class = out.classes[out.probabilities.argmax(1)]
support_positions = out.indices

# 另一张连续目标表。复用 backbone 时用同一进程串行调用。
engine = Frozen()
means = regress(z_train, targets, z_query, seed=17, n_estimators=8, engine=engine)
```

- `seed` 传入实际的行抽样种子，范围 $[0,2^{31})$。复现某个划分时，先按原协议从表、划分和试验号派生，示例 17 仅供一般推理。不要把重复试验的预测平均作为主表结果。
- 分类要求 2–100 个类别，$K=\lceil N/4\rceil\ge\max(4,C)$。标签一维，可排序。返回原始类名、按该顺序的概率与 logits、支持行位置和原生前向次数。超过十类的两位编码共享同一组支持行。仅浅层输出 `direct` 的次数为 0。保留 `raw` 同行截断、`prior` 先验、`write` 仅写回、`late` 仅融合、`proposed` 完整方法，默认最后一项。严格比较开关写回用 `late` 和 `proposed`。
- 回归返回原始量纲的一维预测。默认 1 个视图。多视图复现采用对应任务规定的请求数，经原生预处理去重后实际数量可能减少。该轻量入口只运行部署版本，写回前后借用另一条路径融合权重的干预由[正式脚本](rars_unified_reproduce.md)提供。
- 推理以给定的整块查询运行。改变批次、硬件、算子实现或环境版本后，不能从这里的有限验证推出逐位相同。

## 2 包与锁定结果的对应

交付归档在本地独立 worktree 的 `results/rars_value/uj_runtime1/results/unified/uj_runtime1/rars_frozen.zip`，可由已提交源码重新构建。共 30 个文件、53,743 字节，SHA-256 为 `057505d3c2b7dc4637bbf7d4d17cd9d417f5d40fe45c0b199bb54bbefdbc957d`。归档使用固定文件顺序、路径、元数据和压缩配置，清单分别给出每个原始源文件和导出模块的 SHA-256。提交版不把二进制结果加入 Git。

复核过程分开运行生成预测和读取旧终点比较。保留原输入、种子和视图，检查包内模块确实从对应 zip 导入。运行下列复核时用上节部署根目录及[复现说明](rars_unified_reproduce.md)的原始数据、权重、环境变量和已封存的参照结果。新的包名须与构建目录一致。

```bash
export PYTHONPATH=../vendor:src:.:scripts
bash scripts/run_rars_unified.sh my_replay 4 4 1 replay_rars_export.py collect --pack my_release
# 等所有收集进程退出后
python scripts/replay_rars_export.py compare --pack my_release
```

[分类记录](rars_unified/runtime/classification.csv)覆盖 10 张表的 11 个划分实例、每个 6 个端点。66 次的 logits 和概率最大绝对差都是 0，分类决策无变化。[回归记录](rars_unified/runtime/regression.csv)覆盖 10 个划分实例的单视图和论文视图。20 次原始预测的最大绝对差也是 0。这是导出一致性抽查。整套基准的完整性和逐划分统计见[主报告](rars_unified.md)。
