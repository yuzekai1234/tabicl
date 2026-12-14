# Read All, Reason Selectively

分类和回归的共同开发分支为 `codex/rars-unified`。两类任务共用同一个残差写回实现，各自保留浅层信息提取器和输出解码。当前正式结果以[统一实验主表](docs/rars_unified.md)为准。

## 从哪里开始

| 要查看的内容 | 入口 |
|---|---|
| 分类和回归的统一写回 | [核心变换](scripts/_rars_unified.py) · [共同配置](scripts/_rars_rei_recipe.py) |
| 分类 | [预测入口](scripts/predict_rars.py) · [正式结果](docs/rars_unified_classification.md) |
| 回归 | [预测入口](scripts/predict_rars_continuous.py) · [正式结果](docs/rars_unified_regression.md) |
| 全表读取和注意力机制 | [浅层读取比例](docs/rars_unified_read.md) · [逐层干预](docs/rars_unified_paths.md) |
| 阶段收尾 | [后续尝试、负结果与未纳入项](docs/rars_unified_followup.md) · [归档校验清单](docs/rars_unified/archives.csv) |
| 复现和核验 | [实验协议](docs/rars_unified_protocol.md) · [复现说明](docs/rars_unified_reproduce.md) · [离线检阅页](docs/rars_unified/review.html) |

复现分类主表时显式传入 `recipe="union"`、`arm="proposed"` 和 `fixed=True`。回归主表使用多视图。按 [AGENTS.md](AGENTS.md) 在 A800 上运行评测。原始运行日志、预测归档和检查点留在各自的实验环境中。

## 如何追溯历史

本分支从 `main` 的 `76eb57f` 按研究阶段整理。运行 `git log --oneline 76eb57f..codex/rars-unified` 可查看精简历史。各阶段的提交说明记录了原始提交范围。

| 原分支 | 保留内容 |
|---|---|
| `codex/read-all-reason-selectively` | 早期选择性推理研究、基线和计算量测量 |
| `codex/rars-regression` | [独立回归版本](docs/rars_regression.md)及复现材料 |
| `codex/rars-improvement` | 分类改进、统一写回、正式复测和后续探索 |

原始报告内的提交号、工作树和服务器路径对应当时的实验环境。[阶段汇报](docs/Read%20all%2CReason%20selectively.md)和[早期四法对照](docs/selective_paper_protocol.md)保留了方法统一前的结果。查阅当前性能和消融时请使用上面的统一实验主表。
