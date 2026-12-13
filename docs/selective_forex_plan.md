# 新增 FOREX 小时级评测预登记

登记于 2026-12-13，统计时间为 UTC，确切时间以本提交为准。已查看 [OpenML 的小时数据目录](https://api.openml.org/api/v1/json/data/list/tag/forex_hour)和早期表的元数据，未在下列 27 张表上看任何模型指标。这个记录限定后面的首次评测。其他分析单列为探索。

## 数据与边界

Fabian Schut 根据 Dukascopy Historical Data Feed 制作的 FOREX 系列表。目标沿用发布者给出的 Class，即下一个小时的买卖报价高价均值方向。任务只是历史公开表格分类，不把结果解释为交易或收益表现。来源页和许可字段以各数据集元数据为准，不分发原始数据。

纳入目录里所有以 hour-High 结尾、未在先前 TALENT 评测用过的货币对。排除既用的 AUD/CAD、AUD/JPY、AUD/SGD、AUD/USD、CAD/JPY。按 OpenML ID 升序，原始文件和可用性在 A800 另行校验。

| OpenML ID | 数据集 |
|---:|---|
| [41709](https://www.openml.org/d/41709) | FOREX_audchf-hour-High |
| [41712](https://www.openml.org/d/41712) | FOREX_eurcad-hour-High |
| [41715](https://www.openml.org/d/41715) | FOREX_eurhuf-hour-High |
| [41723](https://www.openml.org/d/41723) | FOREX_cadchf-hour-High |
| [41739](https://www.openml.org/d/41739) | FOREX_eurhkd-hour-High |
| [41742](https://www.openml.org/d/41742) | FOREX_eurgbp-hour-High |
| [41759](https://www.openml.org/d/41759) | FOREX_eurtry-hour-High |
| [41768](https://www.openml.org/d/41768) | FOREX_eurnok-hour-High |
| [41777](https://www.openml.org/d/41777) | FOREX_eurjpy-hour-High |
| [41779](https://www.openml.org/d/41779) | FOREX_eursek-hour-High |
| [41780](https://www.openml.org/d/41780) | FOREX_usdchf-hour-High |
| [41787](https://www.openml.org/d/41787) | FOREX_eurpln-hour-High |
| [41805](https://www.openml.org/d/41805) | FOREX_eurrub-hour-High |
| [41816](https://www.openml.org/d/41816) | FOREX_usddkk-hour-High |
| [41820](https://www.openml.org/d/41820) | FOREX_chfsgd-hour-High |
| [41825](https://www.openml.org/d/41825) | FOREX_audnzd-hour-High |
| [41828](https://www.openml.org/d/41828) | FOREX_usdcad-hour-High |
| [41835](https://www.openml.org/d/41835) | FOREX_euraud-hour-High |
| [41842](https://www.openml.org/d/41842) | FOREX_eurchf-hour-High |
| [41851](https://www.openml.org/d/41851) | FOREX_usdjpy-hour-High |
| [41856](https://www.openml.org/d/41856) | FOREX_eurdkk-hour-High |
| [41873](https://www.openml.org/d/41873) | FOREX_eurusd-hour-High |
| [41879](https://www.openml.org/d/41879) | FOREX_gbpusd-hour-High |
| [41881](https://www.openml.org/d/41881) | FOREX_chfjpy-hour-High |
| [41883](https://www.openml.org/d/41883) | FOREX_eurnzd-hour-High |
| [41884](https://www.openml.org/d/41884) | FOREX_nzdusd-hour-High |
| [41893](https://www.openml.org/d/41893) | FOREX_eursgd-hour-High |

这些表从未参与本研究的模型选择，但来自同一数据源。各货币对共用时间窗口和部分币种，不能按 27 个独立领域解读。无法排除上游在公开基准调试中接触相关任务。

## 锁定对照

- 对每张表按 Timestamp 排序，等值时保留源顺序。留出末 20% 作为新查询。去掉支持段末尾一条记录，以免下一小时的目标直接依赖测试段首行。若实际时间戳存在并列，边界时间的所有记录归测试段，仍额外去掉一条支持。以文件的实际时间及顺序为准，记录不一致。Timestamp 不作特征。只用训练段拟合预处理、浅层项和校准，预测不使用查询批统计。
- 主要比较为 25% 的 **sparse_resolution**，实现固定于 dab9903 及其依赖。先从未选行得到类别矩、列对计数、等基数列重数和至多四阶的频繁项。部分字典允许其他可见 K 标签。以接收折之外的支持数据进行内层检验，按配对一倍标准误规则选择是否加入局部检索和树。用概率离散度平方根缩放表示更新，输出浅层权重固定 0.25。单视图，12 层均只更新同一批 K 条真实支持行。样本种子 17、71、209。冻结现有权重。
- 主比较对象依次为同 ID 的 subset、优化全量 full、相同证据的 sparse_late，以及未做证据筛选的联合补偿。报告普通分层抽样、只改先验、只写回、仅输出融合、全量加同一证据。其他写回策略或预算仅列作补充。不得按查询结果切换任何表的方法或重新定义主要比较。
- 每表先平均三种子，再等权平均。主要终点为 ROC-AUC 差，乘 100 表示百分点。还报 log loss、胜负、最差表和中位数。报告扣除每个最有利货币对后对均值的影响。1 MAC 计 2 FLOPs，按实际形状核算神经和浅层矩阵部分，另计线性求解估计、标量和检索工作。没有墙钟时间匹配或重复计时。
- 如有不可用文件、标签不足、内存溢出或其他错误，记录具体文件和现象。修复工程问题时保持切分、特征和算法不变，保留失败日志，重新在新目录执行。报告首次完整结果，无论是否改善。
