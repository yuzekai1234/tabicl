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
