# TSAPE × ReChorus · WWW 2026 第51题

在空目录内放置本目录中的脚本。实测 Windows、Python 3.13、CPU，依赖见 requirements.txt。建议创建独立虚拟环境。下列命令在本目录执行。

```powershell
python -m pip install -r requirements.txt
git clone https://github.com/THUwangcy/ReChorus.git rec51
git -C rec51 checkout c164ec4303cc20ddcfbd1b57de366a481811d1e5
Invoke-WebRequest https://files.grouplens.org/datasets/movielens/ml-1m.zip -OutFile ml-1m.zip
python -u run.py | Out-File -Encoding utf8 log51.txt
python -u known51.py | Out-File -Encoding utf8 known51.txt
python summary.py
```

MovieLens 官方页面 https://grouplens.org/datasets/movielens/1m/ 。若需手动下载，请保持原 zip 文件名，放在脚本旁。Grocery 随框架获取。遵守各自数据许可，不要把数据或第三方仓库提交到自己的仓库。运行前可备份附带的结果。建议只上传本目录的脚本、README、requirements 和汇总 CSV。

run.py 运行 GRU4Rec、SASRec、TSAPE（末间隔未知）与 ZeroGap。known51.py 独立执行论文代码配置对应的 KnownTime，允许使用查询时间。两份脚本中的 gap 分别使用截至 j 之前和包含 j 的时间戳，物品历史均不含 j。TSAPE 类继承框架 SASRec，使用框架 TransformerLayer、嵌入与 BPR，配套自定义批处理和评估，不能直接用原框架 main.py 替代入口。

每行结果依次是数据集、种子、模型、最佳轮、验证 NDCG@10、测试 HR@10、NDCG@10 和 MRR。含方括号的行是物品数、三份样本量、测试窗口零间隔比例和至少一天的比例。known51.txt 随包只保留六行结果。summary.py 输出逐次 runs.csv 及均值 results.csv，SD 是 NDCG@10 样本标准差。不同 CPU 和库版本可能引起细微差异。

参考作者代码 https://github.com/rongbo-qi/TSAPE_Rec/tree/9af8cbcc18f0622ee2f2ab5c9512062a25757f04 的 model/sequential_recommender/tmesasrec.py 及 data/dataset/sequential_dataset.py 。论文 https://doi.org/10.1145/3774904.3792333 。本实现调整了位置索引、掩码、采样和参数，属于跨框架复现。
