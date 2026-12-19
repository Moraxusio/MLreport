# 推荐视频和习题时，什么时候值得再查一次？

机器学习课程项目。学生刚看完一节课，平台可以查其他学生最近看的内容，也可以用序列模型推荐下一节课。先等一种方法返回结果，再决定要不要用另一种方法，值得吗？

我们在三个平台上分别用两批不重叠的用户训练与测试，合计 **269,165 次请求**。其中 259,250 次有后续目标，另 9,915 次仍计入计算成本。重复随机种子不增加请求数。每条请求有四份可比较的推荐列表。

**主要发现**　提前选好工具在三个平台都能减少调用。等待首轮结果没有带来稳定的效用提升。复查可直接查看[全量重训对照](checks/full_comparison.txt)、[逐请求对照](checks/predictions.txt)和[图表编译说明](report/README.md)。

## 快速复查

只需 Git 和 Python 标准库，已用 Python 3.8 和 3.11 测试。以下命令核对 14 张汇总表的计数与得分关系，执行 11 个测试，并生成与中文报告相同的 5 幅矢量图和 8 张三线表。

```bash
git clone https://github.com/Moraxusio/MLreport.git
cd MLreport
python3 verify.py
python3 -m unittest -v
python3 report/assets.py
```

`verify.py` 的最后一行应为 `Verified 269165 test requests, 259250 with a target, 9915 terminal requests`。复查特定版本时，在克隆后执行 `git checkout` 加上报告末页的提交号。以上操作无需下载学习日志，能检查汇总数据的内部一致性。验证模型能否从头得到相同结果，请按下文重新训练。

### 主要结果对应图 1、表 2 和表 6

| 主样本 | 请求数 | 两步选择比两种都查少调用 | 两步选择减提前选择的效用差 | 对数岭回归减全部特征树模型的效用差 |
|---|---:|---:|---:|---:|
| MOOCCube | 53,742 | 36.3% | −0.000265 | +0.001580 |
| Junyi | 15,523 | 28.9% | +0.000658 | +0.001282 |
| EdNet-KT1 | 60,279 | 42.9% | −0.000212 | +0.000068 |

主随机种子为 1729。历史图 H 始终可用。调用实时图 L 或序列模型 S 各扣 0.005 分。NDCG@10 和 Recall@10 对有目标的请求求平均，效用对全部请求求平均。提前选择在三个平台都用了更少的调用。两步选择相对提前选择的三个校正置信区间都含零。

在 Junyi 上，先查 L 的 7,631 次请求里，模型选择继续的 3,559 次平均增加 0.02299 分。停止组如果也查 S，平均只增加 0.00376 分，低于调用成本。表 5 进一步固定首个工具，检查只用初始信息能否取得相近收益。

## 报告图表与代码

| 中文报告 | 汇总数据 | 主要代码 |
|---|---|---|
| 表 1、数据处理 | [cleaning](summary/cleaning.csv)、[datasets](summary/datasets.csv)、[profile](summary/profile.csv) | [清洗](scripts/contacts.py)、[分组与切分](agent_paper/code/prepare.py) |
| 图 1、表 2 | [policies](summary/policies.csv)、[contrasts](summary/contrasts.csv) | [选择策略](agent_paper/code/policy.py)、[按用户重抽样](agent_paper/code/evaluate.py) |
| 图 2、图 3 | [training](summary/training.csv) | [时间顺序回放](agent_paper/code/memory.py)、[序列模型](scripts/sequence.py)、[流程图](report/assets.py) |
| 表 3、表 4 | [rankings](summary/rankings.csv)、[strata](summary/strata.csv)、[routes](summary/routes.csv) | [候选与排序](agent_paper/code/rank.py)、[分组评估](agent_paper/code/evaluate.py) |
| 表 5、式 5 与式 6 | [audit](summary/audit.csv)、[probe](summary/probe.csv)、[switches](summary/switches.csv) | [固定首个动作](agent_paper/code/audit.py)、[扩展特征](agent_paper/code/probe.py)、[改判损益](agent_paper/code/extension.py) |
| 表 6、图 4 | [ablation](summary/ablation.csv) | [岭回归与特征消融](agent_paper/code/extension.py) |
| 表 7、图 5 | [contrasts](summary/contrasts.csv)、[policies](summary/policies.csv) | [换用户、种子与成本](agent_paper/code/evaluate.py) |
| 表 8、独立重训 | [原始计时](summary/timing.csv)、[全量重训计时](checks/full_rerun.csv)、[两次单跑 Junyi](checks/junyi_reruns.csv) | [单线程计时](agent_paper/code/benchmark.py)、[逐表对照](compare.py) |
| 第 7 节、逐条预测 | [不同训练批次](checks/predictions.txt)、[单条与批量推理](checks/serving.csv) | [跨训练批次比较](agent_paper/code/compare_predictions.py)、[固定工具后重排](agent_paper/code/check_serving.py) |

- 文件中的 `Both` 表示两种都查，`Commit` 表示提前选择，`Agent` 表示两步选择。`Matched` 在组内随机分配第二次调用，`Blind` 向后续决策模型隐藏首轮结果。数据集名末尾的 2 表示换用户后重训。
- `contrasts.csv` 的差值方向是 method 减 base，主比较采用 lo_adj 与 hi_adj。图 4 展示对数岭回归减全部特征树模型的效用差，因此将 `ablation.csv` 中 Commit 减 Ridge 的差值取反，同时交换置信区间端点。
- 表 4 的 `first` 为 0 表示只用了 H，1 表示先查 L，2 表示先查 S。报告省略 0 组。表中增量放大 1,000 倍，尚未扣除成本。
- `datasets.csv` 的 t0 至 t3 是四段各自包含的右端点。EdNet 按毫秒记录，另两个平台按秒记录。a0、a1 表示训练对数，b2、b3 表示决策段和测试段的请求数。

### 重建图表

`report/assets.py` 使用标准库生成 13 个原生 TeX 文件，写入 `report/figures/`。若希望直接得到 3 页图表复核 PDF，可使用 Tectonic 0.15.0、fontconfig、URW Base 35 和 Noto CJK。Debian 系系统字体包为 `fonts-urw-base35`、`fonts-noto-cjk`。首次运行 Tectonic 需要联网获取宏包。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install fonttools==4.69.1
PYTHON=.venv/bin/python bash report/run.sh
```

输出为 `report/gallery.pdf`。页面使用 [CVPR 2026 官方模板](https://github.com/cvpr-org/author-kit)中的 cvpr.sty 和 ieeenat_fullname.bst。报告正文和提交 PDF 单独交付。安装下方训练依赖后，还可用 `.venv/bin/python charts.py` 导出 6 组辅助分析图的 SVG 和 PNG。

## 从原始数据训练

在 Linux 上使用 Python 3.11、Bash、curl、unzip、sha256sum 和 OpenMP。可复用上一节建立的虚拟环境。默认优先使用 CUDA，没有 CUDA 时使用 CPU。可用 `DEVICE=cpu` 指定设备。以下两种训练模式任选其一，完整模式已含 Junyi。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bash run.sh full
# 只需 Junyi 时用 bash run.sh junyi
```

每次运行均新建独立的 `runs/train.*` 目录。两种模式均执行主样本的三个随机种子和复核样本的 1729 种子，最后检查时间顺序、候选与历史是否重叠、工具特征隔离和逐请求评分。核心检查见 [check_data.py](agent_paper/code/check_data.py)。

如数据提供方要求登录或自动下载受限，请按发布方条件获取下列压缩包，保持文件内容不变。[校验清单](agent_paper/source/data.sha256)记录了实验使用的数据版本。只复跑 Junyi 时只需第二个文件。

| 数据来源 | 相对仓库根目录的位置 | 使用的记录 |
|---|---|---|
| [MOOCCube](https://aclanthology.org/2020.acl-main.285/) | `data/mooc.zip` | user_video_act.json 中的视频开始记录 |
| [Junyi Academy](https://www.kaggle.com/datasets/junyiacademy/learning-activity-public-dataset-by-junyi-academy) | `data/junyi.zip` | Log_Problem.csv 的 uuid、ucid 与 timestamp_TW |
| [EdNet-KT1](https://github.com/riiid/ednet) · [压缩包镜像](https://huggingface.co/datasets/Lucy9999/EdNet-KT1/tree/main) | `private/agent/ednet.zip` | 用户文件内的 question_id 与 timestamp |

### 对照一次新训练

使用训练结尾 `New tables` 打印的实际目录替换下方的示例目录。训练表包含额外的成本和策略。脚本会按报告口径筛选，逐行检查非计时数据，单独展示计时。加上 `--export` 和一个新目录可以另存筛选结果。

```bash
python3 compare.py runs/train.XXXXXXXX/agent_paper/tables
```

### 本次核验结果

从公开仓库的[训练版本 f26b7a52](https://github.com/Moraxusio/MLreport/commit/f26b7a52affc93f3f0d3c38d45c824d443f3da54)重新克隆代码，使用三份原始压缩包，重建分组、时间切分、图、序列模型、排序器与选择策略。机器使用两块 RTX A4000、PyTorch 2.4.1+cu121 和 Xeon Silver 4210R。我们用 `TRAIN_DEVICES="cuda:0 cuda:1 cuda:0 cuda:1" bash run.sh full` 并行执行互不依赖的训练。默认命令依次训练，单卡也可以复查。

- **全量重训**覆盖三个平台、两批用户和 12 组训练配置。对照 13 张非计时表时，452 行与报告数据逐字段一致。固定随机种子后，对齐每次测试请求，四种检索组合的前十列表、NDCG@10、Recall@10 和五种策略的工具选择也都一致。此前还单独重训过两次 Junyi，每轮覆盖相同的 31,372 次请求，均匹配 151 行非计时数据。
- **计时**使用同一批请求。表 8 每格左侧取自原实验，右侧取自全量重训。文件内单位为微秒，报告换算成毫秒。以 MOOCCube 为例，从两种都查改为两步选择，平均耗时两轮均下降。第 95 百分位在原实验从 3.23 升至 3.41 毫秒，在复测从 2.79 降至 2.52 毫秒。硬件、浮点实现和系统负载可能影响重训和计时。
- **单条预测**在每个平台的 2,000 条计时请求上与批量预测对照。每种策略在单条预测时选中的工具组合都与其批量预测一致。MOOCCube 的三种策略在同一条请求上出现了前十名次变化。固定工具、图列表和排序器，仅替换序列模型的返回结果即可复现差异，前十项集合、NDCG 和召回率均未变。

下列附加检查读取本机训练结果。将示例路径替换成训练开始时打印的 `Experiment directory`。第一条命令只需一次训练，第二条需要两个独立的全量训练目录。如果两次只跑了 Junyi，可在第二条命令末尾加 `--junyi`。

```bash
.venv/bin/python agent_paper/code/check_serving.py runs/train.XXXXXXXX
.venv/bin/python agent_paper/code/compare_predictions.py runs/train.XXXXXXXX runs/train.YYYYYYYY
```

`serving.csv` 中，`sequence_order_or_set` 与 `sequence_set` 分别统计序列模型前 30 项的列表变化和集合变化，按平台在全部计时请求上计算。`observed_top10` 表示实际计时中的排序差异数，`replay_top10` 表示固定工具的复查结果。`distinct_top10_across_policies` 在每个平台内对三种策略的差异请求去重，每个平台读一次即可。

本项目仅提供课程实验代码与汇总结果。原始日志、单条预测、模型权重和本地报告文件未公开。离线回放评估对已记录行为的预测能力，无法直接判断某种推荐是否会改善学生的学习效果。
