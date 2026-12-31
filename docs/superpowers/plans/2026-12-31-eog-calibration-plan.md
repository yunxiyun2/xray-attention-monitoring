# 12/31 连续眼电校准实验｜RTX 3090 Agent 执行单

## 可直接转发的任务

在已有原始缓存及 12/06 历史 Full 权重的服务器工作区执行本单。只做验证和推理，不训练、不调参、不覆盖原结果。本地已完成实验一；服务器优先执行实验二的 audit → smoke → bridge → verify。逐步检查退出码与下文的验收条件，任何失败立即停止并回传报错与目录。不要自动提交、推送或上传原始数据。实验设计见 docs/superpowers/specs/2026-12-31-eog-calibration.md。

## 1. 前置检查

使用原项目已有的训练环境（历史 Python 3.11.14，PyTorch 2.6.0+cu124，NumPy 1.26.4）。先确认工作区无冲突，代码已同步至含 scripts/run_eog_1231.py 的版本。以下命令均在项目根目录执行，历史路径供参考：

```bash
cd /bigdisk/dyx/xray-attention-monitoring
git status -sb
git log -1 --oneline
python -c "import torch,numpy,pandas; print(torch.__version__,numpy.__version__,torch.cuda.get_device_name(0))"
python scripts/run_eog_1231.py --help
```

必须保留原 Git 结果树及以下服务器文件：

- results/eog_si_mset/cache_v1/windows.npy，形状 2047×3×3840，SHA-256 为 86c4b85ab5572191f3a87461f5752f668bab11c301f7df34c571b6282f67c279。
- results/eog_followup/training/20261206T094218Z-83bd4b26/full/ 下面 10 折×3 种子原始 .pt，位置由各任务 complete.json 中的相对路径指定。另需同目录 fit.json、history.csv、predictions.csv、冻结特征和划分清单。不能用12/22人工模型、12/27消融或重训权重替换。
- 本次不需要读取 EDF。预处理在每条记录内部使用中位数与 MAD，含整条记录信息，不能据此声称在线有效。

## 2. 实验二：公共输入下的模型偏移

每步均新建 results/eog_1231/<阶段>/<运行ID>/，复制终端打印的 Run directory，不要按文件名猜目录。每步退出码为0且打印 Verified 后再继续。正式阶段也会重新检查输入，不读取 smoke 的预测。

```bash
python -u scripts/run_eog_1231.py audit
python -u scripts/run_eog_1231.py smoke
python -u scripts/run_eog_1231.py bridge
```

1. audit：30 个任务均须通过权重、张量、模型结构源码、原始输出哈希与分折检查。audit.csv 的 weight_verified 全部为 True。核对训练采样候选池与原种子重建的验证索引；历史未留逐批日志，不宣称恢复实际抽样轨迹。桥接人 3/9/12/14 不在任何训练、验证或测试名单内，排除 KSS=5 后共8条记录、160窗。
2. smoke：一个原检查点，先按原 AMP 设置重放该折测试窗，再预测公共160窗。replay.csv 中最大概率绝对误差须 ≤1e−5。只验运行，不解读结果。
3. bridge：30 次检查点加载、30 次测试重放，predictions.csv 共4,800行。先逐窗平均三种子 logit，先记录再被试等权汇总，输出 matrix.csv（10折×4人）、ranges.csv（每人跨折极差）、interaction.csv（双向去均值残差）。bias.csv 含每折偏移、对应测试人、分别移除四个桥接人的偏移。只从测试人 Raw 分数减去对应偏移，不再叠加 Rank。
4. 核对 metrics.csv 共7行：raw、rank、all、drop_3/9/12/14。raw AUC 0.720，rank 0.870；同人正确率均为0.8。主看 all 对 raw 的差值和95%配对区间，四个 drop 结果必须全报。若变化依赖单一桥接人或区间含零，不主张稳定贡献。残余差异不能直接解释成生理差异。
5. 复核本次正式运行，替换下方路径为实际运行目录：

```bash
python scripts/run_eog_1231.py verify --run results/eog_1231/bridge/实际运行ID
```

verify 核对状态和产物哈希，不重跑模型。回传本次 audit、smoke、bridge 三个完整目录（CSV/JSON）、代码提交号和终端摘要。任何错误请保留失败目录，尤其是首次不匹配的折、种子和误差；核实原环境和输入后整阶段重跑，不改阈值、不跳过折、不拼接多次结果。没有断点续跑。

## 3. 实验一：已在本地完成，服务器可选复验

```bash
python scripts/run_eog_1231.py reference
python scripts/run_eog_1231.py verify --run results/eog_1231/reference/实际运行ID
```

不需要 GPU。四模型共用前半记录参考池、后半记录固定评价集（各270窗）。draws.npz 为 A/B/C/D 每组 10人×1000次×10窗，索引指向 windows.csv 的 row_id；回传时一并保留。A 首条可用记录前10窗，B 全池随机10窗，C 纯清醒10窗，D 各状态5窗。C/D 用标签筛选，仅诊断。条件顺序固定，不能根据 AUC 选最优条件。

本地运行 20261231T112102Z-e67bae8f 的 Full 复核值：

| 条件 | 同人正确率 | 跨人正确率 | 状态 AUC |
|---|---:|---:|---:|
| Raw | .9000 | .7556 | .7700 |
| Rank A | .8000 | .7889 | .7900 |
| Rank B | .8874 | .8865 | .8866 |
| Rank C | .8000 | .8734 | .8661 |
| Rank D | .8740 | .9069 | .9036 |

主对比 contrasts.csv 中 full / rank_B-minus-rank_A / cross：+0.09765，整人配对95%区间 [−0.00063125, 0.221563]，跨零。另列参考抽样5%–95%分位 [.05556,.13333]，不等同于人群区间。B相对A的同人变化仅涉及5号；新评价集不能与上期540窗或交替270窗直接比较。

统计约定：抽样种子2026123101。先平均1000次逐格胜负（平局半分），再按同一批10人做10,000次配对 bootstrap（种子2026123102）。跨人排除同源ID重复，零分母记 undefined；总体按普通重采样 AUC 保留重复。same_subject.csv 记录方向变化次数（含平局变化），pairs.csv 为逐格平均差，draw_metrics.csv 为逐次抽样结果。A 和 Raw 重复行不代表新增样本。
