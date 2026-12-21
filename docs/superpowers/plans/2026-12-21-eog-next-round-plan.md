# 12月21日服务器执行PLAN

对应SPEC：`docs/superpowers/specs/2026-12-21-eog-next-round.md`。在服务器仓库根目录执行；先同步本轮新增配置、脚本、src模块，以及12/18固定重放CSV。未提交的新文件不会随着git pull出现，运行前请确认入口实际存在。不要修改旧缓存或训练目录。

## 0. 环境与文件

沿用原服务器`.venv`。除torch/numpy/pandas/scipy/scikit-learn/pyyaml外，原始EDF阶段需要pyedflib。项目extras已声明raw/deep/stats/controls，若当前环境缺依赖可用：

```sh
.venv/bin/python -m pip install -e '.[stats,raw,deep,controls]'
.venv/bin/python scripts/run_eog_next_round.py --help
.venv/bin/python -m pytest tests/eog_controls/test_next_round.py -q
```

仅在依赖缺失时安装；成功运行后不要升级环境。R0/R3环境也需要保留版本。

## 1. 先做R0固定样本重放（CPU）

```sh
.venv/bin/python scripts/replay_efa_cross_runtime.py --source-run results/feedback_1216/cross_runtime/20261218T091723Z-bc4f54ee
```

保存打印的`Run directory`。检查三组`structural_matrix_max_difference`是否为0/≤1e-10，以及内部可容许率与本地参考差异。不要仅看C5最终False。该步骤与后面GPU工作相互独立，但本PLAN默认顺序执行，避免多个进程抢资源。

## 2. 审计原数据与张量

```sh
.venv/bin/python scripts/run_eog_next_round.py --stage audit
```

`tensor_present`与`tensor_hash_matches`均需true，否则返回非零状态，应先恢复服务器的原`windows.npy`。raw目录默认`data_public/DROZY`；实际路径不同可加`--drozy-root /实际路径/DROZY`，这是本次输入路径，不修改历史配置。

## 3. 优先做R3梯度审计（不重训）

先验证一个checkpoint/一批：

```sh
.venv/bin/python scripts/run_eog_next_round.py --stage gradients --smoke
```

通过后完整27个checkpoint/216批：

```sh
.venv/bin/python scripts/run_eog_next_round.py --stage gradients
```

保存`gradient_audit`的Run directory。看`summary.json`中的余弦、范数比和不可估计数量，并核对`batch_gradients.csv`的加权和误差。中断后同一节点/同一源码配置可以续跑：

```sh
.venv/bin/python scripts/run_eog_next_round.py --stage gradients --resume results/eog_next_round_1221/gradient_audit/实际运行ID
```

这里的smoke与正式probe是不同指纹，不能用smoke目录续跑完整probe。

## 4. 准备R1/R2原始信号控制数据（CPU）

```sh
.venv/bin/python scripts/run_eog_next_round.py --stage prepare
```

目录不同时用：

```sh
.venv/bin/python scripts/run_eog_next_round.py --stage prepare --drozy-root /实际路径/DROZY
```

只执行适合路径的一条。该阶段逐记录重复真实过滤/Hampel，CPU工作量较大；不把3090利用率低当失败。完成后查看`result.json`的2047窗parity最大差、`datasets.json`的各case人数/窗数、`paired_quality_rejections.csv`和`signal_survival.csv`。全部10人保留且每人工状态至少20窗才算准备完成。

将控制台最后的prepare目录复制为变量，示例路径中的“实际运行ID”必须替换：

```sh
PREPARED_RUN=results/eog_next_round_1221/prepare/实际运行ID
```

## 5. 六次训练smoke，再跑18次诊断

```sh
.venv/bin/python scripts/run_eog_next_round.py --stage train --tier smoke --prepared-run "$PREPARED_RUN"
.venv/bin/python scripts/run_eog_next_round.py --stage train --tier diagnostic --prepared-run "$PREPARED_RUN"
```

第一条只验证接口，不能报告为结果。第二条固定fold0/3/6、一个seed、三case/两模型，共18次。保存其运行目录为：

```sh
DIAGNOSTIC_RUN=results/eog_next_round_1221/raw_train_diagnostic/实际运行ID
```

检查`result.json`的`diagnostic_gate_pass`与逐项`gate_details`。未通过时，将prepare拒绝/生存、`per_fold_metrics.csv`及对应history/fit拉回分析，停止扩大运行；不提高注入强度、不换网络、也不挑seed。

diagnostic中断后：

```sh
.venv/bin/python scripts/run_eog_next_round.py --stage train --tier diagnostic --prepared-run "$PREPARED_RUN" --resume "$DIAGNOSTIC_RUN"
```

## 6. 仅在诊断门槛通过后跑180次完整重复

```sh
.venv/bin/python scripts/run_eog_next_round.py --stage train --tier formal --prepared-run "$PREPARED_RUN" --diagnostic-run "$DIAGNOSTIC_RUN"
```

脚本会自动拒绝未通过诊断、不同数据/配置或不同源码的扩大运行。full/pointwise×三case×十fold×三seed=180次新拟合，与旧90次真实任务训练分开。这个tier名字表示完整人工任务重复，不表示真实疲劳研究的确认性验证。保存打印的formal目录；中断时加`--resume`该目录，其他参数保持相同。

## 7. 拉回哪些文件

- R0 `protocol_lock.json`、`result.json`、各root的fit JSON。
- R3 `summary.json`、`batch_gradients.csv`、`result.json`、`protocol_lock.json`，每checkpoint的训练采样键。
- prepare `result.json`、`datasets.json`、`preprocessing_parity.csv`、`paired_quality_rejections.csv`、`signal_survival.csv`与`protocol_lock.json`。
- train各tier的`result.json`、`per_fold_metrics.csv`、`window_predictions.csv`、环境/训练配置、每fit的history/fit/predictions/complete JSON。
- 完整人工重复还保留各case/model的seed预测、融合预测、raw/rank/center状态分数。

大文件windows.npy和.pt留服务器并按记录哈希保存。不要删除重放生成CSV，也不要将人工任务结果覆盖进旧DROZY主表。

本地已验证入口与小型合成测试；服务器EDF处理、真实checkpoint梯度probe、18/180次运行尚未执行，因此当前没有本轮科学结果或可承诺的运行耗时。
