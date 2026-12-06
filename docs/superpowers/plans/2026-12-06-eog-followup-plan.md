# PLAN：3090 上的后续实验执行

依据：[本期SPEC](../specs/2026-12-06-eog-followup.md)。先解决公平对照，再解释顺序与校准；不要同时根据测试分数调整方法。

## 1. 同步与环境检查

同步整个当前代码仓库（包含未提交的新文件），保留服务器的数据和历史结果。仅git pull不能取得本地尚未提交的改动。本期未自动连接远程服务器；连接地址、用户和项目路径尚未提供。

在服务器项目根目录执行。已有环境可继续使用，安装前记录原环境版本；不要删除原环境或覆盖历史缓存。

```bash
uv pip install --python .venv/bin/python -e '.[controls,deep,raw]'
nvidia-smi
.venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
.venv/bin/python -m pytest tests/eog_controls tests/eog_si_mset -q
```

若无.venv，先执行 `uv venv --python 3.11 .venv`。PyTorch须与服务器驱动兼容，CUDA检查失败先修复环境，不启动长训练。这里不固定与服务器驱动未知的CUDA wheel版本。

需要：历史v1.2完整预测/folds/config、旧特征矩阵、cache_v1的metadata.csv/manifest.json/**windows.npy**。使用历史原始缓存，不能仅新建一个同名文件绕过SHA256。若缓存位于其他磁盘，可在默认路径尚不存在时建立指向完整目录的符号链接；不要替换已有目录。

## 2. 先完成第一阶段主对照和功效

执行[第一阶段PLAN](2026-12-06-eog-matched-controls-plan.md)的audit、prepare-features、matched controls与power。若只运行legacy_diagnostic，结果只能作旧特征诊断。保存prepare-features实际输出目录，以下用环境变量统一引用：

```bash
export EOG_FEATURE_RUN=/absolute/path/to/results/eog_matched_controls/features/实际run目录
```

这只是路径变量，不是自动生成的结果目录。其下必须存在indicator_matrix.csv和manifest.json；提取时需要原始DROZY文件。E1必须通过匹配提取审计。

## 3. 新三模型审计与3090 smoke

```bash
.venv/bin/python scripts/run_eog_followup.py \
  --stage audit \
  --feature-mode matched_exploratory \
  --feature-matrix "$EOG_FEATURE_RUN/indicator_matrix.csv" \
  --feature-manifest "$EOG_FEATURE_RUN/manifest.json"

.venv/bin/python scripts/run_eog_followup.py \
  --stage train --smoke \
  --feature-mode matched_exploratory \
  --feature-matrix "$EOG_FEATURE_RUN/indicator_matrix.csv" \
  --feature-manifest "$EOG_FEATURE_RUN/manifest.json"
```

smoke按配置在CUDA运行，仅1折×1seed×1epoch，验证完整三模型梯度链路、显存及输出；不是正式结果。默认不改batch大小；如GPU内存不足应记录原因并新建版本统一调整所有模型，不能只对难训练模型偷偷改训练条件。

若匹配特征尚未准备好，可先对张量做独立审计：

```bash
.venv/bin/python scripts/run_eog_followup.py --stage audit --models full pointwise
```

这不能替代包含six_mlp的公平性审计。

## 4. 正式主要实验

用tmux/screen保持服务器会话；同一3090顺序执行，避免多个训练争抢显存。启动：

```bash
.venv/bin/python -u scripts/run_eog_followup.py \
  --stage train \
  --feature-mode matched_exploratory \
  --feature-matrix "$EOG_FEATURE_RUN/indicator_matrix.csv" \
  --feature-manifest "$EOG_FEATURE_RUN/manifest.json"
```

默认full、six_mlp、pointwise各30个fold/seed任务，共90次拟合；80epoch是上限，实际受早停影响。未测量3090实际吞吐之前不承诺小时数。启动后首条 `Run directory:` 给出新目录；建议保留终端日志。

训练中断后，在源码、输入、配置、模型列表和环境完全不变的条件下：

```bash
export EOG_TRAIN_RUN=/absolute/path/to/results/eog_followup/training/实际run目录
.venv/bin/python -u scripts/run_eog_followup.py \
  --stage train --resume "$EOG_TRAIN_RUN" \
  --feature-mode matched_exploratory \
  --feature-matrix "$EOG_FEATURE_RUN/indicator_matrix.csv" \
  --feature-manifest "$EOG_FEATURE_RUN/manifest.json"
```

已完成任务核对文件哈希后复用，未完成任务从新attempt重训。不是从中断epoch恢复。源码修复后建立新run；不要手工修改protocol_lock.json骗过续跑检查。smoke与正式run不可相互续接。

## 5. 校准敏感性可以先于GPU完成

先用历史预测运行，不需要Torch或张量；该结果对应历史模型：

```bash
.venv/bin/python scripts/run_eog_followup.py \
  --stage calibration \
  --predictions results/eog_si_mset_v1_2/20261121T103544Z-2de47193/window_predictions.csv
```

GPU完成后在三个新模型上复验（沿用第4节EOG_TRAIN_RUN）：

```bash
.venv/bin/python scripts/run_eog_followup.py \
  --stage calibration --predictions "$EOG_TRAIN_RUN/window_predictions.csv"
```

检查summary.csv、metrics.csv、not_estimable.json、reference_assignments.csv、evaluation_windows.csv。某些n=40或偏斜组成可能不可估计，应原样报告；不能让脚本少算样本不足的被试。分位区间是抽样敏感性范围。

## 6. 可选模块消融：主对照分析后再启动

仅当主要结果值得追问组件贡献时执行。为了保证同一新协议、相同环境的配对比较，这个独立run包含自己的full；不得将历史0.880填入本期消融表。

```bash
.venv/bin/python -u scripts/run_eog_followup.py \
  --stage train --models full single_scale no_adversarial binary_only \
  --feature-mode matched_exploratory \
  --feature-matrix "$EOG_FEATURE_RUN/indicator_matrix.csv" \
  --feature-manifest "$EOG_FEATURE_RUN/manifest.json"
```

共120次拟合，是可选预算，不在默认90次主要实验内。binary_only移除ordinal/pair辅助监督、保留身份对抗；no_adversarial单独检验GRL。

## 7. 回传文件与解释顺序

主要训练目录至少回传：report.md、result.json、training_status.json、contrasts.json、metrics.csv、seed_metrics.csv、state_predictions.csv、window_predictions.csv、各bootstrap CSV、protocol_lock.json、environment.json。checkpoint保留服务器，拟合日志与fit.json用于追踪。校准目录回传全部CSV、JSON和report。

按以下顺序解读：

1. 完整性、匹配审计、全部任务完成；smoke不进入结果表。
2. full−six_mlp的rank ΔAUC/CI，判断非线性汇总指标解释是否已被排除到本设计允许的程度。
3. full−pointwise的rank ΔAUC/CI，判断顺序建模解释是否得到支持。
4. 逐seed稳定性和raw/center敏感性，不用更好的校准替换主rank。
5. 校准参考数量/组成是否明显改变性能；据此限定应用条件。
6. 两项均通过才报告联合增量主张；宽CI下优先考虑独立样本精度，而不是堆消融。

下一轮独立数据验证需先冻结信号、标签、校准与评价协议，并依据设计敏感性及采集条件确定人数。本期代码不虚构独立数据适配器，也不将更多窗口当新增被试。

## 8. 开发完成状态

已实现SPEC中的E1/E2/E3及E4入口；本机有Torch CPU，缺历史完整windows.npy。已用合成张量执行三模型梯度训练与断点续跑验收，历史真实预测用于校准链路验收；本机验证不等于3090正式实验完成。测试详情见 `docs/dual_factor/eog_followup_1206_acceptance.md`。
