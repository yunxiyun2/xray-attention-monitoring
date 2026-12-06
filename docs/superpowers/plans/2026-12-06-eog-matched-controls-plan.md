# Plan：服务器运行同校准主对照与功效情景

日期：2026年12月6日。按[对应SPEC](../specs/2026-12-06-eog-matched-controls.md)执行。优先级是主对照与设计敏感性，不扩展新网络组件。

## 1. 服务器准备

在服务器的项目根目录执行。所有默认路径相对项目根目录，与当前Mac绝对路径无关。

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[controls]'
.venv/bin/python -m pytest tests/eog_controls -q
```

同步以下小文件目录即可先做诊断，无需windows.npy或GPU：

- 新代码：`src/eog_controls/`、`scripts/run_eog_matched_controls.py`、`configs/eog_matched_controls.yaml`。
- 此SPEC/Plan及已有`src/dual_factor/run_manifest.py`；最稳妥方式为同步整个代码仓库。
- v1.2目录中的config_used.yaml、folds.csv、window_predictions.csv、calibration_state_predictions.csv、seed_predictions.csv。
- EOG缓存的metadata.csv、manifest.json。
- 旧六指标matrix及历史v7 fold_predictions.csv（preflight功效协方差代理）。

不要改写同步的历史CSV；缓存metadata必须与manifest中的SHA256一致。

## 2. 先审计，再锁定此次执行模式

```bash
.venv/bin/python scripts/run_eog_matched_controls.py --stage audit
```

预期看到10名测试被试、540个固定测试窗口全部有特征；旧提取与缓存的事件数差异应原样显示。缺窗口／标签不匹配是错误，不能取交集继续。

选择方式：原始EDF暂不可用时，使用默认legacy_diagnostic先获得探索性结果；服务器有对应EDF时完成第4节重提取，再运行matched_exploratory。不得把legacy结果写成完全同源的模型归因证据。

## 3. 在新LR结果前做功效情景分析

先快速验证接口：

```bash
.venv/bin/python scripts/run_eog_matched_controls.py --stage preflight-power --smoke
```

正式运行历史协方差代理情景：

```bash
.venv/bin/python scripts/run_eog_matched_controls.py --stage preflight-power
```

输出目录由命令最后一行给出。检查report.md、template.json、scenarios.csv与PNG/PDF；δ=0的假阳性、δ=0.05正向检出概率与组合门槛概率分别报告。preflight不是新六指标LR的精确功效，也不得据其结果由代码自动改判据。

## 4. 可选：在对应原始EDF上重提取六指标

```bash
uv pip install --python .venv/bin/python -e '.[raw]'
.venv/bin/python scripts/run_eog_matched_controls.py \
  --stage prepare-features \
  --drozy-root /absolute/path/to/DROZY
```

返回`results/eog_matched_controls/features/<run-id>/`。该目录含indicator_matrix.csv和manifest.json，保存逐窗事件数与实际阈值。原始EDF或KSS哈希不符、事件数改变即停止；应核查数据／提取版本，不删除失败窗口或伪造manifest。

用实际输出替换下方`<feature-run>`：

```bash
.venv/bin/python scripts/run_eog_matched_controls.py \
  --stage audit \
  --feature-mode matched_exploratory \
  --feature-matrix results/eog_matched_controls/features/<feature-run>/indicator_matrix.csv \
  --feature-manifest results/eog_matched_controls/features/<feature-run>/manifest.json
```

重提取只为对齐六指标，不需要重训SI-MSET。若找不到历史匹配的提取实现，保留legacy结果的限制，不能声称对齐成功。

## 5. 跑主对照

默认诊断模式：

```bash
.venv/bin/python scripts/run_eog_matched_controls.py --stage controls
```

匹配提取模式：

```bash
.venv/bin/python scripts/run_eog_matched_controls.py \
  --stage controls \
  --feature-mode matched_exploratory \
  --feature-matrix results/eog_matched_controls/features/<feature-run>/indicator_matrix.csv \
  --feature-manifest results/eog_matched_controls/features/<feature-run>/manifest.json
```

两者都只训练CPU LR，不重训网络。默认B=2000；用于真正报告的controls不要加--smoke。保存命令最后一行的实际`<control-run>`目录。

核验清单：

1. protocol_lock.json必须标complete，config与输入fingerprints齐全。
2. 主比较是si_mset/rank减six_lr/rank，主阈值未按结果改写。
3. data_audit.json显示特征模式、可用窗口、事件差异与解释限制。
4. 查看primary_bootstrap.csv、paired_comparisons.csv、leave_one_subject_out.csv；不是仅报告最好AUC。
5. 单seed敏感性不选出一个最好seed替代三seed融合。
6. 报告中的raw/rank/center均复用相同测试窗口；center不能称为当前实时方案。

## 6. 用主对照更新设计敏感性

```bash
.venv/bin/python scripts/run_eog_matched_controls.py \
  --stage power \
  --controls-run results/eog_matched_controls/controls/<control-run>
```

这一步是事后条件设计敏感性，与第3节preflight分别保存。用新LR与deep的同rank聚合分数估计协方差；输出36个情景和Monte Carlo区间。当前n=10的功效不足时，应报告不精确和可能的扩被试条件，不把更多窗口当成更多人。

## 7. 整理交付与决策

交付：主对照report、ΔAUC/CI、逐人图表、审计差异、功效情景表及冻结配置。若旧提取模式、辅助监督差异或宽区间限制了归因，要与数值判定同时报告。

- 满足主门槛：仅支持完整方法相对该轻量对照的探索性增量；随后讨论同监督六指标MLP和顺序不敏感编码器。
- 区间跨0：inconclusive，结合功效情景和效应区间，不宣布等效或无增量。
- 输入无法对齐／失败：交付明确failure及缺少的文件／版本，不继续据失败目录挑结果。

内部时间节点沿用导师反馈：12月15日前争取获得主对照ΔAUC与CI；12月31日前仍无主对照，则带审计原因与可执行替代安排讨论重估。它们是工作目标，不是对未知服务器环境的运行时长承诺。

## 8. 本地验收与服务器正式结果的区分

开发验收包含合成真值测试、现有文件审计、一次CPU主对照端到端验证及少量power smoke。smoke明确标记，不能替代服务器完整功效分析。正式运行时复用同一代码、SPEC与配置；新的输入／模式通过新run与哈希记录，不覆盖历史结果。
