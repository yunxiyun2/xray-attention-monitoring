# EOG Fatigue State Monitoring

本项目研究DROZY眼电中的疲劳状态信息。按用户明确的方法选择，当前转向
**SI-MSET／连续EOG表征的增量信息与泛化来源研究**：检验在相同个体校准下，
连续EOG是否提供手工指标之外的信息，以及收益是否依赖时序排列。

六指标EFA补验B保留为旧测量方案的结束记录，不能由SI-MSET分类结果升级为
双因子物理机制成立。方法变更需提交导师审阅，当前没有导师已确认的记录。

- [切换的具体理由与判别对照](docs/biweekly_report/切换EOG方法的具体原因-12-02.md)
- [完整研究方法调整报告](docs/biweekly_report/研究方法调整报告-邓云溪-12-02.md)
- [此前简版方法说明](docs/biweekly_report/一页纸汇报-邓云溪-12-02.md)
- [当前方向与停止条件](docs/dual_factor/direction_lock.md)
- [旧六指标补验报告](results/dual_factor_efa_closure_1202/report.md)

现有SI-MSET运行仍是探索性结果。同校准轻量模型、同监督六指标MLP、顺序不敏感编码器与校准敏感性代码已实现，服务器正式训练及匹配提取结果待运行。本节点缺完整EOG张量缓存，但这不阻塞固定预测的CPU主对照和校准分析。

## 2026-12-06：3090后续实验

- [增量信息与顺序贡献SPEC](docs/superpowers/specs/2026-12-06-eog-followup.md)
- [3090执行PLAN与全部命令](docs/superpowers/plans/2026-12-06-eog-followup-plan.md)
- [配置](configs/eog_followup.yaml) / [运行入口](scripts/run_eog_followup.py)
- [本地验收记录](docs/dual_factor/eog_followup_1206_acceptance.md)

默认训练full、six_mlp、pointwise，10折×3种子，共90次拟合。均采用相同监督与零输入噪声，必须使用新full比较，不能填入历史0.880。six_mlp要求匹配提取特征和manifest；训练支持逐折逐seed续跑。校准分析复用预测，不需要GPU。可选组件消融在主对照分析后执行。

## 2026-12-06：同校准主对照与配对设计敏感性

- [执行SPEC](docs/superpowers/specs/2026-12-06-eog-matched-controls.md)
- [服务器执行Plan](docs/superpowers/plans/2026-12-06-eog-matched-controls-plan.md)
- [配置](configs/eog_matched_controls.yaml)

```bash
uv pip install --python .venv/bin/python -e '.[controls]'
.venv/bin/python scripts/run_eog_matched_controls.py --stage audit
.venv/bin/python scripts/run_eog_matched_controls.py --stage preflight-power
.venv/bin/python scripts/run_eog_matched_controls.py --stage controls
```

第一阶段主对照复用已保存的SI-MSET窗口输出，不需要windows.npy、Torch或GPU。默认旧特征模式仅作探索性诊断，提取差异会记录在审计中；服务器有匹配EDF时可用prepare-features重提取，并启用matched_exploratory。功效随后通过power --controls-run更新，命令与前置条件见Plan。新增同监督模型使用上面的后续实验入口。

## 已完成的SI-MSET探索实验

SI-MSET 直接读取原始 `EOG-H`、`EOG-V` 和速度幅值，采用三分支多尺度时序编码、
Transformer、受试者对抗约束及清醒/困倦配对排序损失。所有评价使用被试级 LOSO，
测试被试不参与训练或早停。

当前 v1.2 协议进一步加入：

- 每个 LOSO 折使用 3 个固定随机种子；
- 融合三个 seed 的窗口 logit；
- 对比 raw、被试内中心化、z-score 和秩百分位四种校准；
- 主方法预注册为“三种子融合 + 被试内秩校准”；
- 校准不读取测试标签，仅适用于包含同一被试样大量未标注窗口的离线评价。

设计与执行计划：

- [SPEC v1.2](docs/superpowers/specs/2026-11-21-si-mset-v1-2.md)
- [Plan v1.2](docs/superpowers/plans/2026-11-21-si-mset-v1-2-plan.md)

## 环境安装

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[stats,raw,deep]'
```

在 `configs/eog_si_mset_v1_2.yaml` 中将 `data.drozy_root` 设置为实验机上的
DROZY 目录。已有 `results/eog_si_mset/cache_v1/` 时不需要重新生成缓存。

## 运行

若缺少 EOG 张量缓存：

```bash
.venv/bin/python scripts/prepare_eog_tensor.py \
  --config configs/eog_si_mset_v1_2.yaml
```

执行当前完整实验：

```bash
.venv/bin/python scripts/train_eog_transformer.py \
  --config configs/eog_si_mset_v1_2.yaml \
  --variant full
```

输出写入新的 `results/eog_si_mset_v1_2/<timestamp>-<id>/`，不会覆盖历史结果。

## 已完成结果

| 实验 | 设置 | 被试状态 AUC | 与 v7 baseline ΔAUC | 判定 |
|---|---|---:|---:|---|
| v1 | 单 seed，96 维，3 层 | 0.750 | +0.080 | inconclusive |
| v1.1 | 单 seed，128 维，5 层，130 epoch | 0.720 | +0.050 | inconclusive |
| v1.2 | 三种子融合 + 被试内秩校准 | **0.880** | **+0.210** | **supported（原协议数值门槛）** |
| 消融 | v1 的 `single_scale` | 0.730 | +0.060 | inconclusive |
| 消融 | v1 的 `no_adversarial` | 0.740 | +0.070 | inconclusive |
| 消融 | v1 的 `binary_only` | 0.730 | +0.060 | inconclusive |

详细记录：

- [v1 执行与消融](docs/dual_factor/si_mset_v1_execution_log.md)
- [v1.1 执行记录](docs/dual_factor/si_mset_v1_1_execution_log.md)
- [v1.2 执行记录](docs/dual_factor/si_mset_v1_2_execution_log.md)
- [v1 消融报告](results/eog_si_mset/ablation_v1/report.md)
- [完整研究任务与结论](docs/project_report/研究任务与结论.md)

## EFA补验与历史预测基线

2026年12月2日已补齐六指标替代估计、PA、整人bootstrap与逐人敏感性，决策B。此前项目完成了DROZY眼动代理指标的候选双因子EFA和
增量预测效度检验。v6 结构分析为 Decision B，v7 双分数相对单分数模型的
`ΔAUC` 为 −0.150，95% CI `[−0.470, 0.140]`，判定 `inconclusive`。

历史结构化结果保留在：

- `results/dual_factor_efa_v5/`
- `results/dual_factor_efa_v6/`
- `results/dual_factor_predictive_v7/`

v7 可由现有特征矩阵直接复现：

```bash
.venv/bin/python scripts/run_predictive_v7.py --dry-run
.venv/bin/python scripts/run_predictive_v7.py \
  --config configs/dual_factor_predictive_v7.yaml
```

## 测试

```bash
.venv/bin/python -m pytest tests/eog_si_mset -q
.venv/bin/python -m pytest tests/dual_factor -q
```

## 数据政策

原始 DROZY 数据、本地采集数据和视频不进入 Git。训练缓存中的 `windows.npy`
同样被忽略；实验机需从原始 EDF 重建。结果只适用于 DROZY 小样本和当前预处理，
不能外推为临床或生产环境结论。
