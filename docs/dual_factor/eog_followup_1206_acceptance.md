# EOG后续实验：本地开发验收

日期：2026-12-06。范围：SPEC/PLAN、同监督三模型训练、逐任务续跑、配对评价、分离参考校准与可选消融入口。**本记录不是3090正式实验结果。**

## 1. 交付文件

- `docs/superpowers/specs/2026-12-06-eog-followup.md`
- `docs/superpowers/plans/2026-12-06-eog-followup-plan.md`
- `configs/eog_followup.yaml`
- `scripts/run_eog_followup.py`
- `src/eog_controls/encoders.py`、`followup.py`、`calibration_sensitivity.py`
- `tests/eog_controls/test_followup.py`

现有训练模块仅新增可选model_factory及参数量记录，原调用默认行为保留。

## 2. 已执行检查

| 检查 | 结果 |
|---|---|
| `pytest tests/eog_controls tests/eog_si_mset tests/dual_factor -q` | 165 passed, 8 skipped；跳过项需本机缺失的原始DROZY数据 |
| 新增专项测试独立重跑 | 7 passed；包含扩展后的全折/多seed合成训练与汇总 |
| pointwise任意共同排列不变、三模型参数量匹配 | 通过 |
| 三模型真实梯度训练、训练集标准化、完整任务续跑、篡改检测 | 通过（合成数据，CPU） |
| 五折×两seed×三模型的完整输出路径 | 通过（合成数据，1epoch/1batch；不是正式性能） |
| 校准参考与评价集合分离、共用参考、样本不足拒绝、raw不变 | 通过 |
| 相同预测的配对汇总 | ΔAUC=0，未误判优势 |
| 历史真实540窗口预测的校准smoke | 成功；42行指标、8种可估计条件，12次条件重复不可估计并单独记录；raw差异为0 |
| 基配置data/model/training与历史config_used对照 | 三项一致 |
| Python编译与git diff空白检查 | 通过 |

旧测试存在sklearn参数弃用和近奇异协方差提示，本次未把提示改写为实验结论。

历史预测校准smoke目录：`/tmp/eog-followup-acceptance/calibration/20261206T092230Z-82ad80ce/`，仅当前Mac可用。该运行减少了重复次数，不能写入论文正式结果表；服务器正式运行不得带--smoke。

## 3. 未执行的检查与原因

- 本机缺`results/eog_si_mset/cache_v1/windows.npy`，真实张量audit按预期返回`Incomplete SI-MSET cache`，没有切换样本或绕过哈希。
- 原始EDF匹配重提取、3090显存和CUDA训练、90次正式主要拟合、可选组件消融尚未执行。
- 未配置此次服务器的SSH目标，未远程部署或声称远程任务已启动。

正式服务器任务按PLAN执行：匹配提取 → audit → CUDA smoke → 三模型训练 → 同一预测上的校准敏感性。保存日志首条Run directory以备中断续跑。
