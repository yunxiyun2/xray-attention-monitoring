# 12月21日下一轮实验本地验收

状态：设计与服务器代码已完成；本轮服务器实验尚未启动，无本轮科学结果。原实验与此前未提交的修改保持原样。

## 文件

- SPEC：`docs/superpowers/specs/2026-12-21-eog-next-round.md`
- 完整服务器命令：`docs/superpowers/plans/2026-12-21-eog-next-round-plan.md`
- 配置：`configs/eog_next_round_1221.yaml`
- 入口：`scripts/run_eog_next_round.py`
- 实现：`src/eog_controls/next_round.py`、`raw_signal_controls.py`、`gradient_audit.py`
- 回归测试：`tests/eog_controls/test_next_round.py`

## 已完成验证

`pytest tests/eog_controls/test_next_round.py -q`：6项通过。

覆盖：冻结注入强度的配置拒绝；真实预处理组件中的null配对相等、注入不修改原始数组；空效应精度保护与描述性pointwise时序控制；六次小型训练smoke与续跑跳过、检查点篡改拒绝、未过诊断不能启动formal；生产加权梯度重建与零辅助目标；包含文件哈希、旧缓存数值对照、人工标签/source键的完整小型准备流程。

另用一条512Hz合成原始记录做组件检查，null/distribution/temporal两副本均满足原事件质量门槛。该记录是合成单例，不证明真实EDF队列能够通过准备或强信号恢复。

`pytest -q`：179项通过、8项因缺原始数据跳过，保留既有依赖/数值警告。CLI帮助、Python编译、`git diff --check`通过。配置计数复核：6次smoke、18次diagnostic、180次可选完整人工重复、27个检查点/216批梯度probe。

## 服务器仍需验证

1. 固定12/18生成样本在服务器上的重放与数值差异。
2. 原EDF/旧张量哈希与2047个历史窗的当前预处理parity。
3. 三个人工case在真实队列上的对称质量保留、信号生存与18次训练门槛。
4. 27个真实历史权重的加载、训练来源键隔离与梯度统计。
5. 通过门槛后的180次人工完整重复（可选）；不得当作新增真实疲劳证据。

服务器运行前需同步本轮文件和12/18重放CSV；本轮提交推送后可通过git pull获取。大文件.npy/.pt保持服务器本地，按各manifest哈希验收。
