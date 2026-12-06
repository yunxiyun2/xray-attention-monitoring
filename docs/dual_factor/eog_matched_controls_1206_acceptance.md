# 12月6日：同校准主对照代码的本地验收

## 验证范围

实现第一阶段六指标／单总分LR主对照、raw/rank/center、配对bootstrap、逐人剔除、seed敏感性、运行前代理功效和主对照后设计敏感性；原始EDF重提取提供事件数与哈希失败检查。顺序不敏感编码器与同监督MLP不在本阶段。

专项测试：20 passed。组合测试：142 passed、8 skipped；跳过的旧测试依赖本节点缺失的DROZY原始数据。原始提取的单元测试使用受控替身，不能称为真实EDF已重建。

运行入口的audit、真实文件controls端到端、preflight-power smoke及power smoke通过；源码编译与diff空白检查通过。核心模块不导入Torch、pyedflib或factor-analyzer，服务器CPU阶段只需controls依赖。

## 现有文件的端到端验收结果

默认legacy_diagnostic使用10名配对被试、540个测试窗口。缓存2047窗，其中旧特征可用2043，4窗无法用旧特征；1978窗注视事件数与缓存不一致。测试540窗全部有完整特征，无静默删除测试窗口。

SI-MSET/rank AUC=0.880；six_lr/rank AUC=0.760；ΔAUC=+0.120，整人配对bootstrap 95% CI[-0.240,+0.510]（B=2000）；判定inconclusive。该结果仅验证当前旧特征诊断流程，不升级为同源输入的表征贡献结论。模型容量、辅助监督和输入标准化差异也保留在报告中。

主对照完整输出在当前节点的临时验收目录：`/tmp/eog-controls-final-acceptance/controls/20261206T083216Z-6435445f/`。服务器需按Plan独立运行，不能假定临时目录跨节点可用。

两次power smoke均为20次模拟、50次内部bootstrap、2个情景，只检查接口与哈希。正式配置为36情景、每情景1000次模拟、每样本500次bootstrap，本地未完整执行；不报告smoke概率为真实功效。

## 运行和限制

[SPEC](../superpowers/specs/2026-12-06-eog-matched-controls.md)、[Plan](../superpowers/plans/2026-12-06-eog-matched-controls-plan.md)与[配置](../../configs/eog_matched_controls.yaml)为执行入口。旧模型与EFA运行均未改写；新输出不可覆盖。

真实matched_exploratory需要对应EDF，并核对缓存哈希、标签、事件数和提取manifest。没有匹配原始数据时保留legacy限制，不放宽输入检查。所有数据已被查看，现阶段结果属于探索性而非独立确认。
