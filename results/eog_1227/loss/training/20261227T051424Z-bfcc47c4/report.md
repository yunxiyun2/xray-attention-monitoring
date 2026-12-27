# EOG 后续实验报告

同一批已观察被试上的探索性结果；bootstrap 不重训模型。

| 模型 | 校准 | AUC |
|---|---|---:|
| bce_only | raw | 0.720 |
| bce_only | rank | 0.830 |
| bce_only | center | 0.850 |
| full | raw | 0.720 |
| full | rank | 0.870 |
| full | center | 0.860 |
| without_adv | raw | 0.710 |
| without_adv | rank | 0.850 |
| without_adv | center | 0.820 |
| without_pair | raw | 0.730 |
| without_pair | rank | 0.860 |
| without_pair | center | 0.860 |

| 对照 | 校准 | ΔAUC | 95% CI | 判定 |
|---|---|---:|---|---|
| bce_only | raw | +0.000 | [-0.100, +0.070] | inconclusive |
| bce_only | rank | +0.040 | [+0.000, +0.210] | inconclusive |
| bce_only | center | +0.010 | [-0.130, +0.110] | inconclusive |
| without_adv | raw | +0.010 | [-0.100, +0.090] | inconclusive |
| without_adv | rank | +0.020 | [+0.000, +0.080] | inconclusive |
| without_adv | center | +0.040 | [-0.070, +0.140] | inconclusive |
| without_pair | raw | -0.010 | [-0.110, +0.070] | inconclusive |
| without_pair | rank | +0.010 | [+0.000, +0.040] | inconclusive |
| without_pair | center | +0.000 | [-0.120, +0.090] | inconclusive |

Full 为历史零噪声对照，Δ = Full − 消融。三项 rank 比较的单侧整人交换检验及 Holm 校正见 rank_tests.csv。
所有消融均为探索性分析；raw、center 为敏感性分析。各版本沿用 Full 复合验证损失选择检查点。
