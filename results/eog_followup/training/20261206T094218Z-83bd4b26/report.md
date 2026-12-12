# EOG 后续实验报告

同一批已观察被试上的探索性结果；bootstrap 不重训模型。

| 模型 | 校准 | AUC |
|---|---|---:|
| full | raw | 0.720 |
| full | rank | 0.870 |
| full | center | 0.860 |
| pointwise | raw | 0.720 |
| pointwise | rank | 0.850 |
| pointwise | center | 0.790 |
| six_mlp | raw | 0.560 |
| six_mlp | rank | 0.720 |
| six_mlp | center | 0.640 |

| 对照 | 校准 | ΔAUC | 95% CI | 判定 |
|---|---|---:|---|---|
| pointwise | raw | +0.000 | [-0.220, +0.220] | inconclusive |
| pointwise | rank | +0.020 | [-0.180, +0.270] | inconclusive |
| pointwise | center | +0.070 | [-0.150, +0.360] | inconclusive |
| six_mlp | raw | +0.160 | [+0.000, +0.380] | inconclusive |
| six_mlp | rank | +0.150 | [-0.020, +0.400] | inconclusive |
| six_mlp | center | +0.220 | [+0.010, +0.480] | incremental_supported_exploratory |

rank 为主分析；raw/center 与模块消融为次分析。两个主对照均通过才支持联合主张；
单个对照未通过意味着证据不足，不证明两个模型等效。所有模型共享零输入噪声的新训练协议；
历史 v1.2 结果不能替代这里的 full。pointwise 保留预处理速度信息，不能解释为完全无时间信息。
