# DROZY 六指标数据字典、提取口径与复现边界

更新：2026年12月2日。当前科学口径为六指标FD、PSV、SA、FN／SE、GTE（4/2），SV、SDR只作探索性补充。统计补验结果为B，双因子物理机制未建立。

## 1. 本次输入与分析范围

输入：`results/dual_factor_efa_v6/20261115T142308Z-fd3e4386/indicator_matrix.csv`。源提取参数快照：`results/dual_factor_efa/config_used.yaml`。原矩阵来自历史提取；参数快照不等于原始信号、实际P70阈值与处理轨迹已经逐项独立验证。

14名被试，36条存在且KSS有效的记录，2088个生成窗，2044个有效窗。未纳入的记录：7-1（KSS=0）、9-1、10-2、12-2、12-3、13-3（缺失）。本次结构分析包括KSS=5记录；清醒／困倦方向效度排除中间状态，只有10名被试同时具有两类记录。

| 字段 | 定义与单位 | 使用规则 |
|---|---|---|
| subject | 被试编号，字符串1～14 | 整人重采样及逐人剔除的单位 |
| test | 记录编号1～3，字符串 | 每人内各记录等权 |
| kss | 同一记录固定整数1～9 | ≤4清醒，≥6困倦，5不进入配对方向检验 |
| window_idx | 从0开始的窗口索引 | 相位先固定，不因无效窗重新编号 |
| start_sec/end_sec | 记录内相对秒 | start=10×index，end=start+30 |
| valid | 原事件数门槛通过的布尔值 | 不把非有限特征隐瞒为原门槛失败 |
| complete_case | valid且当前六列全部有限 | 仅供本次六指标模型；无插补 |
| invalid_reason | 原因字符串 | 历史矩阵没有完整事件数，只能保留原invalid或legacy说明 |
| *_z | 历史人内z列 | 本次结构分析不复用，重新计算权重与标准化 |

## 2. EOG预处理：当前代码的可执行定义

当前EDF读取器按通道名称匹配EOG-H、EOG-V，从EDF头读取实际采样率及电压单位；支持uV、mV、V并转换成uV，检查两通道等长、采样率一致。DROZY配置记录512 Hz。历史矩阵的通道单位没有在本次逐EDF独立核验，不能据此称SA为视角或PSV为度/秒。

先对整条记录作4阶Butterworth 0.5～30 Hz带通，使用filtfilt零相位滤波，再对每通道作Hampel，之后切窗。它是离线非因果预处理。

Hampel窗口51个样本，两端edge填充。每个位置取同一51点邻域中值m，s=1.4826×median(|邻域样本−m|)；若|x−m|>3s，则替换为m。s=0时孤立偏离同样会被替换；记录短于51点时返回副本。当前实现为精确局部MAD，不应把这段算法描述当作旧矩阵已经用同一实现重算的证据。

实现：`src/dual_factor/data/preprocess.py`。参数：`preprocess.highpass=0.5`、`lowpass=30`、`filter_order=4`、`hampel_window=51`、`hampel_threshold=3`。

## 3. P70事件检测与完整窗口剔除口径

当前代码在每个30秒窗口内计算v[t]=512×sqrt((H[t]−H[t−1])²+(V[t]−V[t−1])²)，首点差分为0；实际计算使用EDF采样率。P70取该窗口全部速度样本的numpy百分位，默认线性插值，不按整记录固定一个阈值。

速度严格小于阈值为注视候选，否则为扫视候选。连续候选段分别保留至少ceil(0.100×fs)和ceil(0.020×fs)个样本；512 Hz时为52和11点。事件结束索引exclusive。当前提取器会保存每窗实际`velocity_threshold_used`，历史输入矩阵没有该列，不能还原真实阈值。

切窗长度int(30×fs)，步长int(10×fs)，丢弃不足30秒的记录尾部。若保留注视事件数<5或扫视事件数<3，整窗valid=False，八指标写NaN；其余窗valid=True。结构入口另外检查六列有限性，valid=True但有非有限列会单独计数，不修改原valid。

实现：`features/event_detection.py`、`features/windowing.py`。参数：`event_detection.velocity_threshold=auto`、`velocity_percentile=70`、`min_fixation_ms=100`、`min_saccade_ms=20`；`windowing.window_sec=30`、`stride_sec=10`、`min_fixations=5`、`min_saccades=3`。

## 4. 指标定义及构念边界

| 地位 | 指标 | 当前实现 | 单位／边界 |
|---|---|---|---|
| F1候选 | FD | 保留注视段时长均值 | 秒；不是注视总时长 |
| F1候选 | PSV | 各保留扫视段峰值速度的均值 | EOG电压/秒；非视角速度 |
| F1候选 | SA | 扫视起点到终点的二维电压位移均值 | EOG电压；非绝对视角幅度 |
| F1候选 | FN | 保留注视次数/30 | 次/秒；本次FN×30可恢复整数注视次数 |
| F2候选 | SE | 注视均值位置映射到5×5网格，网格占据概率Shannon熵 | bit；相对空间分布代理 |
| F2候选 | GTE | 相邻网格对联合概率的Shannon熵H(current,next) | bit；不是transfer entropy，也不是条件熵 |
| 探索性 | SV | 注视二维位置协方差的trace | 电压平方；不是马氏距离方差 |
| 探索性 | SDR | 8个方向bin相对均匀分布的KL散度 | 自然对数；越小越随机；非完整方向随机性 |

网格范围在每个窗口内由注视位置min/max确定，然后映射、截断到0～4；单轴无变化使用1e-9范围。这样得到相对分布，不能从熵推断绝对空间幅度。GTE与SE共享网格，又包含占据边际熵，因此高相关是需要排除的测量解释。

精确条件熵为H(current,next)−H(current)，其中H(current)必须从所有相邻对的当前端计算；SE使用全部事件，两者有限样本边际不同，所以不能直接用GTE−SE冒充精确条件熵。

## 5. 非重叠、权重与缺失率

先以window_idx mod 3取phase 0、1、2，再按valid与六列有限性过滤；不补窗、不改索引。三个相位有效完整窗数706、668、670。phase 0为主分析，其余为敏感性，三者不能当作独立数据集。

每人内记录权重相同，每条记录内窗口权重相同：w=1/(该人记录数×该记录窗口数)。用w计算该人各列均值、方差和标准化相关矩阵，再对14人相关矩阵等权平均。结构参数只描述当前相位下的代理指标共变，不是因果机制。

无效窗率=valid=False窗数/全部生成窗数=44/2088=2.1073%。每指标缺失率=该列NaN或Inf窗数/全部生成窗数；本矩阵八列均为44/2088。六列完整窗率=valid=True且六列有限的窗数/全部生成窗数=2044/2088；valid=True但非有限特征为0。本次没有插补，也没有将重叠窗数当作独立被试样本量。

## 6. 一键复现矩阵到决策报告

```bash
.venv/bin/python scripts/close_efa_1202.py --config configs/dual_factor_efa_closure_1202.yaml
```

需要统计依赖`.[stats]`；不需要GPU或原始EDF。当前默认目录已经保存结果，脚本拒绝覆盖。再次完整运行请复制配置并设置新的`output.root`；仅从保存结果重建报告：

```bash
.venv/bin/python scripts/close_efa_1202.py --report-only
```

关键补验配置：`structure.columns/groups`固定4/2，`primary_estimator=bounded_uls`，`sensitivity_estimator=direct_minres`，`rotation=promax`；`parallel_analysis.iterations=1000`，`percentile=95`；`bootstrap.iterations=2000`；所有种子、相位、阈值、输入路径在同一YAML内。原始提取配置由`input.source_config`提供，矩阵模式不能通过改P70或网格粒度让已有特征自动改变。

产物：完整1/2/3因子载荷、共同度和Phi，PA与全部零模型抽样、2000次整人抽样、14次逐人剔除、10人配对复合分数、图表、data_audit、manifest及decision。见`results/dual_factor_efa_closure_1202/`。

## 7. 原始EDF复现的前置条件

当前本节点没有`data_public/DROZY`或逐窗事件序列，因此本次没有从原始EDF重建旧矩阵，也没有运行真实事件序列洗牌。当前代码的原始提取入口已提供：

```bash
.venv/bin/python scripts/extract_efa_closure_matrix.py --drozy-root /absolute/path/to/DROZY --output results/efa_raw_rebuild
```

该命令使用源配置的参数和当前实现，生成带事件数、实际阈值与网格序列的新矩阵及提取manifest；它不保证与历史矩阵逐值相同。后续必须检查原始提取算法版本、通道单位及新旧差异，再使用单独配置进行结构分析；不能把未执行的命令称为复现通过。
