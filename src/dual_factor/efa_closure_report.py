"""Human-readable closure evidence, generated only from saved diagnostics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from dual_factor.efa_closure import COLS


def report(out):
    out = Path(out)
    read = lambda name: json.loads((out / name).read_text())
    models, pa = read('models.json'), read('parallel_analysis.json')
    boot, loo = read('bootstrap_summary.json'), read('leave_one_subject_out.json')
    redundancy, validity = read('redundancy.json'), read('composite_validity.json')
    decision, audit, manifest = read('decision.json'), read('data_audit.json'), read('manifest.json')
    loadrows = []
    for key, fit in models.items():
        if 'loadings' not in fit: continue
        load, structure = np.asarray(fit['loadings']), np.asarray(fit['structure'])
        for i, column in enumerate(COLS):
            row = {'model': key, 'indicator': column, 'h2_oblique': fit['communalities'][i],
                   'implied_uniqueness': fit['implied_uniquenesses'][i], 'model_proper': fit['proper']}
            for j in range(fit['factors']):
                row[f'pattern_F{j+1}'] = load[i, j]
                row[f'structure_F{j+1}'] = structure[i, j]
            loadrows.append(row)
    pd.DataFrame(loadrows).to_csv(out / 'complete_loadings_1_2_3.csv', index=False)
    pd.DataFrame([{'excluded_subject': x['excluded_subject'], 'proper': x['proper'],
                   'joint_pass': x['joint_pass'], 'common_variance': x['common_variance'],
                   'max_h2': max(x['communalities']), 'near_boundary': x['near_boundary']}
                  for x in loo]).to_csv(out / 'leave_one_subject_out_summary.csv', index=False)
    lines = [
        '# 六指标双因子残留问题：补验结果与三选一决策', '',
        '**决策 B：当前六指标没有建立可容许、稳定且具有疲劳方向效度的双因子测量证据，需修正测量方案。**', '',
        '本报告已经完成矩阵层面的替代估计器、非重叠窗口平行分析、整人bootstrap、逐人剔除、复合分数效度与冗余诊断。停止在同一六指标集上通过换估计器或事后增删指标追求通过；不进入CFA，不将SI-MSET的AUC替代结构证据。', '',
        '这是已见数据上的诊断补验与科研决策，不是独立确认实验或教师验收证书。原始EDF与逐窗事件序列缺失，真实事件测量效度尚未验证；不能宣称已经否定两种物理机制或证明SE–GTE相关的全部原因。', '',
        '## 1. 输入与口径纠正', '',
        '主指标固定为FD、PSV、SA、FN／SE、GTE（4/2）；SV、SDR仅探索性。重新从六列原值计算每人等权、每人内每记录等权的被试内相关，不复用v6的4/3载荷。', '',
        f'- 总生成窗{audit["n_generated"]}，有效窗{audit["n_valid"]}，六列完整窗{audit["six_complete_rows"]}；14人、36记录。',
        f'- 无效窗率{audit["invalid_window_rate"]:.4%}；清醒／困倦方向效度为10名配对被试，结构敏感性为14人。',
        '- 30秒窗／10秒步长，window_idx mod 3锁定三个非重叠相位，再过滤无效窗，不补齐缺口。三个相位共享原数据，不是三次独立复现。', '',
        '## 2. 替代估计器解决了什么', '',
        '主估计为factor-analyzer的有界ULS目标函数（该库的minres名称也是这套ULS实现）；直接最小化非对角残差的MINRES为目标函数敏感性。两个名称或同一实现不会被算作两次独立验证。两者均使用Promax；共同度以diag(L Phi Lᵀ)计算。', '',
        '| 相位 | 估计器 | 因子数 | 优化成功 | 可容许 | 平均共同度 | 最大共同度 | 非对角RMSR | df |',
        '|---|---|---:|---|---|---:|---:|---:|---:|',
    ]
    for phase in range(3):
        for estimator in ['bounded_uls', 'direct_minres']:
            for k in [1, 2, 3]:
                x = models[f'phase_{phase}_{estimator}_{k}']
                lines.append(f'| {phase} | {estimator} | {k} | {x["optimization"]["success"]} | {x["proper"]} | {x["common_variance"]:.3f} | {max(x["communalities"]):.3f} | {x["offdiag_rmsr"]:.4f} | {x["degrees_of_freedom"]:.0f} |')
    lines += ['', '优化器成功不等于模型可容许。有界ULS优化的独特性参数与归一化后模型的隐含独特性并非恒等，因此仍逐项检查h²及1-h²。主两因子解三相位均有h²>1，属于Heywood型不容许解。无约束MINRES还可能通过极大共同度降低残差，不能把低残差当作物理结构成立。', '',
              '六指标三因子df=0，没有可用于整体拟合检验的剩余自由度；主估计部分相位可容许也不能凭残差下降选择三因子。', '',
              '### 主两因子完整pattern载荷、共同度与交叉载荷', '']
    for phase in range(3):
        fit = models[f'phase_{phase}_bounded_uls_2']
        L = np.asarray(fit['loadings'])
        lines += [f'**Phase {phase}**（只作不容许解的诊断展示）', '',
                  '| 指标 | F1候选 | F2候选 | 最大绝对主载荷 | 次大绝对交叉载荷 | 斜交h² |',
                  '|---|---:|---:|---:|---:|---:|']
        for i, name in enumerate(COLS):
            v = np.sort(abs(L[i]))
            lines.append(f'| {name} | {L[i,0]:.3f} | {L[i,1]:.3f} | {v[-1]:.3f} | {v[-2]:.3f} | {fit["communalities"][i]:.3f} |')
        lines += ['', f'因子相关：{fit["phi"][0][1]:.3f}；原门槛结果：`{fit["criteria"]}`。', '']
    lines += ['1/2/3因子的所有pattern与structure载荷、共同度：见[complete_loadings_1_2_3.csv](complete_loadings_1_2_3.csv)；完整Phi、隐含独特性和优化状态：见[models.json](models.json)。', '',
              '## 3. 平行分析和碎石图', '',
              '| 相位 | 零模型 | 非重叠窗数 | 被试数 | 建议方向数 | 第一／第二／第三观测特征值 | 第一／第二／第三95%参考 |',
              '|---|---|---:|---:|---:|---|---|']
    for name, fit in pa.items():
        lines.append(f'| {name.split("_")[1]} | {fit["mode"]} | {fit["n_windows"]} | {fit["n_subjects"]} | {fit["suggested_n_factors"]} | '+
                     '／'.join(f'{x:.3f}' for x in fit['actual_eigenvalues'][:3])+' | '+
                     '／'.join(f'{x:.3f}' for x in fit['random_eigenvalues'][:3])+' |')
    lines += ['', 'IID参考与记录内中心化循环位移参考都建议2个共变方向。后者仅使用至少8个连续非重叠窗口的片段，保留单变量的循环时序依赖；它与包含记录间均值的主相关矩阵不是同一估计对象。这一结果排除了“纯IID参考造成第二方向”这一简单解释，但没有排除SE/GTE定义重叠，也不验证两个疲劳构念。', '',
              '![碎石图与平行分析](scree_parallel_analysis.png)', '',
              '## 4. 14人稳定性与2000次整人bootstrap', '',
              f'- 共同度可容许比例：{boot["proper_fraction"]:.1%}（{round(boot["proper_fraction"]*boot["iterations"])}/{boot["iterations"]}）。',
              f'- 同时可容许且远离独特性边界的比例：{boot["interior_proper_fraction"]:.1%}（{round(boot["interior_proper_fraction"]*boot["iterations"])}/{boot["iterations"]}）。',
              f'- 全部门槛联合通过比例：{boot["joint_fraction"]:.1%}；C5：{boot["C5_pass"]}。',
              f'- 逐人剔除：{sum(x["proper"] for x in loo)}/{len(loo)}可容许，{sum(x["joint_pass"] for x in loo)}/{len(loo)}联合通过。', '',
              '由此可以回答14人敏感性问题：当前双因子模型没有稳定可容许的估计；去掉任一人也不能恢复可容许解。不是通过剔除一个异常人即可解决。只有18个远离边界的bootstrap解，保存的条件性区间不能拿来替整体模型辩护；不容许重采样都计入失败分母。这里报告的是估计失败的稳定性，不能宣称两个物理因子的得分稳定。', '',
              '## 5. 合并作为复合观测分数，而非救活第二潜因子', '',
              '预定义驱动分数=(zFD-zPSV-zSA-zFN)/4，控制端复合分数=(zSE+zGTE)/2，总分=(驱动分数+控制端复合分数)/2。各人在每记录等权的全部有效主相位窗口上标准化，再按记录均值、状态等记录均值聚合。不能把人内中心化后的总体均值接近0当作14人结构证据。', '',
              '| 分数 | 清醒／困倦配对人数 | 困倦−清醒均值 | 整人bootstrap 95% CI | 精确符号翻转p | Holm p |',
              '|---|---:|---:|---|---:|---:|']
    for name, fit in validity.items():
        lines.append(f'| {name} | {fit["n_pairs"]} | {fit["mean_drowsy_minus_alert"]:.3f} | [{fit["ci"][0]:.3f}, {fit["ci"][1]:.3f}] | {fit["p_exact_signflip"]:.3f} | {fit["p_holm"]:.3f} |')
    lines += ['', '三项差值区间均跨0，控制端点估计还与“困倦时失序增强”的预期方向相反。因此合并可消除两个同源指标的重复呈现，但并没有验证“失序增强”，也没有构成修正后双因子成立的证据。', '',
              '## 6. 最强替代解释：同源熵与事件数', '',
              '| 相位 | 原SE–GTE相关（每人等权） | 对log注视事件数残差化后的每人相关均值 |',
              '|---|---:|---:|']
    for phase, fit in redundancy.items():
        lines.append(f'| {phase} | {fit["SE_GTE_equal_subject_correlation"]:.3f} | {fit["SE_GTE_event_count_adjusted_mean_subject_correlation"]:.3f} |')
    lines += ['', 'FN×30可恢复整数注视事件数（最大舍入误差约1.4e-14）；线性控制log事件数后高相关仍存在。因此事件数的这种简单线性解释不足以消除冗余，但不能声称已控制全部熵估计偏差。', '',
              '当前GTE实际为H(当前网格,下一网格)=H(当前网格)+H(下一网格|当前网格)，天然包含占据边际熵。SE用全部注视事件，前式当前边际用除最后事件以外的事件，所以不能直接把GTE-SE说成精确条件熵。固定网格占据分布与事件数的真实序列洗牌，是判别“独立转移信息”与“边际分布重复计量”的必要对照，当前矩阵无法执行。', '',
              '## 7. 三选一解释与后续唯一目标', '',
              '**A不选：** 数值可容许性、平均共同度、主载荷、方向与稳定性均未整体通过。', '',
              '**C不选：** 单因子平均共同度约0.30，且未覆盖所有指标；三因子df=0并有弱指标和边界／估计器敏感性。没有经稳定性与方向效度验证的替代结构，不能由失败推导单维或三因子。', '',
              '**B明确交付：** 当前六指标的双因子主张不获支持，SE/GTE仅合并成中性复合观测分数；停止在当前矩阵追求结构通过。下一步保留原科学目标中的一个判别问题：“在固定占据分布和事件数后，疲劳是否改变转移组织？”先做测量验证，经导师确认再执行，不继续SI-MSET训练。', '',
              '若控制后的转移信息随疲劳稳定变化，得到的是独立时序表型证据，还需构念效度；若不变化，控制端现有指标应收缩为空间分布代理，不能称为独立疲劳机制。统计关联不等同于因果机制。', '',
              '## 8. 复现与原始数据边界', '',
              '项目根目录执行：', '', '```bash',
              '.venv/bin/python scripts/close_efa_1202.py --config configs/dual_factor_efa_closure_1202.yaml',
              '```', '',
              '默认结果目录已有完整结果时拒绝覆盖。重跑请复制配置并修改output.root；仅重新生成可读报告使用`--report-only`。无需GPU或原始EDF即可复现矩阵层面的结果。', '',
              f'输入SHA256：`{manifest["input_sha256"]}`。', '',
              f'源配置SHA256：`{manifest["source_config_sha256"]}`。', '',
              '原始EDF未在本节点，源配置记录的P70／Hampel51参数不是实际阈值和信号处理轨迹。不能把当前代码描述当作旧矩阵已经逐信号重算验证。完整定义、缺失率口径、配置字段与原始提取前置条件见[数据字典](../../docs/dual_factor/data_dictionary.md)。', '',
              '其余证据文件：[决策](decision.json)、[整人bootstrap](bootstrap_summary.json)、[逐人剔除](leave_one_subject_out_summary.csv)、[复合分数效度](composite_validity.json)、[冗余诊断](redundancy.json)。',
    ]
    (out / 'report.md').write_text('\n'.join(lines)+'\n')
    print('Report:', out / 'report.md')
