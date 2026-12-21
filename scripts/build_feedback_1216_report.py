#!/usr/bin/env python3
"""Build evidence-linked feedback response and a manuscript scaffold from finished runs."""
from pathlib import Path
import argparse
import json
import sys
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from dual_factor.run_manifest import save_json, file_hash
from eog_controls.report_evidence import evidence_narrative


def load_run(value):
    path = Path(value)
    if not path.is_absolute(): path = ROOT/path
    lock = json.loads((path/'protocol_lock.json').read_text())
    if lock['status'] != 'complete': raise ValueError(f'Incomplete run: {path}')
    return path, json.loads((path/'result.json').read_text())


def interval(ci, signed=True):
    return '['+', '.join(f'{v:+.3f}' if signed else f'{v:.3f}' for v in ci)+']'


def display_path(path):
    path = Path(path)
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def markdown_docx(md, target):
    doc = Document()
    style = doc.styles['Normal']; style.font.name = '宋体'; style.font.size = Pt(10.5)
    pending = []
    def flush():
        if not pending: return
        rows = [line.strip().strip('|').split('|') for line in pending]
        rows = [r for r in rows if not all(set(c.strip()) <= set('-: ') for c in r)]
        table = doc.add_table(rows=1, cols=len(rows[0])); table.style = 'Table Grid'
        for c, value in zip(table.rows[0].cells, rows[0]): c.text = value.strip()
        for row in rows[1:]:
            for c, value in zip(table.add_row().cells, row): c.text = value.strip()
        pending.clear()
    for line in md.read_text().splitlines():
        if line.startswith('|'): pending.append(line); continue
        flush()
        if line.startswith('#'):
            level = len(line)-len(line.lstrip('#')); doc.add_heading(line[level:].strip(), min(level, 3))
        elif line.startswith('!['):
            path = Path(line.split('](', 1)[1].rstrip(')'))
            if path.is_file(): doc.add_picture(str(path), width=Inches(6.0))
        elif line.strip(): doc.add_paragraph(line)
    flush(); doc.save(target)
    readback = Document(target)
    if len(readback.paragraphs) < 10: raise ValueError('Word readback unexpectedly empty')
    return {'paragraphs': len(readback.paragraphs), 'tables': len(readback.tables), 'bytes': target.stat().st_size}


def main(args):
    controls, cr = load_run(args.controls_run)
    power, pr = load_run(args.power_run)
    efa, er = load_run(args.efa_run)
    provenance, ar = load_run(args.provenance_run)
    training, tr = load_run(args.training_run)
    c5, c5r = load_run(args.c5_run)
    c5s = c5r['bootstrap_summary']
    training_lock = json.loads((training/'protocol_lock.json').read_text())
    evidence = evidence_narrative(tr, training_lock, ar, ROOT)
    inventory = pd.read_csv(provenance/'training_artifact_inventory.csv')
    checkpoints = inventory[inventory.path.str.endswith('.pt')]
    if len(checkpoints) != ar['checkpoint_references'] or int((~checkpoints.present).sum()) != ar['missing_checkpoints']:
        raise ValueError('Artifact inventory and summary disagree')
    if int((inventory.present & ~inventory.matches).sum()) != len(ar['present_artifact_hash_mismatches']):
        raise ValueError('Artifact mismatch inventory and summary disagree')
    if pr['state_predictions_sha256'] != file_hash(controls/'state_predictions.csv'):
        raise ValueError('Power and controls inputs disagree')
    metrics = pd.read_csv(controls/'metrics.csv')
    contrasts = json.loads((controls/'contrasts.json').read_text())
    rank = {r['baseline']: r for r in contrasts if r['calibration'] == 'rank'}
    p = pd.read_csv(power/'scenarios.csv')
    es = json.loads((efa/'simulation_summary.json').read_text())
    recovery_text = '；'.join(f'{s["scenario"]}情景C5恢复率为{s["C5_pass_probability"]:.1%}' for s in es)
    c5_text = (f'{recovery_text}。对第一份固定理想数据按原B=2000复核：proper比例={c5s["proper_fraction"]:.4f}，'
        f'内部可容许比例={c5s["interior_proper_fraction"]:.4f}，联合比例={c5s["joint_fraction"]:.4f}。'
        f'C5通过={c5s["C5_pass"]}，需结合内部解比例与区间条件解释；解析结构可恢复不保证当前14人/两指标因子配置的稳定性判据通过。'
        '该结果不证明疲劳机制不存在，也不据此放宽原门槛。')
    model_table = ['| 模型 | raw AUC | rank AUC | center AUC | rank同人正确排序 |', '|---|---:|---:|---:|---:|']
    for name in ['full', 'six_mlp', 'pointwise', 'six_lr', 'global_lr']:
        f = metrics[metrics.model == name].set_index('calibration')
        model_table.append(f'| {name} | {f.loc["raw","auc"]:.3f} | {f.loc["rank","auc"]:.3f} | {f.loc["center","auc"]:.3f} | {int(f.loc["rank","correct_subject_orderings"])}/10 |')
    contrast_table = ['| full的对照 | ΔAUC | 整人配对95%CI | 原两比较Holm p | 扩展三比较Holm p | 原数值门槛 |', '|---|---:|---|---:|---:|---|']
    for name in ['six_mlp', 'pointwise', 'six_lr']:
        r = rank[name]
        old = f'{r["p_holm_original_two_comparisons"]:.3f}' if 'p_holm_original_two_comparisons' in r else '不属原家族'
        contrast_table.append(f'| {name} | {r["delta_auc"]:+.3f} | {interval(r["delta_ci"])} | {old} | {r["p_holm_extended_three_comparisons"]:.3f} | {"通过" if r["numeric_gate_pass"] else "未通过"} |')
    power_table = ['| 对照 | 10人检出概率范围（δ=.05） | 10人中位CI宽度范围 | 80人检出概率范围 |', '|---|---:|---:|---:|']
    for name in ['six_mlp', 'pointwise', 'six_lr']:
        a = p[(p.baseline == name) & (p.n_subjects == 10) & (p.target_delta_auc == .05)]
        b = p[(p.baseline == name) & (p.n_subjects == 80) & (p.target_delta_auc == .05)]
        power_table.append(f'| {name} | {a.positive_detection_probability.min():.3f}–{a.positive_detection_probability.max():.3f} | {a.median_delta_ci_width.min():.3f}–{a.median_delta_ci_width.max():.3f} | {b.positive_detection_probability.min():.3f}–{b.positive_detection_probability.max():.3f} |')
    efa_table = ['| 14人模拟情景 | 单次联合判据恢复率 | C5恢复率 | C5的MC95%区间 | 平均SE/GTE r |', '|---|---:|---:|---|---:|']
    for s in es:
        efa_table.append(f'| {s["scenario"]} | {s["joint_pass_probability"]:.3f} | {s["C5_pass_probability"]:.3f} | {interval(s["C5_pass_mc_ci"],False)} | {s["mean_SE_GTE_r"]:.3f} |')
    train_table = ['| 训练诊断 | 已得结果 |', '|---|---|']
    for check in tr['checks']:
        if 'status' in check: info = check['status']
        elif 'test_auc' in check:
            info = f'独立合成测试AUC={check["test_auc"]:.3f}, acc={check["test_accuracy"]:.3f}'
            if 'paired_permutation_max_logit_difference' in check:
                info += f'；同多集反转logit最大差={check["paired_permutation_max_logit_difference"]:.2e}，期望近似chance'
        else: info = f'BCE={check["binary_loss"]:.4f}, acc={check["accuracy"]:.3f}, pass={check["pass"]}'
        train_table.append(f'| {check["test"]} | {info} |')
    report = '\n'.join([
        '# 12月16日反馈整改结果（12月18日最新运行复核版）', '',
        '本轮已补跑匹配six-LR，完成原两比较及扩展三比较Holm敏感性、90个功效情景、EFA已知结构恢复模拟、训练诊断、归档哈希核验和论文骨架。下述结果来自完成的运行目录；原实验文件保持原样。', '',
        '## 1. 匹配六指标基线与严格对照', '', *model_table, '', *contrast_table, '',
        'six-LR固定C=1、lbfgs、max_iter=2000，使用既有LOSO训练8人、验证1人（不参与拟合）、测试1人；训练样本按subject×label加权，标准化只在训练被试拟合。共享既定二分类标签、540测试窗与校准；没有深度模型的ordinal/pair/adversarial辅助目标，也不匹配参数量。因此它补的是线性基线，不是第三个“同监督/同容量深度模型”。', '',
        'full使用12/06重新训练的零噪声三种子融合，不使用旧v1.2预测替代。三个主对照均未通过ΔAUC≥.05且区间下界>0的既有判据。full对global_lr虽通过数值门槛，但global_lr不是六指标强基线，不提升为核心贡献。', '',
        '本轮所有比较复用2000次相同整人重采样，seed=2026121801；既有两比较历史区间是另一固定种子，端点轻微变化属于Monte Carlo差异，不是模型结果变化。没有挑选bootstrap种子。', '',
        'Holm采用1024种整人交换两方法分数的单侧精确检验；原两比較为主家族，six-LR加入后的三比较另列。交换性是强零假设，且LOSO共享训练被试；这里只作探索性敏感性，不宣称通用等AUC检验，也不把边际bootstrap区间称为Holm同时区间。', '',
        f'![主结果图]({controls/"main_comparison.png"})', '',
        '## 2. 功效与精度：10人回答能力的条件估计', '', *power_table, '',
        '90个情景=3条实际配对分数协方差模板×5个人数×3个真实效应×2个相关缩放。每情景1000次外层高斯被试分数模拟、500次内层整人bootstrap。JSON/CSV保存检出概率的Wilson MC区间、组合门槛概率和CI宽度。δ=0用于假阳性检查；δ=.05为事先固定目标。', '',
        f'δ=0时正向误拒绝概率范围：{p[p.target_delta_auc==0].positive_detection_probability.min():.3f}–{p[p.target_delta_auc==0].positive_detection_probability.max():.3f}；小样本百分位区间及协方差近似的误差需纳入解释。', '',
        '在该条件模拟下，10人对δ=.05的检出率远低于.5；所试人数至80人仍未达到.8。当前输出不能给出“招募某个确定人数即可回答”的保证，更不能据此断言真实10人研究的精确power。分数有界而高斯无界、协方差来自已查看10人、模型不重训、没有家族校正功效，这些限制已锁入result.json。结论应写为“小样本下当前精度不足以稳定识别0.05增量”，不写“增量不存在”。', '',
        '## 3. EFA五查与已知结构恢复', '',
        '已回读12/02各非重叠相位的一/二/三因子拟合，不重复伪造一个新对照。完整表在existing_model_comparisons.csv。六指标三因子df=0，四指标自由2/2 df=−1：均不能以低残差证明更优或作为结构成立证据。', '',
        f'解析4/2阳性对照：两种估计器、两情景联合判据全部通过={er["analytic_positive_control_pass"]}。', '', *efa_table, '',
        '每情景200个14人数据集，保留实际subject/record/window数量，每份数据100次整人bootstrap复用现有结构相关估计与bounded_uls/promax/C5判定。解析正常结构控制验证估计器可恢复已知信号；有限样本模拟把单次联合判据与C5稳定性分开。高SE/GTE情景叠加实际边际与AR(1)=.5；边际变换改变Pearson结构，故标为copula敏感性。该结果是指定生成机制下的恢复概率，不是实际14人的精确功效或“两个机制不存在”的证明。', '',
        c5_text, '',
        '上午与服务器的同种子模拟存在差异，不能将它直接解释为新增生物学发现。高斯生成协方差具有重复特征值，默认SVD采样的分解基在不同数值后端可能改变固定种子的样本。复现材料应保存生成样本/矩阵哈希与运行环境；具体定位证据见`docs/dual_factor/efa_cross_runtime_1218.md`。', '',
        '## 4. 训练管线排错', '', *train_table, '',
        evidence['training_text'], '', evidence['common_pending'], '',
        '## 5. 复现材料与五查状态', '',
        f'完成记录核验：{ar["completed_tasks"]}任务、{ar["checkpoint_references"]}个.pt引用、缺失{ar["missing_checkpoints"]}个；现有文件哈希不符{len(ar["present_artifact_hash_mismatches"])}个；真实张量存在={ar["tensor_present"]}。当前预处理源码/配置独立哈希已保存；12/06特征提取历史哈希已逐项回读；11月历史缓存仍不能补成预处理逐点同源证明。', '',
        evidence['archive_text'], '',
        '| 五查 | EFA | 新线 |', '|---|---|---|',
        '| 条件 | 14人/指标集/相关水平限定；不声称机制不存在 | 10人/540窗/已查看样本；记录级KSS分布已保存，可靠性不能从单次自评估计 |',
        '| 统计 | 复用整人bootstrap与原判据 | 配对CI、独立AUC重算、Holm敏感性已完成；不含重训练不确定性 |',
        '| 基线 | 现有1/2/3因子对照已整理；2/2识别限制已说明 | six-LR与six_mlp并列完成 |',
        f'| 管线 | 解析阳性+有限样本恢复完成 | {evidence["pipeline_text"]} |',
        '| 功效 | 200次条件恢复模拟；非实际总体精确power | 90个条件分数情景；非真实训练管线power |', '',
        '五查当前为“已补证据、仍有明确缺口”，不宣称已经五查全过或“真负结果”。'+evidence['next_action'], '',
        '## 6. 论文与投稿执行', '',
        '已产出8页写作容量分配与前4节成段的论文骨架，以及结果表、主图PNG/PDF、EFA边界章节、局限和结论。它是初稿骨架，不冒充已排版8页终稿。推荐IJCAI优先、ICML备选；官网日期已回读，具体模板/页数/双盲/LLM披露仍待CFP。未提交，未产生投稿编号。独立数据新增数量=0，取得渠道/时间尚无证据，书面暂定继续10人探索性稿，同时等待可行性材料。', '',
        '学校正式毕业要求尚无原文材料；2027-02-16投寄目标按老师反馈纳入倒排，不提升为已核实校规。', '',
        '## 7. 可复现索引', '',
        *[f'- {name}：`{display_path(path)}`' for name,path in [('匹配对照',controls),('功效情景',power),('EFA恢复',efa),('原B=2000 C5诊断',c5),('训练诊断',training),('归档审计',provenance)]], '',
        '- 完整执行方案：`docs/dual_factor/1216反馈整改执行计划.md`。',
        '- 当前论文：`docs/paper/paper_draft_1218.md`。',
    ])+'\n'
    report_path = ROOT/'docs/biweekly_report/1216反馈整改结果-12-18.md'
    report_path.write_text(report)
    paper = '\n'.join([
        '# 连续EOG疲劳判别的信息来源与校准边界：被试配对方法对照', '',
        '工作稿：2026-12-18；8页容量骨架，前四节成段。尚非投稿终稿；作者、文献条目、官方模板和页数规则待最终整合。旧10月提纲中的“双因子已支持”不沿用。', '',
        '## 8页容量安排', '',
        '| 部分 | 拟占页数 | 本版状态 |', '|---|---:|---|',
        '| 摘要与引言 | 1.5 | 成段 |', '| 相关工作 | 0.5 | 论述成段，正式引文待核验 |',
        '| 测量边界 | 1.0 | 成段，详表入附录 |', '| 方法 | 1.5 | 成段 |',
        '| 结果与主图 | 2.0 | 实测表与图，审计结果已并入 |', '| 局限与结论 | 0.5 | 成段 |',
        '| 参考文献及格式弹性 | 1.0 | 以正式CFP为准 |', '',
        '## Abstract', '',
        '连续生理信号模型的评价需要区分手工指标之外的信息、时间排列带来的信息以及被试分数校准的影响。本文提出基于共享被试划分的对照框架，将连续EOG编码器与六指标线性模型、同容量六指标非线性模型以及同输入顺序不敏感编码器并列评价，并独立考察校准参考的数量与状态组成。在已被查看的DROZY数据上，10名具备清醒和困倦状态的被试提供540个非重叠测试窗。三种子融合的full、six_mlp、pointwise和six-LR的rank状态AUC分别为0.870、0.720、0.850和0.700；full对三者的配对区间均包含零。结合记录级标签审计、条件功效情景与已知信号控制，我们给出当前样本下可以识别的信息与需要独立验证的边界。该研究提供了用于小样本生理信号建模的可审计评价流程，而不将网络容量或原始输入复杂度直接等同于额外疲劳信息。', '',
        '## 1. Introduction', '',
        '疲劳监测需要从可采集的生理信号中得到能跨被试比较的状态分数。EOG提供连续眼部电活动，既能构造注视、扫视与空间分布指标，也能输入端到端编码器。然而，连续输入、较大的模型以及被试内分数校准同时变化时，一项性能差异很难对应到一个明确的信息来源。评价的关键问题是：在共享被试划分和测试窗口的条件下，连续输入是否带来六指标之外的信息，时间排列是否提供进一步增量。', '',
        '这一问题还依赖测量方案的可识别性。本文的前期六指标方案将FD、PSV、SA、FN与SE、GTE组成4/2候选结构。以被试和记录等权的相关估计、非重叠相位和整人bootstrap复核后，该方案未建立稳定结构。此结论对应当前指标集和采集条件，支持把后续问题转为直接可检验的方法对照；它不要求证明疲劳只能由一个潜在机制解释。', '',
        '本文保持输入/容量/监督之间的比较职责：six_mlp与full使用相同的辅助目标与接近的参数量，检查输入表示差异；pointwise与full接收同一三通道张量，并对时间位置置换保持不变，检查排列敏感编码的作用；six-LR提供共享二分类标签的固定线性基线。raw、rank和center复用冻结预测，分离参考实验进一步检查离线校准是否依赖评价窗自身进入参考。', '',
        '贡献包括三项：第一，提供把输入表示、排列敏感性和校准参考拆开的被试配对评价协议；第二，提供10人探索性样本下的效果区间、最简线性基线和条件数据需求分析；第三，提供从测量结构到训练编码器的阳性控制与复现审计，使“未通过门槛”的解释能够追溯到具体条件。本文不提出Transformer全面优于手工指标的主张，也不将当前区间解释为无增量的证据。', '',
        '## 2. Related Work', '',
        '相关工作应围绕三个问题组织。生理疲劳监测部分比较EOG指标与连续信号表征的评价单位、标签来源与跨被试划分，而不把不同数据集的窗口准确率直接排成性能榜。测量结构部分区分可观测指标的相关模式与潜在机制成立，尤其报告两指标因子、冗余熵指标及小样本聚类带来的识别条件。校准与评价部分讨论被试内分数变换如何改变跨人可比性，并区分离线批参考与未来在线可用参考。', '',
        '正式稿引用从已有 `docs/dual_factor/literature_gaps.md` 的原始条目重新核验，并补充与连续EOG、置换不变编码器及聚类推断直接相关的公开来源。当前不填写未经核实的DOI，不使用“首次”或“现有研究均未研究”等穷尽性表述。对照基线的具体用途由本实验协议给出，不凭文献名称替代匹配条件。', '',
        '## 3. Measurement Boundary', '',
        '六指标候选结构覆盖FD、PSV、SA、FN、SE和GTE。14名被试的全部有效记录用于测量复核，统计单位保持整人聚类，相关矩阵采用被试与记录等权汇总。12/02的2000次bootstrap中158次可容许（7.9%），18次达到内部解门槛（0.9%），联合判据通过0次；14次逐人剔除均未恢复稳定结构。控制事件数量后的SE/GTE相关仍为0.911–0.939。可容许率描述数值解的可接受程度，不代表已知真实4/2结构的检出概率。', '',
        '一、二、三因子拟合结果共同界定结构证据。六指标三因子自由度为零，四指标自由2/2模型自由度为负，较低残差不能证明它们是成立的潜在结构。已知载荷4/2的解析控制及有限样本模拟用于检验估计与稳定性判据能否恢复注入结构，其条件与恢复率另列，不取代真实数据的测量结论。因此本节结论限定为：在当前14人、指标集和相关水平下，4/2结构未被稳定识别。', '',
        '## 4. Method', '',
        'DROZY EOG采用既有预处理配置，将每30秒窗口重采样为128Hz三通道张量（3840点），窗口步长10秒。主评价采用phase-0非重叠窗；标签按KSS≤4为清醒、KSS≥6为困倦，中间标签不进入二分类主评价。10名具备两状态的被试产生540个固定测试窗。每折测试1人、验证1人、训练8人；每种深度模型训练3个固定种子，使用相同早停与采样规则。所有比较复用相同窗口主键及状态标签。', '',
        'full为连续EOG SI-MSET编码器；six_mlp接收同窗六指标并使用训练被试拟合的标准化器；pointwise以共享逐点映射及对称池化编码同一三通道张量。参数量分别为298475、298570、298475。pointwise不读取时间索引，但第三通道由预处理得到速度，仍含局部变化信息，因此该对照检查张量排列，而非所有时间信息。six-LR固定C=1，训练折标准化和subject×label加权；没有深度模型辅助目标。', '',
        '三个深度模型共用二分类、KSS回归、排序与身份对抗训练设置，输入噪声设为零。训练预算与早停规则统一，最优epoch中位数分别4、12、17，收敛动态不相同，因此不把性能差异全部归因于输入信息。six-LR不使用验证或测试AUC选择超参数。', '',
        '窗口概率转换为logit后，raw保持原分数，center减去被试批次中位数，rank使用被试批次mid-rank。随后在subject×state内平均，得到每人清醒/困倦两状态分数并计算状态AUC。rank为既有主协议以保持历史可比性，不根据本轮test结果在三种校准中择优；raw与center为敏感性。rank/center使用未标注批分布，均为离线评价。', '',
        '不确定性以2000次整人配对bootstrap描述，重采样同时保留每人的两状态及所有方法分数。主门槛为ΔAUC≥.05且95%区间下界>0；原full对six_mlp/pointwise组成两比较家族，新增six-LR作扩展三比较敏感性。方法交换检验依赖整人交换性假设，Holm校正不升级为确认性推断。功效部分用实际配对分数协方差的条件高斯生成模型报告δ=.05下的检出率与区间宽度，不声称真实完整管线精确power。', '',
        '## 5. Results', '', *model_table, '', *contrast_table, '',
        f'![主结果图]({controls/"main_comparison.png"})', '',
        'full的点估计高于两种六指标模型，当前配对区间覆盖零；对pointwise的点差为.020。这组结果报告当前精度下的增量范围，不证明效果等价或时序排列没有作用。', '',
        '### 5.1 Conditional Data Requirement', '', *power_table, '',
        '在条件分数模型中，10人对.05增量的检出率约为7%–10%，扩至80人的情景仍未达到80%。因此数据需求应以独立被试与目标区间宽度组织，当前不能保证一个精确样本量。增加同一人的窗口数量不增加独立被试数。', '',
        '### 5.2 Calibration Reference Sensitivity', '',
        '在与分离参考共享的固定评价子集中，full全批参考AUC=.860、分离参考=.870，自然状态比例参考数量10/20时为.865/.870。该子集与主表全部540窗不同，不能把.860与主表.870当作相同评价集合。参考状态组成变化下full为.830–.875，six_mlp为.735/.750/.670；这些是参考采样敏感性，不是人群95%置信区间。600个不可估计重复源于相应参考窗数量不足，按不可估计保留，不择优删除后外推。', '',
        '### 5.3 Pipeline Controls', '', *efa_table, '', *train_table, '',
        evidence['real_text']+'解析结构控制和独立合成信号测试提供局部管线证据。'+evidence['common_pending']+'完整审计路径见整改报告。', '',
        c5_text, '',
        '## 6. Limitations', '',
        '当前评价来自10名DROZY被试，数据已经参与问题选择与模型修订，属于探索性方法对照。记录级KSS是自评困倦标签，不能从单次自评估计测量可靠性；没有独立设备、外部数据集或新增被试验证。固定预测bootstrap不包含重训练不确定性，LOSO共享训练被试；条件高斯功效不等同于实际管线功效。', '',
        'rank与center依赖离线批次参考，不能据此声称在线/实时性能。full与six_mlp/pointwise虽统一预算和早停规则，优化动态仍不同；six-LR的辅助目标和容量不匹配。'+evidence['paper_archive_text']+'历史缓存缺预处理独立源码哈希，因此当前源码哈希不补成历史预处理逐点同源证明。合成控制仅验证相应编码/损失路径。', '',
        '## 7. Conclusion', '',
        '本文将连续EOG疲劳判别的评价拆成输入表示、时间排列和校准参考三个可审计问题，并用共享被试配对结构给出效果区间。当前探索性样本支持明确评价条件与数据需求，连续输入和排列敏感性的独立增量仍需在预先锁定的独立被试上检验。该框架使后续研究能够围绕可识别的信息设计数据采集和对照。', '',
        '## 投稿前待补材料', '',
        '- 作者名单、贡献、利益冲突与LLM披露；官方模板、页数与双盲要求。',
        '- 正式引用核验与相关工作精简；审计附录及全部结果图表导出。',
        '- '+evidence['archive_pending'],
        '- '+evidence['next_action'],
        '- 新增独立数据取得可行性；没有数据时保持当前外推范围。',
    ])+'\n'
    paper_path = ROOT/'docs/paper/paper_draft_1218.md'; paper_path.parent.mkdir(exist_ok=True); paper_path.write_text(paper)
    readback = {}
    for md in [report_path, paper_path]: readback[display_path(md)] = markdown_docx(md, md.with_suffix('.docx'))
    save_json(ROOT/'results/feedback_1216/delivery_index.json', {'runs': {
        k: display_path(v) for k,v in [('controls',controls),('power',power),('efa',efa),('c5_diagnostic',c5),('provenance',provenance),('training',training)]},
        'outputs': {display_path(p): file_hash(p) for p in [report_path, report_path.with_suffix('.docx'), paper_path, paper_path.with_suffix('.docx')]},
        'current_delivery_source_sha256': {display_path(p): file_hash(p) for p in [
            ROOT/'configs/feedback_1216.yaml', ROOT/'scripts/run_feedback_1216.py',
            ROOT/'scripts/check_feedback_training.py', ROOT/'scripts/diagnose_efa_c5.py',
            Path(__file__), ROOT/'src/eog_controls/feedback.py', ROOT/'src/eog_controls/feedback_audit.py', ROOT/'src/eog_controls/report_evidence.py',
            ROOT/'scripts/inspect_efa_cross_runtime.py', ROOT/'scripts/replay_efa_cross_runtime.py']},
        'evidence_state': evidence,
        'word_readback': readback})
    print(report_path); print(paper_path); print(readback)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ['controls', 'power', 'efa', 'provenance', 'training', 'c5']: parser.add_argument(f'--{name}-run', required=True)
    main(parser.parse_args())
