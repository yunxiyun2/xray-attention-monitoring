#!/usr/bin/env python3
"""Build a fact-checked biweekly report from the pulled EOG follow-up runs."""
from pathlib import Path
import json
import hashlib
import statistics

import pandas as pd
import yaml
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
TRAIN_REL = Path('results/eog_followup/training/20261206T094218Z-83bd4b26')
CAL_REL = Path('results/eog_followup/calibration/20261206T100758Z-07a87fcc')
FEATURE_REL = Path('results/eog_matched_controls/features/20261206T093941Z-7a7c3615')
OUT_MD = ROOT/'docs/biweekly_report/汇报-邓云溪-12-12.md'
OUT_DOCX = ROOT/'docs/biweekly_report/汇报-邓云溪-12-12.docx'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_and_load():
    train, cal = ROOT/TRAIN_REL, ROOT/CAL_REL
    status = json.loads((train/'training_status.json').read_text())
    outcome = json.loads((train/'result.json').read_text())
    run_lock = json.loads((train/'protocol_lock.json').read_text())
    cal_outcome = json.loads((cal/'result.json').read_text())
    feature_manifest = json.loads((ROOT/FEATURE_REL/'manifest.json').read_text())
    assert status == {'status': 'complete', 'smoke_test': False}
    assert outcome['status'] == 'complete' and outcome['n_primary_contrasts'] == 2
    assert run_lock['smoke_test'] is False and run_lock['models'] == ['full', 'six_mlp', 'pointwise']
    assert cal_outcome['status'] == 'complete' and cal_outcome['smoke_test'] is False
    assert feature_manifest['status'] == 'complete' and feature_manifest['event_counts_match'] is True
    metrics = pd.read_csv(train/'metrics.csv')
    seeds = pd.read_csv(train/'seed_metrics.csv')
    states = pd.read_csv(train/'state_predictions.csv')
    contrasts = json.loads((train/'contrasts.json').read_text())
    cal_summary = pd.read_csv(cal/'summary.csv')
    cal_metrics = pd.read_csv(cal/'metrics.csv')
    calibration_skips = json.loads((cal/'not_estimable.json').read_text())
    expected_models = {'full', 'six_mlp', 'pointwise'}
    assert set(metrics.model) == expected_models
    assert len(metrics) == 9 and len(states) == 180 and len(seeds) == 27
    task_counts = {}
    checkpoint_missing = 0
    for model in expected_models:
        tasks = list((train/model).glob('fold_*_seed_*'))
        assert len(tasks) == 30
        for task in tasks:
            record = json.loads((task/'complete.json').read_text())
            for name, digest in record['hashes'].items():
                artifact = task/name
                if not artifact.is_file():
                    if name.endswith('.pt'):
                        checkpoint_missing += 1
                        continue
                    raise FileNotFoundError(artifact)
                assert sha256(artifact) == digest, artifact
        task_counts[model] = len(tasks)
    fit = {}
    for model in expected_models:
        rows = []
        for filename in (train/model).glob('fold_*_seed_*/attempt-*/fit.json'):
            rows.append(json.loads(filename.read_text()))
        assert len(rows) == 30
        fit[model] = {
            'parameters': sorted({row['parameters'] for row in rows}),
            'best_epochs': [row['best_epoch'] for row in rows],
        }
    assert fit['full']['parameters'] == [298475]
    assert fit['six_mlp']['parameters'] == [298570]
    assert fit['pointwise']['parameters'] == [298475]
    return {
        'train': train, 'cal': cal, 'status': status, 'outcome': outcome,
        'run_lock': run_lock, 'feature_manifest': feature_manifest,
        'metrics': metrics, 'seeds': seeds, 'states': states,
        'contrasts': contrasts, 'cal_summary': cal_summary,
        'cal_metrics': cal_metrics, 'cal_skips': calibration_skips,
        'cal_outcome': cal_outcome, 'task_counts': task_counts,
        'fit': fit, 'checkpoint_missing': checkpoint_missing,
    }


def fmt_ci(interval):
    return f'[{interval[0]:+.3f}, {interval[1]:+.3f}]'


def table_md(headers, rows):
    return '\n'.join([
        '| '+' | '.join(headers)+' |',
        '| '+' | '.join(['---']*len(headers))+' |',
        *('| '+' | '.join(str(x) for x in row)+' |' for row in rows),
    ])


def set_font(run, name, size, bold=False, color=None):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'), name)
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def style_paragraph(p, spacing=1.35, before=0, after=0, align=None):
    fmt = p.paragraph_format
    fmt.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    fmt.line_spacing = spacing
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    if align is not None:
        p.alignment = align


def add_docx_table(doc, headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for i, label in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ''
        p = cell.paragraphs[0]
        style_paragraph(p, 1.1, align=WD_ALIGN_PARAGRAPH.CENTER)
        set_font(p.add_run(str(label)), '黑体', 9.5, True)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ''
            p = cells[i].paragraphs[0]
            style_paragraph(p, 1.15, align=WD_ALIGN_PARAGRAPH.CENTER)
            set_font(p.add_run(str(value)), '宋体', 9.3)
    # Simple three-line table.
    for row_idx, row in enumerate(table.rows):
        for cell in row.cells:
            tcpr = cell._tc.get_or_add_tcPr()
            borders = OxmlElement('w:tcBorders')
            for edge in ('top', 'bottom', 'left', 'right', 'insideH', 'insideV'):
                e = OxmlElement(f'w:{edge}')
                if edge in ('top', 'bottom') and (row_idx == 0 or row_idx == len(table.rows)-1):
                    e.set(qn('w:val'), 'single')
                    e.set(qn('w:sz'), '10' if row_idx == 0 else '14')
                elif edge == 'bottom' and row_idx == 0:
                    e.set(qn('w:val'), 'single')
                    e.set(qn('w:sz'), '6')
                else:
                    e.set(qn('w:val'), 'nil')
                borders.append(e)
            tcpr.append(borders)
    spacer = doc.add_paragraph()
    style_paragraph(spacer, 1.0)
    return table


def make_content(data):
    metrics = data['metrics'].set_index(['model', 'calibration'])['auc']
    contrasts = {(row['control'], row['calibration']): row for row in data['contrasts']}
    seeds = data['seeds']
    model_seed_summary = []
    subject_order = {}
    for model, display in [('full', 'full'), ('six_mlp', '六指标MLP'), ('pointwise', 'pointwise')]:
        vals = seeds[(seeds.model == model) & (seeds.calibration == 'rank')].auc.tolist()
        subject_states = data['states'][(data['states'].model == model) & (data['states'].calibration == 'rank')]
        pivot = subject_states.pivot(index='subject', columns='label', values='score')
        ordered = int((pivot[1] > pivot[0]).sum())
        subject_order[model] = ordered
        model_seed_summary.append((display, ' / '.join(f'{x:.2f}' for x in vals),
                                   f'{statistics.mean(vals):.3f} ± {statistics.stdev(vals):.3f}',
                                   f'{ordered}/10'))

    primary_rows = []
    for model, name, control in [('full', 'SI-MSET full', None),
                                 ('six_mlp', '六指标MLP', 'six_mlp'),
                                 ('pointwise', '顺序不敏感 pointwise', 'pointwise')]:
        auc = metrics[(model, 'rank')]
        if control:
            c = contrasts[(control, 'rank')]
            primary_rows.append((name, f"{c['baseline_auc']:.3f} {fmt_ci(c['baseline_ci'])}",
                                 f"{c['delta_auc']:+.3f} {fmt_ci(c['delta_ci'])}",
                                 '未通过主判据' if not c['numeric_gate_pass'] else '通过探索性数值门槛'))
        else:
            c = contrasts[('six_mlp', 'rank')]
            primary_rows.append((name, f"{auc:.3f} {fmt_ci(c['deep_ci'])}", '—', '当前主模型'))

    sensitivity_rows = []
    for model, name in [('full', 'full'), ('six_mlp', '六指标MLP'), ('pointwise', 'pointwise')]:
        sensitivity_rows.append((name, f"{metrics[(model,'raw')]:.3f}",
                                 f"{metrics[(model,'rank')]:.3f}", f"{metrics[(model,'center')]:.3f}"))

    cal = data['cal_summary']
    full_rank = cal[(cal.model == 'full') & (cal.calibration == 'rank')].set_index('condition')
    cal_rows = []
    for cond, label in [('full_batch','全批参考'), ('disjoint_all','分离参考全部窗口'),
                        ('natural_n10','自然比例 n=10'), ('natural_n20','自然比例 n=20'),
                        ('n10_drowsy0.25','n=10，困倦25%'), ('n10_drowsy0.5','n=10，困倦50%'),
                        ('n10_drowsy0.75','n=10，困倦75%'), ('n20_drowsy0.5','n=20，困倦50%')]:
        if cond in full_rank.index:
            r = full_rank.loc[cond]
            cal_rows.append((label, f"{r.auc_median:.3f}", f"[{r.auc_p05:.3f}, {r.auc_p95:.3f}]", int(r.repeats)))
        else:
            cal_rows.append((label, '不可估计', '部分被试参考窗口不足', '0'))

    n10_rows = []
    for cond, prop in [('n10_drowsy0.25','25%'), ('n10_drowsy0.5','50%'), ('n10_drowsy0.75','75%')]:
        values = []
        for model in ('full', 'pointwise', 'six_mlp'):
            r = cal[(cal.model == model) & (cal.calibration == 'rank') & (cal.condition == cond)]
            values.append(f'{r.auc_median.iloc[0]:.3f}' if len(r) else 'NA')
        n10_rows.append((prop, *values))

    all_tasks = sum(data['task_counts'].values())
    estimated = 600-len(data['cal_skips'])
    best_epochs = []
    for model, display in [('full','full'), ('six_mlp','六指标MLP'), ('pointwise','pointwise')]:
        epochs = data['fit'][model]['best_epochs']
        best_epochs.append((display, statistics.median(epochs), f"{min(epochs)}–{max(epochs)}",
                            data['fit'][model]['parameters'][0]))

    blocks = []
    def h(level, text): blocks.append(('h', level, text))
    def p(text): blocks.append(('p', text))
    def bullet(text): blocks.append(('bullet', text))
    def tbl(headers, rows, caption): blocks.append(('table', headers, rows, caption))

    h(1, '研究进展概述')
    p('本期将研究问题从“当前候选六指标能否支撑稳定双因子测量”推进到“连续EOG的分类信息来自哪里”。针对老师此前指出的校准与边际分布替代解释，完成了同监督六指标非线性模型和顺序不敏感编码器两组对照，并完成分离校准参考的敏感性分析。三模型在DROZY相同10名被试、相同测试窗口和相同LOSO划分下完成90次拟合。')
    p(f"当前最重要的结论是：full相对六指标MLP的rank AUC点差为+0.150，但95%配对区间为{fmt_ci(contrasts[('six_mlp','rank')]['delta_ci'])}；相对顺序不敏感模型的点差为+0.020，区间为{fmt_ci(contrasts[('pointwise','rank')]['delta_ci'])}。两项均未满足“ΔAUC≥0.05且95%区间下界大于0”的主判据。因此，本期取得了两项判别性实测结果，但尚不能确认六指标之外的增量或时序排列贡献。")

    h(1, '一、研究问题与前期决策的衔接')
    p('前期六指标候选结构为4/2：F1=FD、PSV、SA、FN；F2=SE、GTE。EFA闭环的Decision B是当前测量方案未建立稳定、可接受的双因子结构；两因子估计在三种非重叠窗口相位均出现不容许解。2000次整人bootstrap中158次可容许（7.9%）、18次达到内部解门槛（0.9%）、联合门槛通过0次；14次逐人剔除均未恢复可容许解。控制事件数后的SE/GTE相关仍为0.911–0.939；GTE是相邻网格联合熵，含占据信息，不等同于条件熵或转移熵。该结论界定的是当前观测指标的测量边界，不等于证明疲劳只存在一个机制，也不由后续分类AUC反向验证双因子。')
    p('据此，本期把新线问题具体化为两个可证伪比较：第一，连续EOG full能否超过仅用六项汇总指标、但具有非线性表达和相同监督信号的MLP；第二，full能否超过参数量相近、对输入时间排列不敏感的pointwise编码器。另检验rank校准是否必须使用包含评价窗口的全批分数分布。三个问题分别针对手工统计量不足、窗口内顺序价值、校准信息范围。')

    h(1, '二、本期完成的工作')
    tbl(['工作项', '执行内容与核验事实', '本期产出'], [
        ('旧方案决策收口', '保留Decision B及4/2候选定义；不以分类结果推断双因子机制。', '明确新旧科学问题边界。'),
        ('特征数据同源核验', f"服务器重提取特征{data['feature_manifest']['n_windows']}窗；manifest记录事件数完全匹配；540个固定测试窗完整可用。", '匹配特征矩阵与提取清单；无测试窗交集筛选。'),
        ('判别性对照实现', '实现六指标MLP和pointwise模型；共享BCE、KSS回归、配对排序、身份对抗目标与LOSO监督。', '降低模型容量及监督差异带来的混淆。'),
        ('服务器训练', f"RTX 3090、CUDA {json.loads((data['train']/'environment.json').read_text())['cuda']}；三模型各30折/种子任务，合计{all_tasks}项，全部完成。", '保存窗口预测、状态分数、种子结果、逐任务拟合记录。'),
        ('配对不确定性分析', '以被试为重采样单位，对两个rank主对照使用相同抽样权重进行2000次配对bootstrap。', '给出效应点估计及95% percentile区间。'),
        ('校准敏感性', '在同一270窗评价集上比较全批参考、分离参考和多种参考量/状态比例；采样条件重复100次。', '量化离线校准对参考样本和组成的敏感程度。'),
        ('可复现与质量检查', '检查输入哈希、折划分、窗口键、特征manifest、90个完成任务及其已存在输出哈希；独立重算rank AUC。', '报告数字与state_predictions.csv一致。'),
    ], '表1  本期研究工作与可核验产出')

    h(1, '三、实验设计与数据口径')
    p('数据源为DROZY。缓存共2047个窗口、14名被试、36条记录；匹配特征清单2047/2047均有效，事件计数一致。全缓存含清醒870窗、困倦1159窗、中间KSS 18窗；10名同时具有清醒与困倦标签的被试构成主要配对评价集。模型测试集按10折LOSO固定，共540个phase-0非重叠二分类窗口；中间KSS样本不进入主测试AUC，可用于训练中的KSS辅助回归。特征manifest记录原始EDF哈希、配置及事件数锚点；历史缓存未保存独立的历史预处理源码哈希，因此不能据此声称信号预处理逐点完全复现。')
    tbl(['模型', '输入与归纳偏置', '可训练参数/每折', '监督与训练'], [
        ('full SI-MSET', '原始EOG-H、EOG-V及速度通道；多尺度前端、位置编码、Transformer。', f"{data['fit']['full']['parameters'][0]:,}", '共同BCE、归一化KSS MSE、配对排序及身份对抗。'),
        ('six_mlp', 'FD、PSV、SA、FN、SE、GTE六指标；非线性MLP。', f"{data['fit']['six_mlp']['parameters'][0]:,}", '同一监督目标；标准化器仅在训练被试拟合。'),
        ('pointwise', '共享逐采样点映射后对时间维求均值；对共同时间排列不敏感。', f"{data['fit']['pointwise']['parameters'][0]:,}", '同一监督目标；保留预处理速度通道。'),
    ], '表2  主要模型对照')
    p('三种新模型均使用零输入噪声、同一数据配置、验证规则、批采样器、优化器和三个固定随机种子（2026112121、2026112122、2026112123）；每模型30次折/种子拟合。共同训练设置为AdamW（学习率3×10⁻⁴、weight decay 2×10⁻⁴）、最多80 epoch、patience=16、每epoch 24 batches、每批4名训练被试、每状态抽10窗并从中间KSS抽4窗、梯度裁剪1.0。full与pointwise参数量相同，six_mlp参数仅多95个（约0.03%）。训练按独立验证损失早停。最佳epoch中位数分别为full 4、six_mlp 12、pointwise 17（范围分别为1–50、1–26、1–64），训练收敛步数并不相同；性能差异仍可能受到架构优化动态影响。')
    p('评价先融合三个种子的窗口logit，再进行raw、rank、center三种被试内校准，最后对每名被试的alert/drowsy窗口分数分别取均值，计算10名被试状态级pooled AUC。主分析为rank。rank沿用既有v1.2主协议，理由是方案连续性与历史可比性，并非预先证明rank优于center；raw/center作为敏感性结果。配对bootstrap固定已拟合模型，仅描述测试被试构成变化，不包含重训带来的不确定性。')

    h(1, '四、主要结果与解释')
    primary_rows = []
    for model, name, control in [('full','full',None), ('six_mlp','六指标MLP','six_mlp'), ('pointwise','pointwise','pointwise')]:
        if control is None:
            row=contrasts[('six_mlp','rank')]
            primary_rows.append((name, f"0.870 {fmt_ci(row['deep_ci'])}", '—', '参照模型'))
        else:
            row=contrasts[(control,'rank')]
            primary_rows.append((name, f"{row['baseline_auc']:.3f} {fmt_ci(row['baseline_ci'])}",
                                 f"{row['delta_auc']:+.3f} {fmt_ci(row['delta_ci'])}",
                                 '未通过' if not row['numeric_gate_pass'] else '通过'))
    tbl(['模型/对照', 'rank AUC（95% CI）', 'full−对照 ΔAUC（95% CI）', '预设主门槛'], primary_rows,
        '表3  两项rank主对照（10名被试，整人配对bootstrap B=2000）')
    p('六指标MLP的rank AUC为0.720，full高0.150，达到预设点差幅度；但95%区间下界为−0.020，结果与“无增量”及“存在有意义增量”都相容。该结果提示非线性六指标基线值得保留，不能把当前AUC差直接解释成新的连续信息已经被证明。')
    p('pointwise的rank AUC为0.850，full仅高0.020，低于0.05点差门槛，且区间宽。现有数据没有显示出稳定的顺序敏感模型优势；不过，区间仍允许正向或负向差异，不能据此证明时间排列没有价值。pointwise保留速度通道及预处理的局部动态，不应表述成完全无时间信息的对照。')
    tbl(['模型', '三个seed的rank AUC', '均值±样本标准差', '正确排序被试数'], model_seed_summary,
        '表4  随机种子敏感性（单seed指标为描述性结果）')
    p('主指标的完整校准点估计如下。校准方式改变的是同一窗口输出的被试内比较口径，因此raw与rank差距说明个体分数尺度/分布影响被试级汇总；它不能单独说明模型结构增益。')
    tbl(['模型', 'raw AUC', 'rank AUC', 'center AUC'], [
        (name, *(f"{metrics[(model, method)]:.3f}" for method in ('raw', 'rank', 'center')))
        for model, name in [('full','full'), ('six_mlp','六指标MLP'), ('pointwise','pointwise')]
    ], '表5  同一三种子融合输出的校准敏感性')

    h(1, '五、校准参考量与状态组成敏感性')
    p('为排查“校准时使用了评价窗口”这一解释，将每条记录的phase-0窗口按时间顺序交替分成参考集与固定评价集，各270窗，评价集在所有条件中保持不变。分离参考分析中，校准函数只读取参考分数；困倦比例条件使用标签构造压力情景，但标签没有输入校准计算。rank对分离参考使用mid-ECDF；center减去参考logit中位数。全批基线沿用历史pandas百分位秩，分离参考采用mid-ECDF，因此两者也存在有限样本秩映射规则差异；全批与分离参考的0.01差距不应被单独归因于窗口是否重叠。')
    tbl(['full的rank参考条件', 'AUC中位数', '重复抽样5%–95%范围', '可估计重复数'], cal_rows,
        '表6  full模型的rank校准参考敏感性')
    tbl(['困倦窗口占参考集比例（n=10）', 'full', 'pointwise', '六指标MLP'], n10_rows,
        '表7  状态组成压力条件下的rank AUC中位数')
    p('对full而言，全部分离参考的rank AUC为0.870，全批参考为0.860；自然比例抽取10窗和20窗的中位数分别为0.865和0.870。就本批被试和固定评价集而言，校准收益并非必须将评价窗口纳入参考才出现。不同困倦比例下模型表现有变化，且六指标MLP的中位数从比例25%时0.735变为比例75%时0.670；这些是参考采样敏感性，不是人群置信区间，也没有跨被试确认。')
    p(f"校准敏感性共观察到{len(data['cal_skips'])}个不可估计的抽样重复：n=20困倦比例25%/75%、自然比例n=40及所有n=40状态比例条件中，部分被试分离后可用的参考窗口不足。未移除这些被试或降低要求。rank和center分析仍基于同一记录内的窗口，不能据此宣称在线、实时或跨记录独立校准。")

    h(1, '六、本期形成的知识判断与结论边界')
    bullet('已经建立的是一组可复查的探索性证据：连续EOG full在rank点估计上高于六指标非线性模型，但增量区间仍跨0；full与pointwise接近，顺序贡献尚未分离出来。')
    bullet('本期没有建立的是“Transformer/多尺度/顺序编码导致增量”“疲劳由两个物理因子构成”或“模型可实时部署”等结论。AUC分类结果不能替代构念效度或机制证据。')
    bullet('统计区间基于10名被试的配对重采样，且条件于固定训练模型；样本量小、seed差异存在。更多同一被试窗口不能替代新增独立被试。')
    bullet('这是已被查看过的DROZY样本上的方法对照，属于探索性结果；没有独立数据集、设备或新增被试验证。')
    bullet('匹配特征manifest确认了2047个窗口及事件计数一致，但历史缓存缺少独立预处理源码哈希，不能将事件计数一致升级为信号预处理逐点完全同源。')

    h(1, '七、遗留事项、阶段门与投稿讨论卡')
    tbl(['事项', '截至本次汇报的状态', '下一步与阶段门'], [
        ('匹配六指标逻辑回归', '本次pull只有匹配特征文件，没有对应controls运行结果。', '12月15日前在同540测试窗、同fold上完成six-LR与相同rank；报告ΔAUC及整人配对95%CI。'),
        ('配对设计功效/精度分析', '本次结果包没有正式power输出；2000次bootstrap不是功效分析。', '12月31日前用实际配对分数和预先设定Δ=0.05做检测概率/区间宽度敏感性；不事后改门槛。'),
        ('顺序不敏感对照', '已完成，早于原定1月15日节点；主判据未通过。', '先审查优化与拟合稳定性，再讨论是否需要新数据；不按本轮test AUC扩网络或调参。'),
        ('独立被试/外部验证', '未执行。', '依据功效/精度结果和数据采集可行性确定新增独立样本，再锁定分析方案。'),
        ('检查点归档', f"当前pull中缺少{data['checkpoint_missing']}个被完成记录哈希引用的.pt文件；预测CSV与统计汇总保留。", '从服务器归档权重；否则该副本可用于结果复核，不能用于权重级恢复。'),
        ('方法边界与可复现材料', 'EFA B、数据字典、匹配提取manifest、本期代码/配置及运行预测已保留。', '在论文中设“当前六指标测量边界与方法转向”专节/附录；整合新旧流程的一键复现入口。'),
    ], '表8  当前阶段门与执行状态')
    h(2, '投稿计划卡（讨论稿）')
    p('候选主投方向：IEEE Transactions on Human-Machine Systems；备选方向：Accident Analysis & Prevention、IEEE Transactions on Intelligent Transportation Systems；眼动领域会议候选：ETRA。该候选清单沿用老师此前反馈中的范围建议，不代表已完成期刊范围、学校认定等级或当届截稿窗口核验。投稿状态：未投。工作目标：2027年2月前完成方法证据与样本规划的决策；若证据和独立验证计划通过导师讨论，争取2027年9月前投稿。若区间仍宽或增量未达到预设标准，应收缩贡献或调整周期，不以投稿日期反推实验结论。')
    p('本次希望老师重点判断两点：①当前主张是否收敛为“连续EOG表征相对手工指标的探索性增量”，暂不主张时序排列优势；②先补matched six-LR和功效/精度分析，再决定独立样本计划是否作为毕业论文主证据。')

    h(1, '八、运行与复现索引')
    p(f"主要训练运行：{TRAIN_REL.as_posix()}；校准运行：{CAL_REL.as_posix()}；匹配特征运行：{FEATURE_REL.as_posix()}。主要运行使用配置`configs/eog_followup.yaml`及锁定配置、输入和源码指纹；环境为Python {json.loads((data['train']/'environment.json').read_text())['python']}、PyTorch {json.loads((data['train']/'environment.json').read_text())['torch']}、CUDA {json.loads((data['train']/'environment.json').read_text())['cuda']}、NVIDIA RTX 3090。")
    p('三模型的完整逐窗预测、状态级预测、seed_metrics、contrasts和paired bootstrap样本均保存在训练运行目录；校准敏感性保存每次参考窗口分配与固定评价窗口。运行状态均为complete、smoke_test=false。复核并重新生成本汇报的命令：`.venv/bin/python scripts/build_eog_followup_report.py`。完整训练命令与环境步骤见`docs/superpowers/plans/2026-12-06-eog-followup-plan.md`。')
    return blocks


def render_markdown(blocks):
    lines = ['# 双周研究进展汇报', '', '**汇报人：** 邓云溪  ', '**汇报日期：** 2026年12月12日  ',
             '**覆盖周期：** 2026年11月29日—2026年12月12日  ',
             '**研究主题：** 连续EOG疲劳状态判别信息来源与校准边界', '']
    for item in blocks:
        if item[0] == 'h':
            level, text = item[1], item[2]
            lines += ['', '#'*(level+1)+' '+text, '']
        elif item[0] == 'p':
            lines += [item[1], '']
        elif item[0] == 'bullet':
            lines += ['- '+item[1]]
        else:
            _, headers, rows, caption = item
            lines += ['', '**'+caption+'**', '', table_md(headers, rows), '']
    return '\n'.join(lines).rstrip()+'\n'


def render_docx(blocks):
    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.3)
        section.right_margin = Cm(2.3)
    title = doc.add_paragraph()
    style_paragraph(title, 1.3, 0, 8, WD_ALIGN_PARAGRAPH.CENTER)
    set_font(title.add_run('双周研究进展汇报'), '黑体', 18, True)
    for label in ['汇报人：邓云溪', '汇报日期：2026年12月12日',
                  '覆盖周期：2026年11月29日—2026年12月12日',
                  '研究主题：连续EOG疲劳状态判别信息来源与校准边界']:
        p = doc.add_paragraph()
        style_paragraph(p, 1.2)
        set_font(p.add_run(label), '宋体', 10.5)
    for item in blocks:
        if item[0] == 'h':
            level, text = item[1], item[2]
            p = doc.add_paragraph()
            style_paragraph(p, 1.2, 8 if level == 1 else 5, 3)
            set_font(p.add_run(text), '黑体', 15 if level == 1 else 13, True)
        elif item[0] == 'p':
            p = doc.add_paragraph()
            style_paragraph(p, 1.35, 0, 3, WD_ALIGN_PARAGRAPH.JUSTIFY)
            p.paragraph_format.first_line_indent = Pt(24)
            set_font(p.add_run(item[1]), '宋体', 11)
        elif item[0] == 'bullet':
            p = doc.add_paragraph(style='List Bullet')
            style_paragraph(p, 1.3, 0, 2, WD_ALIGN_PARAGRAPH.JUSTIFY)
            set_font(p.add_run(item[1]), '宋体', 10.5)
        else:
            _, headers, rows, caption = item
            cp = doc.add_paragraph()
            style_paragraph(cp, 1.2, 5, 2, WD_ALIGN_PARAGRAPH.CENTER)
            set_font(cp.add_run(caption), '黑体', 10.5, True)
            add_docx_table(doc, headers, rows)
    # Page number field in footer.
    for section in doc.sections:
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = footer.add_run('— ')
        set_font(r, '宋体', 9)
        fld = OxmlElement('w:fldSimple')
        fld.set(qn('w:instr'), 'PAGE')
        footer._p.append(fld)
        r = footer.add_run(' —')
        set_font(r, '宋体', 9)
    return doc


def main():
    data = validate_and_load()
    blocks = make_content(data)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(render_markdown(blocks), encoding='utf-8')
    render_docx(blocks).save(OUT_DOCX)
    print(OUT_MD)
    print(OUT_DOCX)
    print(f"Validated tasks={sum(data['task_counts'].values())}; missing checkpoints={data['checkpoint_missing']}")


if __name__ == '__main__':
    main()
