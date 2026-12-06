"""Orchestration, immutable outputs and human-readable exploratory reports."""
from pathlib import Path
from itertools import product
from importlib.metadata import version
import hashlib
import json
import platform
import numpy as np
import pandas as pd
import yaml

from dual_factor.run_manifest import create_run, file_hash, save_json
from .data import path, read_frame, load_inputs, KEYS, FEATURES
from .models import fit_controls, calibrate, aggregate
from .statistics import state_array, comparison_matrix, paired_bootstrap, paired_summary, template_covariance, simulate_design


def validate_config(cfg):
    if cfg.get('protocol') != 'eog-matched-controls-2026-12-06' or cfg.get('study_scope') != 'exploratory_fixed_predictions':
        raise ValueError('Only the frozen exploratory matched-controls protocol is supported')
    for section in ['inputs','data','models','evaluation','power','output']:
        if section not in cfg: raise ValueError(f'Missing config section {section}')
    if cfg['data']['feature_mode'] not in ['legacy_diagnostic','matched_exploratory']:
        raise ValueError('Unknown feature mode')
    if cfg['data']['grid_bins'] != 5: raise ValueError('Grid bins must remain 5 for this protocol')
    if cfg['data']['min_calibration_windows'] < 2: raise ValueError('Invalid calibration minimum')
    if cfg['models']['sample_weight'] != 'equal_subject_state' or cfg['models']['regularization_c'] != 1.0:
        raise ValueError('Invalid fixed LR settings')
    if cfg['models']['max_iter'] < 1: raise ValueError('Invalid max_iter')
    ev = cfg['evaluation']
    if ev['calibrations'] != ['raw','rank','center'] or ev['primary_calibration'] != 'rank' or ev['primary_baseline'] != 'six_lr':
        raise ValueError('Primary and sensitivity comparisons must not be silently changed')
    if ev['ci_level'] != .95 or ev['bootstrap_iterations'] < 2 or ev['min_delta_auc'] != .05:
        raise ValueError('Invalid bootstrap or numeric gate settings')
    power = cfg['power']
    if power['simulations'] < 2 or power['bootstrap_iterations'] < 2 or any(n < 3 for n in power['sample_sizes']):
        raise ValueError('Invalid power sample/replicate settings')
    if not all(0 <= s <= 1 for s in power['correlation_scales']): raise ValueError('Invalid correlation scale')
    if not all(.01 < a+d < .99 and .01 < a < .99 for a,d in product(power['baseline_aucs'],power['target_deltas'])):
        raise ValueError('Power target AUC outside supported bounds')
    if not cfg['output']['root']: raise ValueError('Missing output root')
    return cfg


def start_run(cfg, root, stage, smoke=False):
    out = create_run(path(root, cfg['output']['root'])/stage)
    (out/'config_used.yaml').write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    fingerprints = {}
    for filename in sorted((Path(root)/'src/eog_controls').glob('*.py')):
        fingerprints[str(filename.relative_to(root))] = file_hash(filename)
    for filename in [Path(root)/'scripts/run_eog_matched_controls.py',
                     Path(root)/'docs/superpowers/specs/2026-12-06-eog-matched-controls.md',
                     Path(root)/'docs/superpowers/plans/2026-12-06-eog-matched-controls-plan.md']:
        if filename.is_file(): fingerprints[str(filename.relative_to(root))] = file_hash(filename)
    lock = {'stage': stage, 'status': 'running', 'smoke_test': smoke,
            'protocol': cfg['protocol'], 'study_scope': cfg['study_scope'],
            'configuration_sha256': hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
            'source_fingerprints': fingerprints, 'data_previously_observed': True,
            'not_historical_preregistration': True, 'python': platform.python_version(),
            'versions': {name: version(name) for name in ['numpy','pandas','scipy','scikit-learn']}}
    # Written BEFORE fitting controls or generating a new experiment outcome.
    save_json(out/'protocol_lock.json', lock)
    return out


def finish(out, result):
    save_json(out/'result.json', result)
    lock = json.loads((out/'protocol_lock.json').read_text())
    lock['status'] = 'complete'
    save_json(out/'protocol_lock.json', lock)


def run_controls(cfg, root, smoke=False):
    bundle = load_inputs(cfg, root)
    out = start_run(cfg, root, 'controls', smoke)
    try:
        save_json(out/'data_audit.json', bundle['audit'])
        fingerprint_files = {'window_predictions': path(root,cfg['inputs']['deep_run'])/'window_predictions.csv',
                             'folds': path(root,cfg['inputs']['deep_run'])/'folds.csv',
                             'deep_config': path(root,cfg['inputs']['deep_run'])/'config_used.yaml',
                             'features': path(root,cfg['inputs']['feature_matrix']),
                             'metadata': path(root,cfg['inputs']['metadata']),
                             'cache_manifest': path(root,cfg['inputs']['cache_manifest'])}
        seed_path=path(root,cfg['inputs']['deep_run'])/'seed_predictions.csv'
        if seed_path.is_file(): fingerprint_files['seed_predictions']=seed_path
        if cfg['inputs']['feature_manifest']:
            fingerprint_files['feature_manifest']=path(root,cfg['inputs']['feature_manifest'])
        save_json(out/'input_fingerprints.json', {k:{'path':str(v),'sha256':file_hash(v)} for k,v in fingerprint_files.items()})
        audit_columns = KEYS+['kss','label','n_fixations','n_saccades','FN','feature_available']
        detail = bundle['joined'][audit_columns].copy()
        detail['derived_feature_n_fixations'] = detail.FN*bundle['deep_config']['data']['window_sec']
        detail.to_csv(out/'window_feature_audit.csv', index=False)
        lr, folds = fit_controls(bundle, cfg['models'])
        lr.to_csv(out/'lr_window_predictions.csv', index=False)
        save_json(out/'lr_folds.json', folds)
        bundle['deep'].to_csv(out/'fixed_deep_window_predictions.csv', index=False)
        window_tables, state_tables, arrays, metrics = [], [], {}, []
        frames = {'si_mset': bundle['deep'], **{name: f for name,f in lr.groupby('model')}}
        for name,frame in frames.items():
            for method in cfg['evaluation']['calibrations']:
                windows = calibrate(frame, method, cfg['data']['min_calibration_windows'])
                windows['model'] = name
                states = aggregate(windows);states['model'],states['calibration'] = name,method
                state_tables.append(states);window_tables.append(windows)
                values,_ = state_array(states,bundle['subjects'])
                key = f'{name}__{method}';arrays[key] = values
                metrics.append({'model':name,'calibration':method,'auc':comparison_matrix(values).mean(),
                                'correct_subject_ordering':int((values[:,1]>values[:,0]).sum()),'n_subjects':len(values)})
        pd.concat(window_tables,ignore_index=True).to_csv(out/'calibrated_window_predictions.csv',index=False)
        pd.concat(state_tables,ignore_index=True).to_csv(out/'state_predictions.csv',index=False)
        ev = cfg['evaluation'];iterations = min(100,ev['bootstrap_iterations']) if smoke else ev['bootstrap_iterations']
        all_draws,counts = paired_bootstrap(arrays,iterations,ev['seed'])
        all_draws.to_csv(out/'bootstrap_aucs.csv',index=False)
        np.savez_compressed(out/'bootstrap_counts.npz',counts=counts,subjects=np.array(bundle['subjects']))
        tail = (1-ev['ci_level'])/2
        for metric in metrics:
            ci = np.quantile(all_draws[f'{metric["model"]}__{metric["calibration"]}'],[tail,1-tail])
            metric.update(ci_low=ci[0],ci_high=ci[1])
        pd.DataFrame(metrics).to_csv(out/'calibration_metrics.csv',index=False)
        comparisons = []
        for baseline in ['six_lr','global_lr']:
            for method in ev['calibrations']:
                deep_key,base_key = f'si_mset__{method}',f'{baseline}__{method}'
                diff = all_draws[deep_key]-all_draws[base_key]
                ci = np.quantile(diff,[tail,1-tail])
                point = float(comparison_matrix(arrays[deep_key]).mean()-comparison_matrix(arrays[base_key]).mean())
                comparisons.append({'baseline':baseline,'calibration':method,'delta_auc':point,
                                    'ci_low':ci[0],'ci_high':ci[1], 'ci_width':ci[1]-ci[0],
                                    'numeric_gate_pass':bool(point>=ev['min_delta_auc']-1e-12 and ci[0]>0)})
        pd.DataFrame(comparisons).to_csv(out/'paired_comparisons.csv',index=False)
        primary,draws,_ = paired_summary(arrays['si_mset__rank'],arrays['six_lr__rank'],iterations,ev['seed'],ev['ci_level'],ev['min_delta_auc'])
        draws.to_csv(out/'primary_bootstrap.csv',index=False)
        loo=[]
        for i,subject in enumerate(bundle['subjects']):
            d,b = np.delete(arrays['si_mset__rank'],i,axis=0),np.delete(arrays['six_lr__rank'],i,axis=0)
            loo.append({'excluded_subject':subject,'deep_auc':comparison_matrix(d).mean(),
                        'baseline_auc':comparison_matrix(b).mean(),'delta_auc':comparison_matrix(d).mean()-comparison_matrix(b).mean()})
        pd.DataFrame(loo).to_csv(out/'leave_one_subject_out.csv',index=False)
        seed_file = path(root,cfg['inputs']['deep_run'])/'seed_predictions.csv'
        seed_rows=[]
        if seed_file.is_file():
            seeds = read_frame(seed_file)
            expected_seeds = set(bundle['deep_config']['training']['replicate_seeds'])
            if set(seeds.seed) != expected_seeds or seeds.duplicated(KEYS+['seed']).any(): raise ValueError('Invalid seed prediction set')
            for seed,frame in seeds.groupby('seed'):
                if set(map(tuple,frame[KEYS].to_numpy())) != set(map(tuple,bundle['deep'][KEYS].to_numpy())):
                    raise ValueError('Seed test windows differ from ensemble')
                check=frame.merge(bundle['deep'][KEYS+['kss','label','state']],on=KEYS,validate='one_to_one',suffixes=('','_deep'))
                if not all(np.array_equal(check[c],check[c+'_deep']) for c in ['kss','label','state']):
                    raise ValueError('Seed labels differ from ensemble')
                probability=frame.probability.to_numpy(float)
                if not np.isfinite(probability).all() or np.any((probability<0)|(probability>1)):
                    raise ValueError('Invalid seed probability')
                for method in ev['calibrations']:
                    values,_ = state_array(aggregate(calibrate(frame,method,cfg['data']['min_calibration_windows'])),bundle['subjects'])
                    summary,_,_ = paired_summary(values,arrays[f'six_lr__{method}'],iterations,ev['seed'],ev['ci_level'],ev['min_delta_auc'])
                    seed_rows.append({'seed':int(seed),'calibration':method,**summary})
        save_json(out/'seed_sensitivity.json',seed_rows)
        result = {'stage':'controls','smoke_test':smoke,'scope':cfg['study_scope'], 'feature_mode':cfg['data']['feature_mode'],
                  'primary':primary,'data_audit':bundle['audit'],
                  'state_predictions_sha256':file_hash(out/'state_predictions.csv'),
                  'contribution_scope':'Complete SI-MSET pipeline vs binary LR with matched test windows/calibration; does not isolate input, capacity, temporal organization or auxiliary supervision',
                  'single_seed_sensitivity_available':bool(seed_rows),
                  'power':'not_run; use power stage on this directory'}
        finish(out,result)
        write_control_report(out,result,metrics,comparisons,loo,seed_rows)
        plot_controls(out,pd.DataFrame(metrics),pd.DataFrame(comparisons))
    except Exception as error:
        save_json(out/'failure.json',{'status':'failed','error':str(error)})
        lock=json.loads((out/'protocol_lock.json').read_text());lock['status']='failed';save_json(out/'protocol_lock.json',lock)
        raise
    return out


def run_power(cfg,root,controls_run=None,smoke=False):
    if controls_run:
        prior = path(root,controls_run)
        previous = json.loads((prior/'result.json').read_text())
        lock=json.loads((prior/'protocol_lock.json').read_text())
        if previous.get('stage') != 'controls' or previous.get('smoke_test') or lock.get('status') != 'complete':
            raise ValueError('Power template requires a completed non-smoke controls run')
        if previous.get('state_predictions_sha256') != file_hash(prior/'state_predictions.csv'):
            raise ValueError('Controls state predictions changed or lack the required fingerprint')
        frame = read_frame(prior/'state_predictions.csv')
        deep = frame[(frame.model=='si_mset') & (frame.calibration=='rank')]
        base = frame[(frame.model=='six_lr') & (frame.calibration=='rank')]
        scope='post_control_conditional_design_sensitivity'
        template_sources={'controls_states':str(prior/'state_predictions.csv'), 'sha256':file_hash(prior/'state_predictions.csv'),
                          'controls_feature_mode':previous['feature_mode']}
    else:
        deep_path=path(root,cfg['inputs']['deep_run'])/'calibration_state_predictions.csv'
        deep=read_frame(deep_path);deep=deep[deep.calibration=='rank']
        base_path=path(root,cfg['inputs']['power_proxy'])
        base=read_frame(base_path);base=base[base.model=='global'].copy()
        base['score']=base.decision_score if 'decision_score' in base else base.probability
        scope='preflight_historical_global_covariance_proxy_not_new_LR_power'
        template_sources={'deep':str(deep_path),'proxy':str(base_path),'deep_sha256':file_hash(deep_path),'proxy_sha256':file_hash(base_path)}
    d,subjects=state_array(deep);b,_=state_array(base,subjects)
    covariance,shrinkage=template_covariance(d,b)
    out=start_run(cfg,root,'power',smoke)
    try:
        save_json(out/'template.json',{'scope':scope,'sources':template_sources,'n_template_subjects':len(subjects),
            'column_order':['baseline_alert','baseline_drowsy','deep_alert','deep_drowsy'],
            'covariance':covariance,'ledoit_wolf_shrinkage':shrinkage,'observed_covariance_raw':np.cov(np.column_stack([b,d]),rowvar=False)})
        pcfg=cfg['power'];results=[]
        scenarios=list(product(pcfg['sample_sizes'],pcfg['baseline_aucs'],pcfg['target_deltas'],pcfg['correlation_scales']))
        if smoke: scenarios=[scenarios[0],(pcfg['sample_sizes'][0],pcfg['baseline_aucs'][0],.05,1.)]
        for index,(n,auc,delta,scale) in enumerate(scenarios):
            entry=simulate_design(covariance,n,auc,delta,min(20,pcfg['simulations']) if smoke else pcfg['simulations'],
                                  min(50,pcfg['bootstrap_iterations']) if smoke else pcfg['bootstrap_iterations'],
                                  pcfg['seed']+index,cfg['evaluation']['ci_level'],cfg['evaluation']['min_delta_auc'],scale)
            results.append(entry)
            print(f'power {index+1}/{len(scenarios)}: n={n}, baseline={auc}, delta={delta}, correlation_scale={scale}',flush=True)
        save_json(out/'scenarios.json',results)
        pd.DataFrame(results).to_csv(out/'scenarios.csv',index=False)
        result={'stage':'power','smoke_test':smoke,'scope':scope,'n_scenarios':len(results),'sources':template_sources,
                'assumptions':['4D Gaussian subject-state score surrogate; not a simulated raw EOG dataset',
                               'Ledoit-Wolf covariance from a small observed cohort, sensitivity scales all off-diagonal correlations',
                               'Target finite-cohort AUCs are imposed analytically including same-person comparisons',
                               'Covariance/targets are held fixed when increasing n; models are not retrained',
                               'Neither exact power for the real data nor proof that a requested sample size suffices',
                               'No automatic change of the locked primary criterion']}
        finish(out,result)
        write_power_report(out,result,results)
        plot_power(out,pd.DataFrame(results))
    except Exception as error:
        save_json(out/'failure.json',{'status':'failed','error':str(error)})
        lock=json.loads((out/'protocol_lock.json').read_text());lock['status']='failed';save_json(out/'protocol_lock.json',lock)
        raise
    return out


def write_control_report(out,result,metrics,comparisons,loo,seeds):
    p=result['primary'];a=result['data_audit']
    lines=['# 同校准探索性主对照','',f'Feature mode: `{result["feature_mode"]}`；smoke test: `{result["smoke_test"]}`。',
           '',f'主要对照：SI-MSET + rank vs six-feature LR + rank；n={p["n_subjects"]}，test windows={a["n_test_windows"]}。',
           f'AUC={p["deep_auc"]:.3f} vs {p["baseline_auc"]:.3f}；ΔAUC={p["delta_auc"]:+.3f}，95% CI[{p["delta_ci"][0]:+.3f},{p["delta_ci"][1]:+.3f}]，宽度={p["delta_ci_width"]:.3f}。',
           f'数值判定：`{p["decision"]}`，仅为探索性协议判定。','',
           f'审计：cached windows={a["n_cached_windows"]}，available features={a["n_available_feature_windows"]}；event-count mismatches={a["event_count_mismatches"]}；unavailable cached feature windows={a["cached_feature_rejections"]}。',
           '', '## 校准与模型','', '| 模型 | 校准 | AUC | 95% CI | 正确同人排序 |','|---|---|---:|---|---:|']
    for m in metrics:lines.append(f'| {m["model"]} | {m["calibration"]} | {m["auc"]:.3f} | [{m["ci_low"]:.3f},{m["ci_high"]:.3f}] | {m["correct_subject_ordering"]}/{m["n_subjects"]} |')
    lines+=['','## 配对差值','','| 基线 | 同校准方法 | ΔAUC | 95% CI | 数值门槛 |','|---|---|---:|---|---|']
    for c in comparisons:lines.append(f'| {c["baseline"]} | {c["calibration"]} | {c["delta_auc"]:+.3f} | [{c["ci_low"]:+.3f},{c["ci_high"]:+.3f}] | {c["numeric_gate_pass"]} |')
    lines+=['','## 稳定性与解释边界','',f'固定预测的逐人剔除ΔAUC范围：[{min(x["delta_auc"] for x in loo):+.3f},{max(x["delta_auc"] for x in loo):+.3f}]。逐人剔除不重训模型。',
            '单seed对照见seed_sensitivity.json；文件缺失时result明确标为不可用，不择优选择seed；所有raw/rank/center复用相同窗口与输出。',
            'rank和center都使用同一测试被试全部未标注窗口分数；均为离线批评价，不能据此声称实时部署。',
            'LR固定C，StandardScaler仅使用训练被试，验证被试不进入拟合；六指标总分由训练标准化后的指标按固定方向组合。',
            '状态聚合沿用既有协议：校准后的窗口score在subject×state下等窗口平均，不另改为等记录平均。',
            'bootstrap保留同人两状态，区间反映固定LOSO拟合后的被试构成变化，不包含模型重训不确定性。','',
            '本对照比较整套方法。SI-MSET的辅助监督、模型容量、输入标准化和LR不同；通过主对照不能单独证明连续输入或时序排列的独立贡献。']
    lines+=['',*['- '+s for s in a['limitations']], '', '![主对照图](figures/control_comparison.png)','',
            '所有数据已被查看，结果不可升级为独立确认性发现。未达到门槛为inconclusive，不等于证明等效或无增量。',
            '功效请在运行前看preflight-power情景分析，再用power --controls-run更新设计敏感性；不得依据结果自动修改判据。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def write_power_report(out,result,rows):
    lines=['# 配对设计敏感性／功效情景分析','',f'Scope: `{result["scope"]}`；smoke test: `{result["smoke_test"]}`。','',
           '区分两个量：positive detection为两侧95%区间下界>0的概率；combined gate还要求点估计ΔAUC≥0.05。δ=0情景用于检查假阳性，不能把两个概率混称统计功效。',
           '', '| n | 基线AUC | 真ΔAUC | 相关缩放 | 正向检出概率 | 组合门槛概率 | 中位CI宽度 |',
           '|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f'| {r["n_subjects"]} | {r["target_baseline_auc"]:.2f} | {r["target_delta_auc"]:.2f} | {r["correlation_scale"]:.2f} | {r["positive_detection_probability"]:.3f} | {r["combined_gate_probability"]:.3f} | {r["median_delta_ci_width"]:.3f} |')
    lines+=['','scenarios.json/CSV保存概率的Monte Carlo Wilson 95%区间、零效应情景的双侧拒绝率与逐情景种子。',
            '真实ΔAUC恰为点估计门槛0.05时，组合门槛概率受点估计截断影响，不能据其较低直接断言统计检出功效低。','',
            '## 假设与适用边界','',*['- '+s for s in result['assumptions']],
            '- preflight使用历史v7 global与SI-MSET作协方差代理，不是尚未训练六指标LR的精确功效；controls之后的更新是事后设计敏感性。',
            '- rank均值实际有界，Gaussian仅为聚合分数的近似模型；小样本协方差也不精确。',
            '- n增加代表新增独立被试，不代表增加窗口；重复记录须按被试聚类。',
            '- 若n=10、δ=0.05的正向检出概率低，结合情景范围考虑扩被试或以效应区间报告；不自动降低门槛。',
            '- smoke输出只验证接口，不能作为功效数值报告。','', '![设计敏感性](figures/power_detection.png)']
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def plot_controls(out,metrics,comparisons):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=out/'figures';directory.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for i,row in enumerate(metrics.itertuples()):
        axes[0].plot([row.ci_low,row.ci_high],[i,i],color='#246591')
        axes[0].scatter([row.auc],[i],color='#246591')
    axes[0].set(yticks=range(len(metrics)),yticklabels=[f'{r.model}/{r.calibration}' for r in metrics.itertuples()],xlim=(0,1.05),xlabel='Subject-state AUC')
    for i,row in enumerate(comparisons.itertuples()):
        axes[1].plot([row.ci_low,row.ci_high],[i,i],color='#7f9c72');axes[1].scatter([row.delta_auc],[i],color='#2d6654')
    axes[1].set(yticks=range(len(comparisons)),yticklabels=[f'{r.baseline}/{r.calibration}' for r in comparisons.itertuples()],xlabel='SI-MSET minus LR AUC')
    axes[1].axvline(0,linestyle='--',color='gray')
    fig.tight_layout();fig.savefig(directory/'control_comparison.png',dpi=180);fig.savefig(directory/'control_comparison.pdf');plt.close(fig)


def plot_power(out,frame):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=out/'figures';directory.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    selected=frame[np.isclose(frame.target_delta_auc,.05)]
    for (auc,scale),group in selected.groupby(['target_baseline_auc','correlation_scale']):
        group=group.sort_values('n_subjects');label=f'base={auc:.2f}, corr scale={scale:.1f}'
        axes[0].plot(group.n_subjects,group.positive_detection_probability,'o-',label=label)
        axes[1].plot(group.n_subjects,group.combined_gate_probability,'o-',label=label)
    for ax,title in zip(axes,['Positive detection: CI lower > 0','Combined gate: delta >= .05 and CI lower > 0']):
        ax.set(xlabel='Independent subjects',ylabel='Simulation probability',ylim=(0,1),title=title)
        ax.axhline(.5,linestyle='--',color='gray');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(directory/'power_detection.png',dpi=180);fig.savefig(directory/'power_detection.pdf');plt.close(fig)
