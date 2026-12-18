"""December feedback: fixed-cohort controls and explicitly conditional inference."""
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

from dual_factor.run_manifest import create_run, file_hash, save_json
from .data import load_inputs, read_frame, KEYS
from .models import fit_controls, calibrate, aggregate
from .statistics import (state_array, comparison_matrix, paired_summary,
                         template_covariance, simulate_design)


def holm_adjust(pvalues):
    p = np.asarray(pvalues, float)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Finite p-values in [0,1] required')
    order = np.argsort(p, kind='stable')
    adjusted = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    result = np.empty_like(p); result[order] = adjusted
    return result


def exact_method_swap(deep, baseline):
    """Whole-person method exchange under a sharp exchangeability null, one-sided."""
    deep, baseline = np.asarray(deep), np.asarray(baseline)
    if deep.shape != baseline.shape or deep.ndim != 2 or deep.shape[1] != 2 or not 3 <= len(deep) <= 16:
        raise ValueError('Exact method swaps require 3..16 paired subjects')
    if not np.isfinite(deep).all() or not np.isfinite(baseline).all():
        raise ValueError('Finite scores required')
    point = comparison_matrix(deep).mean()-comparison_matrix(baseline).mean()
    draws = []
    for mask in product([False, True], repeat=len(deep)):
        mask = np.asarray(mask)[:, None]
        a, b = np.where(mask, baseline, deep), np.where(mask, deep, baseline)
        draws.append(float(comparison_matrix(a).mean()-comparison_matrix(b).mean()))
    draws = np.asarray(draws)
    return float(np.mean(draws >= point-1e-12)), draws


def start(cfg, root, stage):
    out = create_run(root/cfg['output_root']/stage)
    save_json(out/'protocol_lock.json', {'config': cfg, 'stage': stage,
        'status': 'running', 'historical_preregistration': False,
        'scope': 'exploratory; conditional on frozen fitted LOSO predictions',
        'sources': {str(p.relative_to(root)): file_hash(p) for folder in ['src/eog_controls', 'src/dual_factor']
                    for p in sorted((root/folder).rglob('*.py'))}})
    return out


def finish(out, result):
    save_json(out/'result.json', result)
    lock = json.loads((out/'protocol_lock.json').read_text()); lock['status'] = 'complete'
    save_json(out/'protocol_lock.json', lock)


def run_controls(cfg, root):
    root = Path(root); followup = root/cfg['followup_run']
    lock = json.loads((followup/'protocol_lock.json').read_text())
    status = json.loads((followup/'training_status.json').read_text())
    if status['status'] != 'complete' or status['smoke_test'] or lock['smoke_test']:
        raise ValueError('Completed non-smoke followup required')
    bundle = load_inputs(lock['controls_config'], root)
    predictions = read_frame(followup/'window_predictions.csv')
    from .followup import assert_predictions
    for name in ['full', 'six_mlp', 'pointwise']:
        assert_predictions(predictions[predictions.model.eq(name)], bundle['deep'])
    # Use the newly trained zero-noise full, never the older v1.2 full.
    bundle['deep'] = predictions[predictions.model.eq('full')].drop(columns='model').copy()
    out = start(cfg, root, 'controls')
    lr, folds = fit_controls(bundle, lock['controls_config']['models'])
    lr.to_csv(out/'lr_window_predictions.csv', index=False)
    save_json(out/'lr_folds.json', folds)
    predictions = pd.concat([predictions, lr], ignore_index=True)
    states, metrics, arrays = [], [], {}
    for (name,), windows in predictions.groupby(['model']):
        for method in ['raw', 'rank', 'center']:
            table = aggregate(calibrate(windows, method)).assign(model=name, calibration=method)
            values, _ = state_array(table, bundle['subjects'])
            arrays[(name, method)] = values; states.append(table)
            # Independent sklearn readback of the custom subject-state AUC.
            auc = roc_auc_score(np.tile([0, 1], len(values)), values.ravel())
            if not np.isclose(auc, comparison_matrix(values).mean()):
                raise ValueError('Independent AUC calculation disagrees')
            threshold = 0.5 if method == 'rank' else 0.0
            metrics.append({'model': name, 'calibration': method, 'auc': auc,
                'balanced_accuracy_fixed_threshold': balanced_accuracy_score(np.tile([0, 1], len(values)), values.ravel() >= threshold),
                'fixed_threshold': threshold, 'correct_subject_orderings': int((values[:, 1] > values[:, 0]).sum())})
    pd.concat(states).to_csv(out/'state_predictions.csv', index=False)
    predictions.to_csv(out/'window_predictions.csv', index=False)
    pd.DataFrame(metrics).to_csv(out/'metrics.csv', index=False)
    contrasts = []
    for name in ['six_mlp', 'pointwise', 'six_lr', 'global_lr']:
        for method in ['raw', 'rank', 'center']:
            result, draws, counts = paired_summary(arrays[('full', method)], arrays[(name, method)],
                                                   cfg['bootstrap_iterations'], cfg['seed'])
            result.update(baseline=name, calibration=method)
            if method == 'rank':
                p, swaps = exact_method_swap(arrays[('full', method)], arrays[(name, method)])
                result.update(p_one_sided_exact_method_swap=p, method_swap_count=len(swaps))
                pd.DataFrame({'delta': swaps}).to_csv(out/f'method_swaps_{name}.csv', index=False)
            draws.to_csv(out/f'bootstrap_full_vs_{name}_{method}.csv', index=False)
            contrasts.append(result)
    primary = [r for r in contrasts if r['calibration'] == 'rank' and r['baseline'] in ['six_mlp', 'pointwise']]
    for r, p in zip(primary, holm_adjust([r['p_one_sided_exact_method_swap'] for r in primary])):
        r['p_holm_original_two_comparisons'] = float(p)
    extended = [r for r in contrasts if r['calibration'] == 'rank' and r['baseline'] in ['six_mlp', 'pointwise', 'six_lr']]
    for r, p in zip(extended, holm_adjust([r['p_one_sided_exact_method_swap'] for r in extended])):
        r['p_holm_extended_three_comparisons'] = float(p)
    save_json(out/'contrasts.json', contrasts)
    pd.DataFrame(contrasts).to_csv(out/'contrasts.csv', index=False)
    np.save(out/'bootstrap_person_counts.npy', counts)
    # Quantify record-level label distribution; windows are not independent labels.
    records = bundle['metadata'].drop_duplicates(['subject', 'test'])
    records[['subject', 'test', 'kss', 'label', 'state']].to_csv(out/'labels_by_record.csv', index=False)
    save_json(out/'data_audit.json', {**bundle['audit'], 'test_windows': len(bundle['deep']),
        'test_windows_by_subject_state': bundle['deep'].groupby(['subject', 'state']).size().reset_index(name='n').to_dict('records'),
        'kss_record_distribution': records.kss.value_counts().sort_index().to_dict(),
        'label_reliability': 'Cannot estimate self-report reliability from one KSS value per record',
        'supervision': 'Same binary labels/cohort; LR has no ordinal/pair/adversarial auxiliary losses or matched capacity'})
    source_files = [followup/'window_predictions.csv', followup/'protocol_lock.json',
                    root/lock['controls_config']['inputs']['feature_matrix'], root/lock['controls_config']['inputs']['feature_manifest']]
    save_json(out/'input_fingerprints.json', {str(p.relative_to(root)): file_hash(p) for p in source_files})
    finish(out, {'stage': 'controls', 'n_subjects': len(bundle['subjects']), 'n_test_windows': len(bundle['deep']),
        'followup_run': cfg['followup_run'], 'primary_family': ['full_vs_six_mlp', 'full_vs_pointwise'],
        'extended_family_sensitivity': ['full_vs_six_mlp', 'full_vs_pointwise', 'full_vs_six_lr'],
        'p_value_assumption': 'Whole-person paired method exchangeability under sharp null; not generic equal-AUC null; LOSO folds share training subjects',
        'holm_scope': 'Retrospective exploratory correction; no adjusted/simultaneous bootstrap CI claim',
        'state_predictions_sha256': file_hash(out/'state_predictions.csv')})
    plot_controls(out, metrics, contrasts)
    return out


def plot_controls(out, metrics, contrasts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    states = read_frame(out/'state_predictions.csv')
    names = ['full', 'six_mlp', 'pointwise', 'six_lr']
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, name in enumerate(names):
        values, _ = state_array(states[(states.model == name) & (states.calibration == 'rank')])
        r, _, _ = paired_summary(values, values, 2000, 2026121801)
        low, high = r['deep_ci']; auc = r['deep_auc']
        axes[0].plot([low, high], [i, i], color='#21618c'); axes[0].scatter([auc], [i], color='#21618c')
    for i, name in enumerate(names[1:]):
        r = next(r for r in contrasts if r['baseline'] == name and r['calibration'] == 'rank')
        axes[1].plot(r['delta_ci'], [i, i], color='#21618c'); axes[1].scatter([r['delta_auc']], [i], color='#21618c')
    axes[0].set(yticks=range(4), yticklabels=names, xlim=(0, 1.02), xlabel='Rank subject-state AUC (95% cluster CI)')
    axes[1].set(yticks=range(3), yticklabels=[f'full - {n}' for n in names[1:]], xlabel='Paired AUC difference (95% cluster CI)')
    axes[1].axvline(0, color='gray', linestyle='--'); axes[1].axvline(.05, color='gray', linestyle=':')
    for ax in axes: ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(out/'main_comparison.png', dpi=180); fig.savefig(out/'main_comparison.pdf'); plt.close(fig)


def run_power(cfg, root, controls):
    root = Path(root); controls = Path(controls)
    if not controls.is_absolute(): controls = root/controls
    result = json.loads((controls/'result.json').read_text())
    lock = json.loads((controls/'protocol_lock.json').read_text())
    if lock['status'] != 'complete' or result['state_predictions_sha256'] != file_hash(controls/'state_predictions.csv'):
        raise ValueError('Unmodified completed controls required')
    states = read_frame(controls/'state_predictions.csv'); states = states[states.calibration == 'rank']
    deep, subjects = state_array(states[states.model == 'full'])
    out = start(cfg, root, 'power'); rows, templates = [], {}
    pcfg = cfg['power']
    for baseline in ['six_mlp', 'pointwise', 'six_lr']:
        base, _ = state_array(states[states.model == baseline], subjects)
        cov, shrinkage = template_covariance(deep, base)
        auc = float(comparison_matrix(base).mean())
        templates[baseline] = {'covariance': cov, 'shrinkage': shrinkage, 'observed_baseline_auc': auc,
                               'target_baseline_auc': auc, 'n_template_subjects': len(subjects)}
        for n, delta, scale in product(pcfg['sample_sizes'], pcfg['target_deltas'], pcfg['correlation_scales']):
            if not .01 < auc + delta < .99:
                raise ValueError('Target AUC outside Gaussian sensitivity range')
            row = simulate_design(cov, n, auc, delta, pcfg['simulations'], pcfg['bootstrap_iterations'],
                                  cfg['seed']+100+len(rows), correlation_scale=scale)
            row['baseline'] = baseline; rows.append(row)
            print(f'power {len(rows)}: {baseline}, n={n}, delta={delta}, corr={scale}', flush=True)
            pd.DataFrame(rows).to_csv(out/'scenarios.csv', index=False)
    save_json(out/'templates.json', templates); save_json(out/'scenarios.json', rows)
    finish(out, {'stage': 'power', 'n_scenarios': len(rows), 'controls_run': str(controls.relative_to(root)),
        'state_predictions_sha256': file_hash(controls/'state_predictions.csv'),
        'scope': 'Conditional Gaussian score-surrogate design sensitivity, not real-pipeline power',
        'assumptions': ['Covariance estimated from 10 previously viewed subjects, with Ledoit-Wolf shrinkage',
                        'Method-wise rank scores are bounded; Gaussian surrogate relaxes bounds',
                        'Targets imposed analytically with within-person diagonal AUC pairs included',
                        'Increasing n means independent new subjects under unchanged covariance, no retraining',
                        'Detection=95% CI lower bound >0; gate additionally requires point delta>=.05',
                        'No Holm-adjusted family power; conditional individual comparison only',
                        'delta=0 evaluates false-positive sensitivity; positive MC interval is not subject uncertainty']})
    return out
