"""Fixed-evaluation, disjoint-reference calibration stress tests (no training)."""
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from dual_factor.run_manifest import file_hash, save_json
from .data import KEYS, read_frame, validate_keys
from .models import calibrate, aggregate
from .statistics import comparison_matrix, state_array


def reference_scores(reference, values, method):
    """Only scores enter calibration; labels never enter this function."""
    reference, values = np.asarray(reference, float), np.asarray(values, float)
    if not len(reference) or not np.isfinite(reference).all() or not np.isfinite(values).all():
        raise ValueError('Finite nonempty reference scores required')
    if method == 'center':
        return values-np.median(reference)
    if method == 'raw':
        return values.copy()
    if method == 'rank':
        ref = np.sort(reference)
        return (np.searchsorted(ref, values, side='left')+np.searchsorted(ref, values, side='right'))/(2*len(ref))
    raise ValueError('Unknown calibration method')


def split_reference(frame):
    """Every second nonoverlapping window per recording is fixed evaluation."""
    frame = frame.sort_values(KEYS).copy()
    ordinal = frame.groupby(['subject', 'test']).cumcount()
    evaluation = frame.loc[ordinal % 2 == 0].copy()
    reference = frame.loc[ordinal % 2 == 1].copy()
    for part in (evaluation, reference):
        if set(part.subject) != set(frame.subject) or not part.groupby('subject').label.nunique().eq(2).all():
            raise ValueError('Disjoint split must retain both states of every subject')
    if set(map(tuple, evaluation[KEYS].to_numpy())) & set(map(tuple, reference[KEYS].to_numpy())):
        raise ValueError('Calibration/evaluation overlap')
    return evaluation, reference


def choose_reference(reference, size, fraction, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    for subject, group in reference.groupby('subject', sort=True):
        if size is None:
            chosen.append(group)
        elif fraction is None:
            if len(group) < size:
                raise ValueError(f'Subject {subject}: {len(group)} available reference windows < {size}')
            chosen.append(group.iloc[rng.choice(len(group), size, replace=False)])
        else:
            n_drowsy = int(np.floor(size*fraction+.5))
            for label, count in ((0, size-n_drowsy), (1, n_drowsy)):
                pool = group[group.label == label]
                if len(pool) < count:
                    raise ValueError(f'Subject {subject}, label {label}: {len(pool)} reference windows < {count}')
                chosen.append(pool.iloc[rng.choice(len(pool), count, replace=False)])
    return pd.concat(chosen, ignore_index=True)


def run_sensitivity(filename, config, root, output_root=None, smoke=False):
    if config.get('protocol') != 'eog-followup-2026-12-06' or config['calibration']['evaluation_every'] != 2:
        raise ValueError('Unexpected calibration protocol')
    if config['calibration']['repeats'] < 1 or any(n < 2 for n in config['calibration']['sizes']):
        raise ValueError('Invalid calibration sample sizes')
    if any(not 0 < f < 1 for f in config['calibration']['drowsy_fractions']):
        raise ValueError('Invalid calibration proportions')
    filename = Path(filename)
    predictions = read_frame(filename)
    if 'model' not in predictions:
        predictions['model'] = 'historical_si_mset'
    if predictions.empty or not np.isfinite(predictions.probability).all() or not predictions.probability.between(0, 1).all():
        raise ValueError('Invalid window probabilities')
    if not predictions.label.isin([0, 1]).all():
        raise ValueError('Calibration study expects binary evaluation states')
    if not np.array_equal(np.where(predictions.label == 0, 'alert', 'drowsy'), predictions.state):
        raise ValueError('Labels and states disagree')
    first = None
    for name, table in predictions.groupby('model'):
        validate_keys(table, name)
        if first is None:
            first = table[KEYS+['label', 'state', 'kss']].sort_values(KEYS).reset_index(drop=True)
        elif not first.equals(table[KEYS+['label', 'state', 'kss']].sort_values(KEYS).reset_index(drop=True)):
            raise ValueError('Models must use identical windows and labels')
    # Check the input really uses the historical nonoverlap phase (30s / 10s).
    # This experiment is intentionally tied to the frozen v1.2 protocol.
    if not predictions.window_idx.mod(3).eq(0).all():
        raise ValueError('Expected fixed v1.2 nonoverlap phase-zero windows')
    evaluation, pool = split_reference(first)
    if evaluation.subject.nunique() < 3:
        raise ValueError('At least three complete subjects required')
    out = Path(output_root or config['output_root'])
    if not out.is_absolute(): out = Path(root)/out
    out = out/'calibration'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8])
    out.mkdir(parents=True)
    save_json(out/'protocol_lock.json', {'config': config, 'input_sha256': file_hash(filename),
              'source_sha256': file_hash(Path(__file__)), 'smoke_test': smoke,
              'scope': 'offline calibration sampling sensitivity; labels only construct composition stress tests',
              'rank_reference_rule': 'mid-ECDF; full batch baseline uses historical pandas percent rank'})
    reference_rows, states, rows, skips = [], [], [], []
    conditions = [('full_batch', None, None), ('disjoint_all', None, None)]
    for n in config['calibration']['sizes']:
        conditions.append((f'natural_n{n}', n, None))
        conditions += [(f'n{n}_drowsy{f:g}', n, f) for f in config['calibration']['drowsy_fractions']]
    repeat_count = 2 if smoke else config['calibration']['repeats']
    try:
        for condition, size, fraction in conditions:
            for repeat in range(1 if size is None else repeat_count):
                seed = config['calibration']['seed']+repeat
                try:
                    selected = first if condition == 'full_batch' else choose_reference(pool, size, fraction, seed)
                except ValueError as error:
                    skips.append({'condition': condition, 'repeat': repeat, 'reason': str(error), 'status': 'not_estimable'})
                    continue
                reference_rows.append(selected[KEYS].assign(condition=condition, repeat=repeat))
                for name, table in predictions.groupby('model', sort=True):
                    table = table.copy()
                    table['logit'] = np.log(np.clip(table.probability, 1e-8, 1-1e-8)/np.clip(1-table.probability, 1e-8, 1-1e-8))
                    ev = evaluation[KEYS].merge(table, on=KEYS, validate='one_to_one')
                    ref = selected[KEYS].merge(table, on=KEYS, validate='one_to_one')
                    for method in ('raw', 'rank', 'center'):
                        if condition == 'full_batch':
                            scored = evaluation[KEYS].merge(calibrate(table, method), on=KEYS, validate='one_to_one')
                        else:
                            scored = ev.copy()
                            scored['score'] = np.nan
                            for subject, group in ev.groupby('subject'):
                                scored.loc[group.index, 'score'] = reference_scores(ref[ref.subject == subject].logit, group.logit, method)
                        s = aggregate(scored).assign(model=name, calibration=method, condition=condition, repeat=repeat)
                        values, _ = state_array(s)
                        states.append(s)
                        rows.append({'model': name, 'calibration': method, 'condition': condition, 'repeat': repeat,
                                     'auc': float(comparison_matrix(values).mean()), 'n_subjects': len(values),
                                     'n_evaluation_windows': len(ev), 'n_reference_windows': len(ref)})
        metrics = pd.DataFrame(rows)
        baseline = metrics[metrics.condition == 'full_batch'][['model', 'calibration', 'auc']].rename(columns={'auc': 'full_batch_auc'})
        metrics = metrics.merge(baseline, on=['model', 'calibration'], validate='many_to_one')
        metrics['delta_vs_full_same_evaluation'] = metrics.auc-metrics.full_batch_auc
        metrics.to_csv(out/'metrics.csv', index=False)
        summary = metrics.groupby(['model', 'calibration', 'condition']).agg(
            repeats=('auc', 'size'), auc_median=('auc', 'median'), auc_p05=('auc', lambda x: x.quantile(.05)),
            auc_p95=('auc', lambda x: x.quantile(.95)), delta_median=('delta_vs_full_same_evaluation', 'median')).reset_index()
        summary.to_csv(out/'summary.csv', index=False)
        pd.concat(states).to_csv(out/'state_predictions.csv', index=False)
        pd.concat(reference_rows).to_csv(out/'reference_assignments.csv', index=False)
        evaluation[KEYS].to_csv(out/'evaluation_windows.csv', index=False)
        save_json(out/'not_estimable.json', skips)
        save_json(out/'result.json', {'status': 'complete', 'smoke_test': smoke, 'n_not_estimable': len(skips),
                  'warning': 'Repeat quantiles are sampling sensitivity ranges, not subject-population confidence intervals',
                  'causal_or_realtime_validation': False})
        (out/'report.md').write_text('# 校准范围与状态比例敏感性\n\n固定同一评价窗口集合；全批和分离参考均在此集合评价。\n'
            '指标见 summary.csv，抽样范围不是置信区间。无法覆盖所有被试的条件记为 not_estimable，不删除困难被试。\n'
            '原始EOG仍经过整段归一化及非因果预处理；参考集分离不能证明在线实时可用。\n')
        return out
    except BaseException as error:
        save_json(out/'result.json', {'status': 'failed', 'reason': str(error), 'smoke_test': smoke})
        raise
