"""Input, fold and feature-provenance checks for matched fixed-output controls."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import yaml

from dual_factor.run_manifest import file_hash

FEATURES = ['FD', 'PSV', 'SA', 'FN', 'SE', 'GTE']
KEYS = ['subject', 'test', 'window_idx']


def path(root, value):
    p = Path(value)
    return p if p.is_absolute() else Path(root)/p


def read_frame(filename):
    frame = pd.read_csv(filename, dtype={'subject': str, 'test': str, 'heldout_subject': str, 'validation_subject': str})
    for name in ['subject', 'test']:
        if name in frame and (frame[name].isna().any() or (frame[name].str.strip() == '').any()):
            raise ValueError(f'Missing {name} in {filename}')
    return frame


def require(frame, columns, name):
    if not set(columns).issubset(frame):
        raise ValueError(f'{name}: missing {sorted(set(columns)-set(frame))}')


def validate_keys(frame, name):
    require(frame, KEYS, name)
    idx = pd.to_numeric(frame.window_idx, errors='raise').to_numpy(float)
    if not np.isfinite(idx).all() or np.any(idx < 0) or not np.equal(idx, np.floor(idx)).all():
        raise ValueError(f'{name}: invalid window index')
    if frame.duplicated(KEYS).any(): raise ValueError(f'{name}: duplicate window key')


def label_kss(kss, data_config):
    v = np.asarray(kss, float)
    if not np.isfinite(v).all() or not np.equal(v, np.floor(v)).all() or np.any((v < 1) | (v > 9)):
        raise ValueError('KSS must be finite integer values in [1,9]')
    return np.where(v <= data_config['alert_max'], 0, np.where(v >= data_config['drowsy_min'], 1, -1))


def load_inputs(config, root):
    cfg = config['inputs']
    run = path(root, cfg['deep_run'])
    deep_cfg = yaml.safe_load((run/'config_used.yaml').read_text())
    deep = read_frame(run/'window_predictions.csv')
    folds = read_frame(run/'folds.csv')
    meta = read_frame(path(root, cfg['metadata']))
    features = read_frame(path(root, cfg['feature_matrix']))
    cache = json.loads(path(root, cfg['cache_manifest']).read_text())
    for frame, name in [(deep, 'deep'), (meta, 'metadata'), (features, 'features')]: validate_keys(frame, name)
    require(meta, ['kss', 'label', 'state', 'start_sec', 'end_sec', 'n_fixations', 'n_saccades'], 'metadata')
    require(deep, ['kss', 'label', 'state', 'probability', 'n_seeds'], 'deep')
    require(features, ['kss', 'valid', *FEATURES], 'features')
    require(folds, ['fold', 'heldout_subject', 'validation_subject', 'train_subjects', 'status'], 'folds')
    data_cfg = deep_cfg['data']
    if data_cfg['alert_max'] >= data_cfg['drowsy_min']: raise ValueError('Invalid KSS thresholds')
    for frame, name in [(meta, 'metadata'), (deep, 'deep')]:
        labels = label_kss(frame.kss, data_cfg)
        if not np.array_equal(labels, frame.label.to_numpy()): raise ValueError(f'{name}: label/KSS mismatch')
        expected_state = np.where(labels == 0, 'alert', np.where(labels == 1, 'drowsy', 'intermediate'))
        if not np.array_equal(expected_state, frame.state.to_numpy()): raise ValueError(f'{name}: state mismatch')
        if frame.groupby(['subject', 'test']).kss.nunique().max() != 1: raise ValueError(f'{name}: KSS changes within record')
    if 'metadata_sha256' not in cache or cache['metadata_sha256'] != file_hash(path(root, cfg['metadata'])):
        raise ValueError('Metadata hash differs from cache manifest')
    if not pd.api.types.is_bool_dtype(features.valid) or features.valid.isna().any():
        raise ValueError('Features valid must be nonmissing boolean')
    step = data_cfg['window_sec']/data_cfg['stride_sec']
    if step < 1 or not np.isclose(step, round(step)): raise ValueError('Invalid nonoverlap phase ratio')
    step = int(round(step))
    if not 0 <= data_cfg['primary_phase'] < step: raise ValueError('Invalid primary phase')
    if not np.allclose(meta.start_sec, meta.window_idx*data_cfg['stride_sec']) or not np.allclose(meta.end_sec-meta.start_sec, data_cfg['window_sec']):
        raise ValueError('Metadata timestamps disagree with window configuration')
    subjects = sorted(deep.subject.unique())
    if len(subjects) < 3 or folds.heldout_subject.duplicated().any() or folds.fold.duplicated().any() or set(folds.heldout_subject) != set(subjects):
        raise ValueError('Every test subject requires exactly one stored fold')
    for row in folds.itertuples():
        train = str(row.train_subjects).split('|')
        if row.status != 'ok' or len(train) != len(set(train)) or row.heldout_subject in train or row.validation_subject in train or row.validation_subject == row.heldout_subject:
            raise ValueError('Invalid or leaking stored train/validation/test fold')
        if not set(train+[row.validation_subject, row.heldout_subject]).issubset(subjects):
            raise ValueError('Fold subject outside fixed paired cohort')
        if set(train+[row.validation_subject, row.heldout_subject]) != set(subjects):
            raise ValueError('Fold does not partition the complete paired cohort')
    expected = meta[meta.subject.isin(subjects) & (meta.label >= 0) & (meta.window_idx % step == data_cfg['primary_phase'])]
    keyset = lambda f: set(map(tuple, f[KEYS].to_numpy()))
    if keyset(expected) != keyset(deep): raise ValueError('Deep predictions are not the exact fixed eligible test window set')
    joined_deep = deep.merge(meta[KEYS+['kss', 'label', 'state']], on=KEYS, validate='one_to_one', suffixes=('', '_meta'))
    if not all(np.array_equal(joined_deep[c], joined_deep[c+'_meta']) for c in ['kss', 'label', 'state']):
        raise ValueError('Deep labels differ from cached metadata')
    probabilities = deep.probability.to_numpy(float)
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError('Invalid deep probabilities')
    expected_seeds = len(deep_cfg['training']['replicate_seeds'])
    if not np.equal(deep.n_seeds, expected_seeds).all(): raise ValueError('Incomplete seed ensemble')
    for column in FEATURES: features[column] = pd.to_numeric(features[column], errors='raise')
    if 'start_sec' in features or 'end_sec' in features:
        require(features, ['start_sec', 'end_sec'], 'feature timestamps')
        if not np.allclose(features.start_sec, features.window_idx*data_cfg['stride_sec']) or not np.allclose(features.end_sec-features.start_sec, data_cfg['window_sec']):
            raise ValueError('Feature timestamps disagree with cached window grid')
    joined = meta.merge(features[KEYS+['kss', 'valid', *FEATURES]], on=KEYS, how='left', validate='one_to_one', suffixes=('', '_feature'), indicator=True)
    feature_available = joined['_merge'].eq('both') & joined.valid.eq(True) & np.isfinite(joined[FEATURES].to_numpy(float)).all(axis=1)
    present = joined['_merge'].eq('both')
    if not np.array_equal(joined.loc[present, 'kss'], joined.loc[present, 'kss_feature']):
        raise ValueError('Feature KSS disagrees with metadata')
    joined['feature_available'] = feature_available
    count_diff = (joined.FN*data_cfg['window_sec']-joined.n_fixations).abs()
    selected = deep[KEYS].merge(joined[KEYS+['feature_available']], on=KEYS, validate='one_to_one')
    if not selected.feature_available.all(): raise ValueError('Primary test features missing or invalid; no silent test intersection permitted')
    mode = config['data']['feature_mode']
    provenance = None
    if mode == 'matched_exploratory':
        if not cfg['feature_manifest']: raise ValueError('Matched mode requires extraction manifest')
        provenance = json.loads(path(root, cfg['feature_manifest']).read_text())
        anchors = {'metadata_sha256': file_hash(path(root, cfg['metadata'])),
                   'cache_manifest_sha256': file_hash(path(root, cfg['cache_manifest'])),
                   'deep_config_sha256': file_hash(run/'config_used.yaml'),
                   'feature_matrix_sha256': file_hash(path(root, cfg['feature_matrix']))}
        if any(provenance.get(k) != v for k,v in anchors.items()) or provenance.get('event_counts_match') is not True:
            raise ValueError('Matched feature manifest does not verify required extraction anchors')
        if not feature_available.all() or np.any(count_diff > 1e-8):
            raise ValueError('Matched extraction differs from cache window/event counts')
        if 'n_saccades_feature' not in features:
            raise ValueError('Matched extraction must save saccade counts')
        saccades = meta[KEYS+['n_saccades']].merge(features[KEYS+['n_saccades_feature']], on=KEYS, validate='one_to_one')
        if not np.array_equal(saccades.n_saccades, saccades.n_saccades_feature):
            raise ValueError('Matched saccade counts differ')
    audit = {'feature_mode': mode, 'n_cached_windows': len(meta), 'n_test_windows': len(deep),
             'n_subjects': len(subjects), 'n_available_feature_windows': int(feature_available.sum()),
             'cached_feature_rejections': int((~feature_available).sum()),
             'event_count_mismatches': int((count_diff > 1e-8).sum()),
             'event_count_integer_max_error': float(abs(joined.loc[feature_available, 'FN']*data_cfg['window_sec']-np.rint(joined.loc[feature_available, 'FN']*data_cfg['window_sec'])).max()),
             'all_test_features_present': True, 'windows_tensor_required': False,
             'all_data_already_observed': True, 'feature_provenance': provenance,
             'limitations': ['Fixed-prediction exploratory analysis, not independent confirmation',
                            'SI-MSET has ordinal/pair/adversarial objectives; LR is binary-only',
                            'EOG record-wise normalization and LR feature scaling differ; comparison is of complete methods']}
    if mode == 'legacy_diagnostic': audit['limitations'].append('Legacy event extraction differs; differences cannot be isolated to model or input representation')
    return {'deep': deep, 'folds': folds, 'metadata': meta, 'joined': joined,
            'deep_config': deep_cfg, 'cache_manifest': cache, 'audit': audit, 'subjects': subjects}
