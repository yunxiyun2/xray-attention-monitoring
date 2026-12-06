"""Re-extract six indicators from the EDFs referenced by the EOG cache."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import yaml

from dual_factor.run_manifest import file_hash, save_json, create_run
from .data import path, read_frame, KEYS, FEATURES


def prepare_features(config, root, drozy_root):
    # Raw dependency is imported only in this stage.
    from dual_factor.data.drozy_loader import load_all_records
    from dual_factor.data.preprocess import preprocess_eog
    from dual_factor.features.event_detection import detect_events_ivt
    from dual_factor.features.indicators import compute_all_indicators
    root, raw = Path(root), Path(drozy_root)
    run = path(root, config['inputs']['deep_run'])
    deep_cfg = yaml.safe_load((run/'config_used.yaml').read_text())
    data_cfg = deep_cfg['data']
    meta_path = path(root, config['inputs']['metadata'])
    cache_path = path(root, config['inputs']['cache_manifest'])
    meta, cache = read_frame(meta_path), json.loads(cache_path.read_text())
    if file_hash(meta_path) != cache['metadata_sha256']: raise ValueError('Metadata hash mismatch')
    if not raw.is_dir(): raise FileNotFoundError(f'Raw DROZY root missing: {raw}')
    if file_hash(raw/data_cfg['kss_file']) != cache['kss_sha256']: raise ValueError('Raw KSS hash differs from cache')
    for relative, expected in cache['source_files'].items():
        if not (raw/relative).is_file() or file_hash(raw/relative) != expected:
            raise ValueError(f'Raw EDF missing or changed: {relative}')
    records = load_all_records(raw, subjects=data_cfg['subjects'], exclude_tests=data_cfg['exclude_tests'],
                               channels=data_cfg['channels'], kss_file=data_cfg['kss_file'])
    if {(r.subject,r.test) for r in records} != set(map(tuple, meta[['subject','test']].drop_duplicates().to_numpy())):
        raise ValueError('Raw record set differs from cached metadata')
    out = create_run(path(root, config['output']['root'])/'features')
    rows = []
    try:
        for record in records:
            pp = data_cfg['preprocess']
            h,v = preprocess_eog(record.eog_h, record.eog_v, record.sampling_rate,
                                lowcut=pp['highpass'], highcut=pp['lowpass'], filter_order=pp['filter_order'],
                                hampel_window=pp['hampel_window'], hampel_threshold=pp['hampel_threshold'])
            person = meta[(meta.subject == record.subject) & (meta.test == record.test)]
            window = int(data_cfg['window_sec']*record.sampling_rate)
            stride = int(data_cfg['stride_sec']*record.sampling_rate)
            for item in person.itertuples():
                start = item.window_idx*stride
                if item.kss != record.kss or start+window > len(h): raise ValueError('Raw/cache label or duration differs')
                events = detect_events_ivt(h[start:start+window], v[start:start+window], record.sampling_rate,
                                           **data_cfg['event_detection'])
                if len(events.fixations) != item.n_fixations or len(events.saccades) != item.n_saccades:
                    raise ValueError(f'Event counts changed: {record.subject}-{record.test}, window {item.window_idx}; recover matching extraction version before comparing')
                values = compute_all_indicators(events, data_cfg['window_sec'], config['data']['grid_bins'])
                if not np.isfinite([values[k] for k in FEATURES]).all(): raise ValueError('Nonfinite rebuilt features')
                rows.append({'subject': record.subject, 'test': record.test, 'window_idx': item.window_idx,
                             'kss': record.kss, 'valid': True, 'start_sec': item.start_sec, 'end_sec': item.end_sec,
                             **values, 'n_saccades_feature': len(events.saccades),
                             'n_fixations_feature': len(events.fixations),
                             'velocity_threshold_used': events.velocity_threshold_used})
            print(f'features {record.subject}-{record.test}: {len(person)} retained windows', flush=True)
        frame = pd.DataFrame(rows).sort_values(KEYS)
        if len(frame) != len(meta) or frame.duplicated(KEYS).any(): raise ValueError('Incomplete rebuilt window set')
        filename = out/'indicator_matrix.csv'
        frame.to_csv(filename, index=False)
        save_json(out/'manifest.json', {'stage': 'features', 'status': 'complete', 'scope': 'matched_exploratory',
            'event_counts_match': True, 'n_windows': len(frame), 'grid_bins': config['data']['grid_bins'],
            'metadata_sha256': file_hash(meta_path), 'cache_manifest_sha256': file_hash(cache_path),
            'deep_config_sha256': file_hash(run/'config_used.yaml'), 'feature_matrix_sha256': file_hash(filename),
            'source_files': cache['source_files'], 'data_config': data_cfg,
            'code_sha256': {str(p.relative_to(root)): file_hash(p) for p in
                 [root/'src/dual_factor/data/preprocess.py', root/'src/dual_factor/features/event_detection.py',
                  root/'src/dual_factor/features/indicators.py', Path(__file__)]},
            'limitation': 'Historical cache has no preprocessing-only code hash; matching raw hashes/config/event counts do not prove all historical signal values are identical'})
    except Exception as error:
        save_json(out/'failure.json', {'status': 'failed', 'error': str(error), 'n_completed_windows': len(rows)})
        raise
    return out
