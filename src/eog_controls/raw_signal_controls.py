"""Shadow-label controls injected before the production EOG preprocessing chain."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pandas as pd

from dual_factor.run_manifest import create_run, save_json
from dual_factor.features.event_detection import detect_events_ivt
from eog_si_mset.data import _record_features, file_sha256
from .data import KEYS, read_frame


def reverse_blocks(values, block_size):
    values = np.asarray(values)
    if block_size < 1: raise ValueError('Positive block size required')
    result = values.copy()
    for start in range(0, len(values), block_size):
        result[start:start+block_size] = values[start:start+block_size][::-1]
    return result


def inject_raw(record, case, label, cfg, data_cfg):
    """Synthetic target is independent of source KSS; never mutate raw record arrays."""
    if case not in ['null', 'distribution', 'temporal'] or label not in [0, 1]:
        raise ValueError('Unknown injection case/label')
    h, v = record.eog_h.copy(), record.eog_v.copy()
    block = int(round(data_cfg['window_sec']*record.sampling_rate))
    time = (np.arange(len(h)) % block)/record.sampling_rate
    def scale(x):
        mad = 1.4826*np.median(abs(x-np.median(x)))
        if not np.isfinite(mad) or mad <= 1e-12: raise ValueError('Degenerate raw-record MAD')
        return cfg['amplitude_mad']*mad
    if case == 'distribution':
        for axis, phase in [('h', 0.), ('v', .7)]:
            wave = np.sin(2*np.pi*2*time+phase)
            if label: wave += .7*np.sin(2*np.pi*4*time+2*phase+.4)
            wave = wave/np.sqrt(np.mean(wave**2))
            if axis == 'h': h += scale(record.eog_h)*wave
            else: v += scale(record.eog_v)*wave
    elif case == 'temporal':
        start_hz, end_hz = cfg['temporal_hz']
        phase = 2*np.pi*(start_hz*time+.5*(end_hz-start_hz)/data_cfg['window_sec']*time**2)
        h += scale(record.eog_h)*np.sin(phase)
        v += scale(record.eog_v)*np.sin(phase+.7)
        if label:
            # Reverse background and injected motif together within locked 30s blocks.
            h, v = reverse_blocks(h, block), reverse_blocks(v, block)
    return replace(record, eog_h=h, eog_v=v, kss=3 if label == 0 else 7)


def paired_quality(windows, events, data_cfg):
    return (all(np.isfinite(w).all() for w in windows)
        and all(len(e.fixations) >= data_cfg['min_fixations'] and len(e.saccades) >= data_cfg['min_saccades'] for e in events))


def prepare_raw_controls(cfg, root, bundle, drozy_root):
    from dual_factor.data.drozy_loader import load_all_records
    root, raw = Path(root), Path(drozy_root)
    if not raw.is_absolute(): raw = root/raw
    cache = bundle['cache_manifest']; dc = bundle['deep_config']['data']
    for relative, expected in {**cache['source_files'], dc['kss_file']: cache['kss_sha256']}.items():
        if not (raw/relative).is_file() or file_sha256(raw/relative) != expected:
            raise ValueError(f'Raw source missing or changed: {relative}')
    tensor_path = root/dc['cache_dir']/'windows.npy'
    if file_sha256(tensor_path) != cache['windows_sha256']: raise ValueError('Historical tensor hash mismatch')
    historical = np.load(tensor_path, mmap_mode='r', allow_pickle=False)
    records = load_all_records(raw, subjects=dc['subjects'], exclude_tests=dc['exclude_tests'],
                               channels=dc['channels'], kss_file=dc['kss_file'])
    meta = bundle['metadata']; paired_subjects = set(bundle['subjects'])
    if {(r.subject, r.test) for r in records} != set(map(tuple, meta[['subject', 'test']].drop_duplicates().to_numpy())):
        raise ValueError('Raw record set differs from cached metadata')
    from .next_round import start_run, finish_run
    out = start_run(cfg, root, 'prepare', {'historical_tensor': cache['windows_sha256'],
                                         'raw_sources': cache['source_files'], 'kss': cache['kss_sha256']})
    cases = cfg['raw_controls']['cases']
    arrays, rows = {c: [] for c in cases}, {c: [] for c in cases}
    parity, rejections, signal_checks = [], [], []
    step = int(round(dc['window_sec']/dc['stride_sec']))
    try:
        for record in records:
            retained = meta[(meta.subject == record.subject) & (meta.test == record.test)]
            baseline = _record_features(record, dc); clean = baseline[2]
            for idx, item in retained.iterrows():
                start = int(round(item.start_sec*dc['target_fs'])); width = int(dc['window_sec']*dc['target_fs'])
                delta = np.asarray(clean[:, start:start+width], float)-np.asarray(historical[idx], float)
                parity.append({'subject': record.subject, 'test': record.test, 'window_idx': int(item.window_idx),
                               'max_abs_difference': float(abs(delta).max()), 'rmse': float(np.sqrt(np.mean(delta**2)))})
            if record.subject not in paired_subjects: continue
            retained = retained[retained.window_idx % step == dc['primary_phase']]
            for case in cases:
                transformed = [inject_raw(record, case, label, cfg['raw_controls'], dc) for label in [0, 1]]
                processed = [baseline, baseline] if case == 'null' else [_record_features(r, dc) for r in transformed]
                for item in retained.itertuples():
                    raw_start = int(round(item.start_sec*record.sampling_rate)); raw_width = int(round(dc['window_sec']*record.sampling_rate))
                    start = int(round(item.start_sec*dc['target_fs'])); width = int(dc['window_sec']*dc['target_fs'])
                    windows = [p[2][:, start:start+width] for p in processed]
                    if any(w.shape != (3, width) for w in windows): raise ValueError('Truncated processed window')
                    events = [detect_events_ivt(p[0][raw_start:raw_start+raw_width], p[1][raw_start:raw_start+raw_width],
                                               record.sampling_rate, **dc['event_detection']) for p in processed]
                    if not paired_quality(windows, events, dc):
                        rejections.append({'case': case, 'subject': record.subject, 'test': record.test, 'window_idx': int(item.window_idx),
                            'fixations': [len(e.fixations) for e in events], 'saccades': [len(e.saccades) for e in events]})
                        continue
                    for label in [0, 1]:
                        arrays[case].append(windows[label])
                        rows[case].append({'subject': record.subject, 'test': record.test+f'_shadow_{label}', 'source_test': record.test,
                            'source_kss': record.kss, 'source_window_idx': int(item.window_idx), 'window_idx': int(item.window_idx),
                            'kss': 3 if label == 0 else 7, 'label': label, 'state': 'alert' if label == 0 else 'drowsy',
                            'start_sec': float(item.start_sec), 'end_sec': float(item.end_sec),
                            'n_fixations': len(events[label].fixations), 'n_saccades': len(events[label].saccades)})
                    signal_checks.append({'case': case, 'subject': record.subject, 'test': record.test, 'window_idx': int(item.window_idx),
                        'paired_tensor_max_difference': float(np.max(abs(windows[0]-windows[1]))),
                        'reversal_rmse': float(np.sqrt(np.mean((windows[0]-windows[1][:, ::-1])**2)))})
            print(f'raw controls {record.subject}-{record.test}', flush=True)
        parity = pd.DataFrame(parity); parity.to_csv(out/'preprocessing_parity.csv', index=False)
        pd.DataFrame(rejections, columns=['case','subject','test','window_idx','fixations','saccades']).to_csv(out/'paired_quality_rejections.csv', index=False)
        pd.DataFrame(signal_checks).to_csv(out/'signal_survival.csv', index=False)
        manifest = {}
        for case in cases:
            frame = pd.DataFrame(rows[case]); values = np.asarray(arrays[case], np.float32)
            if not len(frame) or set(frame.subject) != paired_subjects: raise ValueError(f'Paired cohort lost in {case}; no backfill allowed')
            n = frame.groupby(['subject', 'label']).size()
            if n.min() < cfg['raw_controls']['min_paired_windows_per_subject']:
                raise ValueError(f'Too few retained paired windows in {case}: {n.to_dict()}')
            if frame.duplicated(KEYS).any(): raise ValueError('Duplicate shadow window keys')
            if case == 'null' and not np.array_equal(values[::2], values[1::2]): raise ValueError('Null tensors are not identical pairs')
            folder = out/case; folder.mkdir()
            np.save(folder/'windows.npy', values, allow_pickle=False); frame.to_csv(folder/'metadata.csv', index=False)
            manifest[case] = {'tensor_sha256': file_sha256(folder/'windows.npy'), 'metadata_sha256': file_sha256(folder/'metadata.csv'),
                'n_windows': len(frame), 'n_subjects': frame.subject.nunique(), 'shape': list(values.shape)}
        save_json(out/'datasets.json', manifest)
        finish_run(out, {'stage': 'prepare', 'datasets': manifest, 'historical_parity_max_abs': float(parity.max_abs_difference.max()),
            'historical_parity_within_1e_6': bool(parity.max_abs_difference.max() <= 1e-6),
            'n_baseline_windows_compared': len(parity), 'n_paired_quality_rejections': len(rejections),
            'scope': 'Artificial labels on paired copies of already-viewed source recordings; not real fatigue prediction or independent external validation',
            'window_policy': 'Frozen original phase-0 window grid, symmetric post-injection quality intersection; no backfill',
            'limitations': ['Temporal reversal is injected before preprocessing; derived velocity and block/filter boundaries can retain direction information',
                            'Pointwise need not be exactly chance in this raw temporal task',
                            'Null identical-pair controls audit label/prediction association; sub-ULP score differences can affect rank ties',
                            'Injection strength and waveforms fixed in config, no test-driven adjustment']})
    except BaseException as exc:
        save_json(out/'failure.json', {'error': f'{type(exc).__name__}: {exc}'})
        lock = json.loads((out/'protocol_lock.json').read_text()); lock['status'] = 'failed'; save_json(out/'protocol_lock.json', lock)
        raise
    return out
