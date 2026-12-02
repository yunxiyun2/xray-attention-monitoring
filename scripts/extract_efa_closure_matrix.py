#!/usr/bin/env python3
"""Rebuild a NEW auditable matrix and grid sequences when raw DROZY is present."""
from pathlib import Path
import argparse
import gzip
import json
import sys
import yaml
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def extract(raw, output):
    from dual_factor.data.drozy_loader import load_all_records
    from dual_factor.data.preprocess import preprocess_eog
    from dual_factor.features.windowing import build_indicator_matrix, slice_windows
    from dual_factor.features.event_detection import detect_events_ivt
    from dual_factor.features.indicators import _fixation_positions, _to_grid_indices
    from dual_factor.efa_closure import sha, save
    raw, output = Path(raw), Path(output)
    if not (raw / 'KSS.txt').is_file() or not (raw / 'psg').is_dir():
        raise ValueError('Raw DROZY requires KSS.txt and psg/ EDF files; extraction not executed')
    if output.exists(): raise ValueError('Output exists; select a new output directory')
    source = ROOT / 'results/dual_factor_efa/config_used.yaml'
    cfg = yaml.safe_load(source.read_text())
    records = load_all_records(raw, subjects=list(range(1, 15)), exclude_tests=['7-1'], channels=['EOG-H', 'EOG-V'])
    if not records: raise ValueError('No usable raw records')
    output.mkdir(parents=True)
    frames = []
    with gzip.open(output / 'grid_event_sequences.jsonl.gz', 'wt') as stream:
        for record in records:
            pp = cfg['preprocess']
            h, v = preprocess_eog(record.eog_h, record.eog_v, record.sampling_rate,
                lowcut=pp['highpass'], highcut=pp['lowpass'], filter_order=pp['filter_order'],
                hampel_window=pp['hampel_window'], hampel_threshold=pp['hampel_threshold'])
            ed = {k: v for k, v in cfg['event_detection'].items() if k != 'algorithm'}
            wn = cfg['windowing']
            frames.append(build_indicator_matrix(record.subject, record.test, record.kss, h, v,
                record.sampling_rate, bins=cfg['spatial_grid']['bins'],
                window_sec=wn['window_sec'], stride_sec=wn['stride_sec'],
                min_fixations=wn['min_fixations'], min_saccades=wn['min_saccades'], **ed))
            for i, window in enumerate(slice_windows(h, v, record.sampling_rate, wn['window_sec'], wn['stride_sec'])):
                events = detect_events_ivt(window.eog_h, window.eog_v, record.sampling_rate, **ed)
                idx = _to_grid_indices(_fixation_positions(events.fixations), cfg['spatial_grid']['bins'])
                stream.write(json.dumps({'subject': record.subject, 'test': record.test, 'kss': record.kss,
                    'window_idx': i, 'grid_indices': idx.tolist(), 'n_saccades': len(events.saccades),
                    'velocity_threshold': events.velocity_threshold_used}) + '\n')
            print('Extracted', record.subject, record.test, flush=True)
    pd.concat(frames, ignore_index=True).to_csv(output / 'indicator_matrix.csv', index=False)
    (output / 'source_config.yaml').write_text(source.read_text())
    save(output / 'manifest.json', {'historical_matrix_reproduction_verified': False,
         'description': 'New extraction using current code, exact local MAD and canonical microvolts',
         'source_config_sha256': sha(source), 'n_records': len(records),
         'edf_sha256': {f'{r.subject}-{r.test}': sha(raw / 'psg' / f'{r.subject}-{r.test}.edf') for r in records},
         'implementation_sha256': {str(p.relative_to(ROOT)): sha(p) for p in
              [ROOT / 'src/dual_factor/data/preprocess.py', ROOT / 'src/dual_factor/features/event_detection.py',
               ROOT / 'src/dual_factor/features/indicators.py', ROOT / 'src/dual_factor/features/windowing.py']}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--drozy-root', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    extract(args.drozy_root, args.output)
