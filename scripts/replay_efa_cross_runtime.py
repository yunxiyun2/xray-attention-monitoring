#!/usr/bin/env python3
"""Replay archived synthetic frames on another node to isolate optimizer differences."""
from pathlib import Path
import argparse
import json
import platform
import sys
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from dual_factor.efa_closure import COLS, model, structural_bootstrap
from dual_factor.analysis.sampling import structural_correlation
from dual_factor.run_manifest import create_run, save_json, file_hash


def main(args):
    source = Path(args.source_run)
    if not source.is_absolute(): source = ROOT/source
    lock = json.loads((source/'protocol_lock.json').read_text())
    prior = json.loads((source/'result.json').read_text())
    if lock['status'] != 'complete': raise ValueError('Completed source run required')
    out = create_run(ROOT/'results/feedback_1216/cross_runtime_replay')
    criteria = yaml.safe_load((ROOT/'results/dual_factor_efa_closure_1202/config_used.yaml').read_text())['structure']['criteria']
    metadata = {'status': 'running', 'source_run': str(source), 'bootstrap_seed': lock['bootstrap_seed'],
        'bootstrap_iterations': lock['bootstrap_iterations'], 'python': platform.python_version(), 'platform': platform.platform(),
        'numpy': np.__version__, 'pandas': pd.__version__, 'numpy_build': np.show_config(mode='dicts'),
        'source_sha256': {str(p.relative_to(ROOT)): file_hash(p) for p in [Path(__file__), ROOT/'src/dual_factor/efa_closure.py']}}
    save_json(out/'protocol_lock.json', metadata)
    results = []
    for row in prior['root_outcomes']:
        name = row['root']; path = source/f'{name}_generated_frame.csv'
        if file_hash(path) != row['generated_frame_sha256']: raise ValueError(f'Modified archived frame: {path}')
        frame = pd.read_csv(path, dtype={'subject': str, 'test': str}, float_precision='round_trip')
        r, matrices, subjects = structural_correlation(frame, COLS)
        reference = pd.read_csv(source/f'{name}_structural_correlation.csv', index_col=0, float_precision='round_trip').to_numpy()
        difference = float(np.max(abs(r-reference)))
        if difference > 1e-10: raise ValueError('Structural matrix differs; do not attribute result to optimizer alone')
        fit = model(r, 2, criteria=criteria)
        _, summary = structural_bootstrap(matrices, subjects, fit,
            {'iterations': lock['bootstrap_iterations'], 'seed': lock['bootstrap_seed']}, criteria)
        save_json(out/f'{name}_fit.json', {'single_fit': fit, 'bootstrap_summary': summary})
        result = {'root': name, 'input_sha256': file_hash(path), 'structural_matrix_max_difference': difference,
            'source_interior_proper_fraction': row['interior_proper_fraction'],
            'replay_interior_proper_fraction': summary['interior_proper_fraction'], 'C5_pass': summary['C5_pass']}
        results.append(result); print(result, flush=True)
    save_json(out/'result.json', {'rows': results, 'scope': 'Same generated frames and bootstrap seeds; remaining differences reflect numeric computation rather than fresh signal generation'})
    metadata['status'] = 'complete'; save_json(out/'protocol_lock.json', metadata)
    print('Run directory:', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-run', required=True)
    main(parser.parse_args())
