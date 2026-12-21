#!/usr/bin/env python3
"""Test fixed-seed sensitivity to valid covariance roots without changing historical EFA."""
from pathlib import Path
import json
import platform
import sys
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from eog_controls.feedback_audit import known_structure, synthetic_frame
from dual_factor.efa_closure import COLS, model, structural_bootstrap
from dual_factor.analysis.sampling import structural_correlation
from dual_factor.run_manifest import create_run, save_json, file_hash


def covariance_roots(cov):
    _, singular, vh = np.linalg.svd(cov)
    svd = np.sqrt(singular)[:, None]*vh
    repeated = np.flatnonzero(np.isclose(singular, singular[-1], rtol=1e-12, atol=1e-12))
    if len(repeated) < 2: raise ValueError('Repeated singular subspace required for this diagnostic')
    rotation = np.eye(len(cov)); i, j = repeated[:2]
    rotation[i, i] = rotation[j, j] = np.sqrt(.5)
    rotation[i, j] = -np.sqrt(.5); rotation[j, i] = np.sqrt(.5)
    return {'default_svd': svd, 'rotated_valid_svd': rotation@svd,
            'cholesky': np.linalg.cholesky(cov).T}, singular


def root_frame(template, root, seed):
    rng = np.random.default_rng(seed); frames = []
    for _, record in template.groupby(['subject', 'test'], sort=True):
        record = record.sort_values('window_idx').copy()
        record[COLS] = rng.standard_normal((len(record), 6))@root
        frames.append(record)
    return pd.concat(frames, ignore_index=True)


def main():
    cfg = yaml.safe_load((ROOT/'configs/feedback_1216.yaml').read_text())
    scenario = cfg['efa']['scenarios'][0]
    prior = ROOT/cfg['efa_run']
    template = pd.read_csv(prior/'phase_0_six.csv', dtype={'subject': str, 'test': str})
    criteria = yaml.safe_load((prior/'config_used.yaml').read_text())['structure']['criteria']
    cov, _, _ = known_structure(scenario); roots, singular = covariance_roots(cov)
    out = create_run(ROOT/'results/feedback_1216/cross_runtime')
    lock = {'status': 'running', 'generator_seed': cfg['seed']+1000, 'bootstrap_seed': cfg['seed'],
        'bootstrap_iterations': 2000, 'scope': 'Controlled covariance-root sensitivity, not additional power estimate',
        'source_sha256': {str(p.relative_to(ROOT)): file_hash(p) for p in
            [Path(__file__), ROOT/'src/eog_controls/feedback_audit.py', ROOT/'src/dual_factor/efa_closure.py', prior/'phase_0_six.csv']}}
    save_json(out/'protocol_lock.json', lock)
    save_json(out/'environment.json', {'python': platform.python_version(), 'platform': platform.platform(),
        'numpy': np.__version__, 'pandas': pd.__version__, 'numpy_build': np.show_config(mode='dicts')})
    default = synthetic_frame(template, scenario, np.random.default_rng(lock['generator_seed']))
    outcomes, fits = [], {}
    for name, root in roots.items():
        error = float(np.max(abs(root.T@root-cov)))
        if error > 1e-12: raise ValueError('Covariance root invalid')
        frame = root_frame(template, root, lock['generator_seed'])
        frame.to_csv(out/f'{name}_generated_frame.csv', index=False)
        r, matrices, subjects = structural_correlation(frame, COLS)
        pd.DataFrame(r, index=COLS, columns=COLS).to_csv(out/f'{name}_structural_correlation.csv')
        pd.DataFrame(np.asarray(root)).to_csv(out/f'{name}_root.csv', index=False)
        fit = model(r, 2, criteria=criteria); fits[name] = fit
        _, summary = structural_bootstrap(matrices, subjects, fit,
            {'iterations': 2000, 'seed': cfg['seed']}, criteria)
        save_json(out/f'{name}_fit.json', {'single_fit': fit, 'bootstrap_summary': summary})
        outcomes.append({'root': name, 'covariance_max_error': error,
            'generated_frame_sha256': file_hash(out/f'{name}_generated_frame.csv'),
            'max_frame_difference_vs_numpy_default': float(np.max(abs(frame[COLS].to_numpy()-default[COLS].to_numpy()))),
            'interior_proper_fraction': summary['interior_proper_fraction'], 'joint_fraction': summary['joint_fraction'],
            'C5_pass': summary['C5_pass']})
        print(name, outcomes[-1], flush=True)
    historical = []
    for run_id in ['20261218T033051Z-0b74716d', '20261218T072645Z-bf090e57']:
        run = ROOT/'results/feedback_1216/efa_c5_diagnostic'/run_id
        old_lock = json.loads((run/'protocol_lock.json').read_text())
        old = json.loads((run/'result.json').read_text())
        historical.append({'run': str(run.relative_to(ROOT)), 'generator_seed': old_lock['generator_seed'],
            'bootstrap_seed': old_lock['bootstrap_seed'], 'input_sha256': old_lock['sources']['results/dual_factor_efa_closure_1202/phase_0_six.csv'],
            'local_default_loading_max_difference': float(np.max(abs(np.asarray(fits['default_svd']['loadings'])-np.asarray(old['single_fit']['loadings'])))),
            'historical_interior_proper_fraction': old['bootstrap_summary']['interior_proper_fraction']})
    save_json(out/'result.json', {'singular_values': singular, 'root_outcomes': outcomes,
        'historical_comparison': historical,
        'conclusion': 'Different valid covariance roots change fixed-seed realized samples and finite-sample decisions while preserving population covariance',
        'causal_scope': 'Demonstrates a sufficient mechanism and reproduces the local historical input; server generated frames/root/environment were not archived, so exact server root and any optimizer contribution remain unverified',
        'recommended_future_protocol': 'Version a Cholesky sampling protocol; archive generated frames, structural matrices and environment; replay the same frames across nodes to separate sampling from optimizer differences; do not replace historical results'})
    lock['status'] = 'complete'; save_json(out/'protocol_lock.json', lock)
    print('Run directory:', out)


if __name__ == '__main__': main()
