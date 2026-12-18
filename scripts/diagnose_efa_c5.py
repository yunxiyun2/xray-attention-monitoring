#!/usr/bin/env python3
"""One predetermined known-structure dataset with the original B=2000 C5 rule."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from eog_controls.feedback_audit import synthetic_frame
from dual_factor.efa_closure import COLS, model, structural_bootstrap
from dual_factor.analysis.sampling import structural_correlation
from dual_factor.run_manifest import create_run, save_json, file_hash

if __name__ == '__main__':
    cfg = yaml.safe_load((ROOT/'configs/feedback_1216.yaml').read_text())
    prior = ROOT/cfg['efa_run']
    template = pd.read_csv(prior/'phase_0_six.csv', dtype={'subject': str, 'test': str})
    closure_cfg = yaml.safe_load((prior/'config_used.yaml').read_text())
    scenario = cfg['efa']['scenarios'][0]
    out = create_run(ROOT/'results/feedback_1216/efa_c5_diagnostic')
    lock = {'status': 'running', 'scenario': scenario, 'generator_seed': cfg['seed']+1000,
            'bootstrap_seed': cfg['seed'], 'bootstrap_iterations': closure_cfg['bootstrap']['iterations'],
            'scope': 'One predetermined ideal-4/2 dataset; not a recovery probability estimate',
            'sources': {str(p.relative_to(ROOT)): file_hash(p) for p in
                        [Path(__file__), ROOT/'src/eog_controls/feedback_audit.py', ROOT/'src/dual_factor/efa_closure.py', prior/'phase_0_six.csv']}}
    save_json(out/'protocol_lock.json', lock)
    frame = synthetic_frame(template, scenario, np.random.default_rng(lock['generator_seed']))
    r, matrices, subjects = structural_correlation(frame, COLS)
    fit = model(r, 2, criteria=closure_cfg['structure']['criteria'])
    _, summary = structural_bootstrap(matrices, subjects, fit,
        {'iterations': lock['bootstrap_iterations'], 'seed': lock['bootstrap_seed']}, closure_cfg['structure']['criteria'])
    save_json(out/'result.json', {'single_fit': fit, 'bootstrap_summary': summary,
        'interpretation': 'Known ideal 4/2 can hit an entropy-indicator uniqueness boundary; C5 recovery cannot be read as mechanism absence',
        'scope': lock['scope']})
    lock['status'] = 'complete'; save_json(out/'protocol_lock.json', lock)
    print('Run directory:', out)
