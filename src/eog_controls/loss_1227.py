"""Same-architecture loss removals with the historical Full validation criterion."""
from copy import deepcopy
import json
import sys

import numpy as np
import pandas as pd

from dual_factor.run_manifest import file_hash, save_json
from eog_si_mset.config import load_config
from eog_si_mset.train import _as_tensors
from .data import read_frame, load_inputs
from .feedback import exact_method_swap, holm_adjust
from .followup import train_suite, assert_predictions, evaluate_suite
from .gradient_audit import gradient_probe
from .statistics import state_array

PRIOR = 'results/eog_followup/training/20261206T094218Z-83bd4b26'
HASHES = {
    'protocol_lock.json': '24ecd80a27dfd0c92123650f47661155a5b94aaaa7968939ef6e69d8ff460fcb',
    'full/window_predictions.csv': 'f221c3a73e6eb316734bff6b87b519f021c56d8b3c6ab50267e9a890b3a8ebb5',
    'full/training_config.json': 'e1572b9fac099acad3fbab09ec5fdbdccc21106ad366b8e7588dffe8c61dccb1',
}
ARMS = {'bce_only': ('ordinal', 'pair', 'adversarial'),
        'without_adv': ('adversarial',), 'without_pair': ('pair',)}


def arm_config(base, name):
    cfg = deepcopy(base)
    if cfg['model']['variant'] != 'full':
        raise ValueError('All arms require the same Full architecture')
    for loss in ARMS[name]:
        cfg['training'][loss+'_weight'] = 0.
    return cfg


def locked(root):
    prior = root/PRIOR
    for filename, digest in HASHES.items():
        if file_hash(prior/filename) != digest:
            raise ValueError('Historical reference changed: '+filename)
    lock = json.loads((prior/'protocol_lock.json').read_text())
    for filename, digest in lock['files'].items():
        if filename.startswith(('results/', 'configs/')) and file_hash(root/filename) != digest:
            raise ValueError('Historical inputs changed: '+filename)
    cfg, controls = lock['config'], lock['controls_config']
    base = load_config(root/cfg['base_config'])
    base['training'].update(noise_std=0., device='cuda')
    if base != json.loads((prior/'full/training_config.json').read_text()):
        raise ValueError('Full configuration mismatch')
    cfg.update(models=list(ARMS), output_root='results/eog_1227/loss', evaluation_seed=2026122702,
               baseline=PRIOR, baseline_hashes=HASHES, entry_hash=file_hash(root/'scripts/run_eog_1227.py'))
    return cfg, controls


def make_probe(windows, cfg, device, folder, fold, seed):
    rows = []
    training = cfg['training']

    def probe(model, generator, epoch, stage):
        rng = np.random.default_rng(2026122703+seed+fold)
        scale = training['adversarial_weight']*min(1., epoch/training['adversarial_warmup_epochs'])
        for index in range(2):
            batch = generator.sample(rng)
            tensors = _as_tensors(batch, windows, device)
            row = gradient_probe(model, tensors['values'], tensors, cfg, scale)
            rows.append(dict(**row, epoch=epoch, stage=stage, batch=index, fold=fold, seed=seed,
                             indices='|'.join(map(str,batch['indices']))))
        if stage == 'best':
            pd.DataFrame(rows).to_csv(folder/'probes.csv', index=False)
    return probe


def evaluate(root, outputs, run, cfg):
    full = read_frame(root/PRIOR/'full/window_predictions.csv').assign(model='full')
    gradients = []
    if set(outputs.model) != set(ARMS):
        raise ValueError('Incomplete arms')
    for name, group in outputs.groupby('model'):
        assert_predictions(group, full)
        if not group.n_seeds.eq(3).all():
            raise ValueError('Missing training seeds')
        for done in sorted((run/name).glob('fold_*/complete.json')):
            record = json.loads(done.read_text())
            probe = (done.parent/record['predictions']).with_name('probes.csv')
            gradients.append(pd.read_csv(probe).assign(model=name))
    probes = pd.concat(gradients, ignore_index=True)
    if len(probes) != 540 or probes.duplicated(['model','fold','seed','stage','batch']).any():
        raise ValueError('Incomplete or duplicate gradient trajectories')
    if not probes.groupby(['fold','seed','batch'])['indices'].nunique().eq(1).all():
        raise ValueError('Unexpected probe')
    probes.to_csv(run/'gradients.csv', index=False)
    evaluate_suite(pd.concat([full, outputs], ignore_index=True), run, cfg)
    states = read_frame(run/'state_predictions.csv').query("calibration == 'rank'")
    reference, ids = state_array(states[states.model == 'full'])
    rows = []
    for name in ARMS:
        other, _ = state_array(states[states.model == name], ids)
        p, _ = exact_method_swap(reference, other)
        rows.append(dict(control=name, p_full_higher=p))
    tests = pd.DataFrame(rows)
    tests['holm'] = holm_adjust(tests.p_full_higher)
    tests.to_csv(run/'rank_tests.csv', index=False)
    save_json(run/'result.json', dict(status='complete', scope='exploratory secondary loss contrasts',
              reference=PRIOR, new_fits=90, probes=len(probes), independent_confirmation=False))


def run(root, stage, resume):
    cfg, controls = locked(root)
    if stage == 'audit':
        bundle = load_inputs(controls, root)
        assert_predictions(read_frame(root/PRIOR/'full/window_predictions.csv'), bundle['deep'])
        print('Historical Full, input hashes, folds and predictions verified.',
              'Tensor present:', (root/'results/eog_si_mset/cache_v1/windows.npy').is_file())
        return
    out = train_suite(cfg, controls, root, resume=resume, smoke=stage == 'smoke',
                      ablation=sys.modules[__name__])
    print('Completed:', out)
