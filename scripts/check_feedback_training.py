#!/usr/bin/env python3
"""Diagnostic-only overfit and held-out synthetic signal tests; never real-data evidence."""
from pathlib import Path
from copy import deepcopy
import argparse
import json
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from eog_si_mset.model import SIMSET
from eog_si_mset.train import seed_everything, compute_loss
from eog_controls.encoders import matched_control
from eog_controls.models import sample_weights
from eog_controls.data import load_inputs, FEATURES
from dual_factor.run_manifest import create_run, save_json, file_hash


def make_model(kind, config, mean=None, scale=None):
    cfg = deepcopy(config['model']); cfg['dropout'] = 0.0
    model = SIMSET(n_subjects=8, **cfg) if kind == 'full' else matched_control(8, kind, cfg, mean, scale)
    # Transformer dropout attributes include floats in MultiheadAttention, not only nn.Dropout.
    for module in model.modules():
        if isinstance(module, nn.Dropout): module.p = 0.0
        if isinstance(module, nn.MultiheadAttention): module.dropout = 0.0
    return model


def fit(kind, config, x, y, steps, seed, mean=None, scale=None, minibatch=False):
    seed_everything(seed); model = make_model(kind, config, mean, scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.)
    config = deepcopy(config)
    config['training'].update(bce_weight=1., ordinal_weight=0., pair_weight=0.)
    values, labels = torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.float32))
    rng = np.random.default_rng(seed); history = []
    for step in range(steps):
        idx = rng.choice(len(x), min(32, len(x)), replace=False) if minibatch else np.arange(len(x))
        batch = {'binary': labels[idx], 'kss': labels[idx], 'subject_code': torch.zeros(len(idx), dtype=torch.long)}
        model.train(); optimizer.zero_grad()
        loss = compute_loss(model(values[idx]), batch, config, 0.)['total']
        if not torch.isfinite(loss): raise ValueError('Nonfinite diagnostic loss')
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
        if step % 20 == 0 or step == steps-1:
            model.eval()
            with torch.no_grad(): logits = model(values)['binary_logit']
            bce = nn.functional.binary_cross_entropy_with_logits(logits, labels).item()
            acc = float(((logits >= 0) == labels.bool()).float().mean())
            history.append({'step': step+1, 'binary_loss': bce, 'accuracy': acc})
            if not minibatch and bce < .01 and acc == 1.: break
    return model, history


def synthetic(task, n_pairs, length, seed):
    rng = np.random.default_rng(seed); x, y = [], []
    for _ in range(n_pairs):
        if task == 'temporal':
            ordered = np.linspace(-1, 1, length)
            base = np.stack([ordered, np.sin(ordered*3), np.cos(ordered*3)])
            base += rng.normal(scale=.04, size=base.shape)
            pair = [base, base[:, ::-1].copy()]
        else:
            pair = [rng.normal(size=(3, length)), rng.exponential(size=(3, length))]
        for label, value in enumerate(pair):
            value = (value-value.mean(axis=1, keepdims=True))/value.std(axis=1, keepdims=True)
            x.append(value); y.append(label)
    return np.asarray(x, np.float32), np.asarray(y, np.float32)


def main(args):
    torch.set_num_threads(1)
    prior = ROOT/'results/eog_followup/training/20261206T094218Z-83bd4b26'
    config = json.loads((prior/'full/training_config.json').read_text())
    lock = json.loads((prior/'protocol_lock.json').read_text())
    out = create_run(ROOT/'results/feedback_1216/training_checks')
    save_json(out/'protocol_lock.json', {'status': 'running', 'seed': 2026121805, 'steps': args.steps,
        'synthetic_length': args.length, 'scope': 'Diagnostic supervised wiring; BCE only, no dropout/weight decay/noise/auxiliary objectives',
        'source_sha256': {str(p.relative_to(ROOT)): file_hash(p) for p in
                          [Path(__file__), ROOT/'src/eog_si_mset/model.py', ROOT/'src/eog_si_mset/train.py', ROOT/'src/eog_controls/encoders.py']}})
    bundle = load_inputs(lock['controls_config'], ROOT)
    fold = bundle['folds'].sort_values('fold').iloc[0]
    training = bundle['joined'][bundle['joined'].subject.isin(fold.train_subjects.split('|')) & (bundle['joined'].label >= 0)]
    scaler = StandardScaler().fit(training[FEATURES], sample_weight=sample_weights(training))
    batch = pd.concat([training[training.label.eq(label)].iloc[:8] for label in [0, 1]])
    # These are real training-fold features, never test or validation windows.
    batch[['subject', 'test', 'window_idx', 'label']].to_csv(out/'real_feature_batch_keys.csv', index=False)
    model, hist = fit('six_mlp', config, batch[FEATURES].to_numpy(), batch.label.to_numpy(), args.steps, 2026121805,
                      scaler.mean_, scaler.scale_)
    pd.DataFrame(hist).to_csv(out/'overfit_real_six_mlp.csv', index=False)
    checks = [{'test': 'overfit_real_six_mlp', **hist[-1], 'pass': hist[-1]['binary_loss'] < .01 and hist[-1]['accuracy'] == 1.}]
    tensor_path = ROOT/'results/eog_si_mset/cache_v1/windows.npy'
    if tensor_path.is_file():
        if file_hash(tensor_path) != bundle['cache_manifest']['windows_sha256']: raise ValueError('Real tensor hash mismatch')
        tensors = np.load(tensor_path, mmap_mode='r')[batch.index.to_numpy()]
        for kind in ['full', 'pointwise']:
            model, hist = fit(kind, config, tensors, batch.label.to_numpy(), args.steps, 2026121805)
            pd.DataFrame(hist).to_csv(out/f'overfit_real_{kind}.csv', index=False)
            checks.append({'test': f'overfit_real_{kind}', **hist[-1], 'pass': hist[-1]['binary_loss'] < .01 and hist[-1]['accuracy'] == 1.})
    else:
        checks.append({'test': 'overfit_real_full_pointwise', 'status': 'not_run_missing_windows_npy'})
    for task in ['distribution', 'temporal']:
        train_x, train_y = synthetic(task, 32, args.length, 2026121806)
        test_x, test_y = synthetic(task, 32, args.length, 2026121807)
        for kind in ['full', 'pointwise']:
            print(f'positive control: {task}/{kind}', flush=True)
            model, hist = fit(kind, config, train_x, train_y, args.steps, 2026121805, minibatch=True)
            pd.DataFrame(hist).to_csv(out/f'positive_{task}_{kind}_history.csv', index=False)
            model.eval()
            with torch.no_grad(): logits = model(torch.from_numpy(test_x))['binary_logit'].numpy()
            auc = roc_auc_score(test_y, logits)
            pd.DataFrame({'label': test_y, 'logit': logits}).to_csv(out/f'positive_{task}_{kind}_test.csv', index=False)
            row = {'test': f'positive_{task}_{kind}', 'test_auc': auc,
                   'test_accuracy': float(np.mean((logits >= 0) == test_y)), 'train_final': hist[-1]}
            if task == 'temporal' and kind == 'pointwise':
                row['paired_permutation_max_logit_difference'] = float(np.max(abs(logits[::2]-logits[1::2])))
                row['expected_behavior'] = 'Chance AUC; same multiset of all 3 channel vectors under reversal'
            else: row['pass'] = auc >= .95
            checks.append(row)
    save_json(out/'result.json', {'stage': 'training_checks', 'checks': checks,
        'not_real_pipeline_positive_control': True,
        'limitations': ['Synthetic tests omit raw filtering/event extraction/resampling and real subject heterogeneity',
                        'Synthetic length may differ from real 3840 samples; architecture and loss implementation reused',
                        'Single diagnostic seed, no validation tuning; held-out independent synthetic draws',
                        'BCE-only tests do not verify joint production objectives or real generalization',
                        'Pointwise invariance is with all 3 precomputed channels permuted together; velocity contains local temporal information']})
    lock = json.loads((out/'protocol_lock.json').read_text()); lock['status'] = 'complete'; save_json(out/'protocol_lock.json', lock)
    print('Run directory:', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--length', type=int, default=256)
    args = parser.parse_args()
    if args.steps < 1 or args.length < 96: parser.error('steps>=1 and length>=96 required')
    main(args)
