"""Immutable server experiments for the December 21 diagnostic protocol."""
from copy import deepcopy
from pathlib import Path
from uuid import uuid4
import json
import platform
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from dual_factor.run_manifest import create_run, save_json
from eog_si_mset.data import file_sha256
from .data import load_inputs, read_frame, KEYS


def load_next(filename):
    cfg = yaml.safe_load(Path(filename).read_text())
    if cfg.get('protocol') != 'eog-next-round-2026-12-21': raise ValueError('Unsupported next-round protocol')
    if cfg['device'] not in ['cuda', 'cpu', 'mps']: raise ValueError('Explicit supported device required')
    raw = cfg['raw_controls']
    if raw['cases'] != ['null', 'distribution', 'temporal'] or raw['models'] != ['full', 'pointwise']:
        raise ValueError('Frozen control cases/models must remain unchanged')
    if raw['amplitude_mad'] != 3.0 or raw['temporal_hz'] != [2., 5.]: raise ValueError('Injection settings are frozen')
    if raw['diagnostic_folds'] != [0, 3, 6] or raw['diagnostic_seeds'] != [2026112121]:
        raise ValueError('Diagnostic folds/seeds are frozen before results')
    if raw['formal_seeds'] != [2026112121, 2026112122, 2026112123]: raise ValueError('Formal seeds are frozen')
    expected = {'noise_std': 0., 'bce_weight': 1., 'ordinal_weight': 0., 'pair_weight': 0.,
                'adversarial_weight': 0., 'windows_per_intermediate': 0}
    if raw['training_overrides'] != expected or raw['supervision'] != 'binary_only_with_unchanged_architecture':
        raise ValueError('Diagnostic targets must not alter architecture or auxiliary weights silently')
    if raw['signal_gate_auc'] != .90 or raw['null_auc_tolerance'] != .10 or raw['min_paired_windows_per_subject'] < 20:
        raise ValueError('Frozen quality/diagnostic gates required')
    expected_gradient = {'models': ['full', 'six_mlp', 'pointwise'], 'folds': [0,3,6],
        'seeds': [2026112121,2026112122,2026112123], 'batches_per_checkpoint': 8,
        'batch_subjects': 4, 'windows_per_state': 4, 'windows_per_intermediate': 2}
    if cfg['gradient_audit'] != expected_gradient: raise ValueError('Gradient probe design is frozen')
    return cfg


def historical_inputs(cfg, root):
    root = Path(root); prior = root/cfg['historical_run']
    lock = json.loads((prior/'protocol_lock.json').read_text())
    status = json.loads((prior/'training_status.json').read_text())
    if status['status'] != 'complete' or status['smoke_test']: raise ValueError('Completed historical run required')
    bundle = load_inputs(lock['controls_config'], root)
    base = json.loads((prior/'full/training_config.json').read_text())
    return bundle, base


def fingerprint(cfg, root, inputs):
    root = Path(root)
    files = [root/'scripts/run_eog_next_round.py']
    for folder in ['src/eog_controls', 'src/eog_si_mset', 'src/dual_factor']:
        files.extend((root/folder).rglob('*.py'))
    return {'cfg': cfg, 'inputs': inputs,
            'sources': {str(p.relative_to(root)): file_sha256(p) for p in sorted(files) if p.is_file()}}


def start_run(cfg, root, stage, inputs, resume=None):
    root = Path(root); mark = fingerprint(cfg, root, inputs)
    if resume:
        out = Path(resume)
        if not out.is_absolute(): out = root/out
        lock = json.loads((out/'protocol_lock.json').read_text())
        if lock['stage'] != stage or lock['fingerprint'] != mark:
            raise ValueError('Resume refused: source, config, tier, environment or data changed')
    else:
        out = create_run(root/cfg['output_root']/stage)
        save_json(out/'protocol_lock.json', {'stage': stage, 'status': 'running', 'fingerprint': mark,
            'all_real_data_previously_viewed': True, 'historical_preregistration': False,
            'scope': 'Diagnostic protocol frozen before new outcomes; not independent fatigue confirmation'})
    return out


def finish_run(out, result):
    save_json(out/'result.json', result)
    lock = json.loads((out/'protocol_lock.json').read_text()); lock['status'] = 'complete'
    save_json(out/'protocol_lock.json', lock)


def load_prepared(cfg, root, prepared):
    root = Path(root); prepared = Path(prepared)
    if not prepared.is_absolute(): prepared = root/prepared
    lock = json.loads((prepared/'protocol_lock.json').read_text())
    if lock['stage'] != 'prepare' or lock['status'] != 'complete': raise ValueError('Completed raw-control preparation required')
    stored = lock['fingerprint']['cfg']
    if stored['historical_run'] != cfg['historical_run'] or stored['raw_controls'] != cfg['raw_controls']:
        raise ValueError('Raw-control generation settings changed')
    specs = json.loads((prepared/'datasets.json').read_text())
    tables, tensors = {}, {}
    for case in cfg['raw_controls']['cases']:
        folder = prepared/case
        for name, key in [('windows.npy', 'tensor_sha256'), ('metadata.csv', 'metadata_sha256')]:
            if file_sha256(folder/name) != specs[case][key]: raise ValueError(f'Prepared input modified: {folder/name}')
        tables[case] = read_frame(folder/'metadata.csv')
        tensors[case] = np.load(folder/'windows.npy', mmap_mode='r', allow_pickle=False)
        if len(tables[case]) != len(tensors[case]): raise ValueError('Prepared tensor/metadata order mismatch')
    return prepared, specs, tables, tensors


def evaluate_raw_predictions(predictions, metadata, case):
    merged = predictions.merge(metadata[KEYS+['source_test', 'source_window_idx']], on=KEYS, validate='one_to_one')
    paired = merged.pivot(index=['subject', 'source_test', 'source_window_idx'], columns='label', values='probability')
    if paired.isna().any().any() or list(paired.columns) != [0, 1]: raise ValueError('Artificial pair lost during prediction')
    p = predictions.probability.to_numpy()
    # Precision guard is predeclared only for exact-null controls; retain unrounded AUC too.
    guarded = np.round(p, 6) if case == 'null' else p
    return {'window_auc': float(roc_auc_score(predictions.label, p)),
            'window_auc_precision_guarded': float(roc_auc_score(predictions.label, guarded)),
            'max_pair_probability_difference': float(abs(paired[1]-paired[0]).max()),
            'n_windows': len(predictions), 'n_subjects': predictions.subject.nunique()}


def diagnostic_gate(metrics, cfg):
    frame = pd.DataFrame(metrics)
    detail = []
    for case in cfg['raw_controls']['cases']:
        for model in cfg['raw_controls']['models']:
            group = frame[(frame.case == case) & (frame.model == model)]
            if group.empty: raise ValueError('Missing diagnostic case/model')
            median = float(group.window_auc_precision_guarded.median())
            if case == 'null':
                passed = abs(median-.5) <= cfg['raw_controls']['null_auc_tolerance'] and group.max_pair_probability_difference.max() <= 1e-6
                role = 'null association/precision check'
            elif case == 'distribution' or model == 'full':
                passed = median >= cfg['raw_controls']['signal_gate_auc']; role = 'known signal recovery'
            else:
                passed = True; role = 'temporal pointwise descriptive only; derived velocity is not strictly invariant'
            detail.append({'case': case, 'model': model, 'median_window_auc': median, 'pass': bool(passed), 'role': role})
    return all(r['pass'] for r in detail), detail


def train_raw_controls(cfg, root, prepared, tier='diagnostic', resume=None, diagnostic_run=None):
    import torch
    from eog_si_mset.train import train_fold, resolve_device, seed_everything, ensemble_seed_predictions
    from .encoders import matched_control
    from .models import calibrate, aggregate
    root = Path(root)
    bundle, base = historical_inputs(cfg, root)
    prepared, specs, metadata, windows = load_prepared(cfg, root, prepared)
    if tier not in ['smoke', 'diagnostic', 'formal']: raise ValueError('Unknown training tier')
    if tier == 'formal':
        if diagnostic_run is None: raise ValueError('Formal run requires a passed --diagnostic-run')
        diagnostic = Path(diagnostic_run)
        if not diagnostic.is_absolute(): diagnostic = root/diagnostic
        outcome = json.loads((diagnostic/'result.json').read_text())
        lock = json.loads((diagnostic/'protocol_lock.json').read_text())
        if lock['status'] != 'complete' or outcome['tier'] != 'diagnostic' or not outcome['diagnostic_gate_pass']:
            raise ValueError('Diagnostic gate not passed; investigate pipeline, do not launch formal expansion')
        if lock['fingerprint']['inputs']['datasets'] != specs or lock['fingerprint']['cfg'] != cfg:
            raise ValueError('Formal/diagnostic data or configuration differs')
        if lock['fingerprint']['sources'] != fingerprint(cfg, root, {})['sources']:
            raise ValueError('Source changed since diagnostic gate; run a new diagnostic')
    folds = bundle['folds'].sort_values('fold')
    if tier == 'diagnostic': folds = folds[folds.fold.isin(cfg['raw_controls']['diagnostic_folds'])]
    if tier == 'diagnostic' and set(folds.fold) != set(cfg['raw_controls']['diagnostic_folds']):
        raise ValueError('All three predeclared diagnostic folds are required')
    if tier == 'smoke': folds = folds.iloc[:1]
    seeds = cfg['raw_controls']['formal_seeds'] if tier == 'formal' else cfg['raw_controls']['diagnostic_seeds']
    device = resolve_device(cfg['device'])
    environment = {'python': platform.python_version(), 'torch': str(torch.__version__), 'numpy': np.__version__,
        'device': str(device), 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None}
    out = start_run(cfg, root, 'raw_train_'+tier, {'tier': tier, 'datasets': specs, 'environment': environment}, resume)
    save_json(out/'environment.json', environment)
    config = deepcopy(base); config['training'].update(cfg['raw_controls']['training_overrides'])
    config['training']['device'] = str(device)
    if tier == 'smoke':
        config['training'].update(epochs=1, patience=1, batches_per_epoch=1, batch_subjects=2,
                                 windows_per_state=2, validation_windows=2)
    save_json(out/'training_config.json', config)
    metrics, all_predictions = [], []
    try:
        for case in cfg['raw_controls']['cases']:
            for name in cfg['raw_controls']['models']:
                seed_outputs = []
                for fold in folds.itertuples():
                    for seed in seeds:
                        task = out/case/name/f'fold_{int(fold.fold):02d}_seed_{seed}'; task.mkdir(parents=True, exist_ok=True)
                        complete = task/'complete.json'
                        if complete.exists():
                            done = json.loads(complete.read_text())
                            for relative, digest in done['hashes'].items():
                                if file_sha256(task/relative) != digest: raise ValueError(f'Completed task modified: {task/relative}')
                            predictions = read_frame(task/done['predictions'])
                            print('resume', task, flush=True)
                        else:
                            attempt = task/('attempt-'+uuid4().hex[:8]); attempt.mkdir()
                            seed_everything(int(seed)+int(fold.fold))
                            factory = None
                            if name == 'pointwise':
                                factory = lambda n, indices: matched_control(n, 'pointwise', config['model'])
                            result = train_fold(windows[case], metadata[case], int(fold.fold), fold.heldout_subject,
                                                config, attempt, device, training_seed=int(seed), model_factory=factory)
                            expected_split = {'train': str(fold.train_subjects).split('|'), 'validation': [fold.validation_subject],
                                              'test': [fold.heldout_subject]}
                            if result['split'] != expected_split: raise ValueError('Shadow training fold differs from stored source-subject fold')
                            predictions = result['predictions']; predictions.to_csv(attempt/'predictions.csv', index=False)
                            result['history'].to_csv(attempt/'history.csv', index=False)
                            save_json(attempt/'fit.json', {k: result[k] for k in ['split', 'best_epoch', 'best_validation_loss', 'n_parameters']})
                            hashes = {str(p.relative_to(task)): file_sha256(p) for p in attempt.iterdir() if p.is_file()}
                            save_json(complete, {'hashes': hashes, 'predictions': str((attempt/'predictions.csv').relative_to(task))})
                        expected = metadata[case][metadata[case].subject == fold.heldout_subject]
                        if set(map(tuple, predictions[KEYS].to_numpy())) != set(map(tuple, expected[KEYS].to_numpy())):
                            raise ValueError('Shadow test key set changed')
                        if not predictions.merge(expected[KEYS+['label']], on=KEYS, validate='one_to_one', suffixes=('', '_expected')).eval('label == label_expected').all():
                            raise ValueError('Shadow label association changed')
                        metric = evaluate_raw_predictions(predictions, metadata[case], case)
                        metrics.append({**metric, 'case': case, 'model': name, 'fold': int(fold.fold), 'seed': int(seed)})
                        seed_outputs.append((int(seed), predictions))
                        pd.DataFrame(metrics).to_csv(out/'per_fold_metrics.csv', index=False)
                        print('finished', case, name, fold.fold, seed, metric['window_auc'], flush=True)
                by_seed = [(int(seed), pd.concat([p for s, p in seed_outputs if s == seed], ignore_index=True)) for seed in seeds]
                combined, ensemble = ensemble_seed_predictions(by_seed)
                folder = out/case/name
                combined.to_csv(folder/'seed_predictions.csv', index=False); ensemble.to_csv(folder/'window_predictions.csv', index=False)
                all_predictions.append(ensemble.assign(case=case, model=name))
                if tier == 'formal':
                    tables = [aggregate(calibrate(ensemble, method)).assign(calibration=method) for method in ['raw', 'rank', 'center']]
                    pd.concat(tables).to_csv(folder/'state_predictions.csv', index=False)
        passed, details = diagnostic_gate(metrics, cfg) if tier != 'smoke' else (False, [])
        pd.concat(all_predictions).to_csv(out/'window_predictions.csv', index=False)
        finish_run(out, {'stage': 'raw_training', 'tier': tier, 'n_fits': len(metrics), 'diagnostic_gate_pass': passed,
            'gate_details': details, 'prepared_run': str(prepared), 'smoke_only': tier == 'smoke',
            'scope': 'Known-signal shadow task, not new evidence of real fatigue increment or external generalization',
            'supervision': 'BCE only with unchanged full/pointwise architecture; production optimizer/budget/early stop reused',
            'formal_gate_warning': 'Passing diagnostic checks only permits larger diagnostic replication; not a scientific positive claim'})
    except BaseException as error:
        save_json(out/'failure.json', {'error': f'{type(error).__name__}: {error}', 'resume_allowed': True})
        lock = json.loads((out/'protocol_lock.json').read_text()); lock['status'] = 'failed'; save_json(out/'protocol_lock.json', lock)
        raise
    return out
