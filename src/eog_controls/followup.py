"""Resumable, fold-locked follow-up training and paired evaluation."""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import platform
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.preprocessing import StandardScaler

from dual_factor.run_manifest import file_hash, save_json
from eog_si_mset.config import load_config
from eog_si_mset.data import load_cache, paired_subjects, paired_loso_folds, file_sha256
from eog_si_mset.train import train_fold, seed_everything, resolve_device, ensemble_seed_predictions
from .data import FEATURES, KEYS, load_inputs, path, read_frame, validate_keys
from .encoders import matched_control, parameter_count
from .models import calibrate, aggregate, sample_weights
from .statistics import paired_summary, state_array, comparison_matrix

MODELS = ('full', 'six_mlp', 'pointwise', 'single_scale', 'no_adversarial', 'binary_only')


def load_followup(filename, root):
    cfg = yaml.safe_load(Path(filename).read_text())
    if cfg.get('protocol') != 'eog-followup-2026-12-06':
        raise ValueError('Unknown follow-up protocol')
    if cfg['noise_std'] != 0 or cfg['min_delta_auc'] != .05:
        raise ValueError('Frozen follow-up uses zero input noise and delta .05')
    if cfg['device'] not in ('cuda', 'cpu', 'mps') or cfg['bootstrap_iterations'] < 2:
        raise ValueError('Invalid follow-up device/bootstrap')
    if not cfg['models'] or len(set(cfg['models'])) != len(cfg['models']) or set(cfg['models'])-set(MODELS):
        raise ValueError('Invalid model list')
    c = cfg['calibration']
    if c['repeats'] < 1 or c['evaluation_every'] != 2 or any(n < 2 for n in c['sizes']):
        raise ValueError('Invalid calibration design')
    if any(not 0 < f < 1 for f in c['drowsy_fractions']):
        raise ValueError('Invalid calibration composition')
    return cfg


def audit(cfg, root, controls, need_features=False):
    bundle = load_inputs(controls, root)
    base = load_config(path(root, cfg['base_config']))
    # Freeze all historic preprocessing, folds and training settings except noise.
    for key in ('data', 'model', 'training'):
        if base[key] != bundle['deep_config'][key]:
            raise ValueError(f'Base {key} differs from frozen deep run')
    cache_dir = path(root, base['data']['cache_dir'])
    windows, metadata = load_cache(cache_dir)
    if file_sha256(cache_dir/'windows.npy') != bundle['cache_manifest']['windows_sha256']:
        raise ValueError('Tensor hash differs from frozen cache')
    if windows.ndim != 3 or windows.shape[1:] != (3, int(base['data']['target_fs']*base['data']['window_sec'])):
        raise ValueError('Unexpected EOG tensor dimensions')
    if not metadata[KEYS].equals(bundle['metadata'][KEYS]):
        raise ValueError('Tensor metadata order differs from audited metadata')
    if paired_subjects(metadata) != sorted(bundle['subjects']):
        raise ValueError('Paired cohort differs from frozen test cohort')
    for f in bundle['folds'].itertuples():
        split = paired_loso_folds(metadata, f.heldout_subject, int(f.fold)+1)
        if split['train'] != str(f.train_subjects).split('|') or split['validation'] != [f.validation_subject]:
            raise ValueError('Derived fold differs from stored historic fold')
    if need_features:
        if controls['data']['feature_mode'] != 'matched_exploratory':
            raise ValueError('six_mlp requires matched_exploratory features and verified extraction manifest')
        if not bundle['joined'].feature_available.all():
            raise ValueError('All cached feature rows must be available, including intermediate KSS')
    return bundle, base, windows, metadata


def fingerprint(cfg, controls, root, models, smoke):
    files = []
    for folder in ('src/eog_controls', 'src/eog_si_mset', 'src/dual_factor'):
        files.extend(sorted((Path(root)/folder).glob('*.py')))
    files.extend(sorted((Path(root)/'docs/superpowers/specs').glob('2026-12-06-eog-*.md')))
    files.extend([Path(root)/'scripts/run_eog_followup.py', path(root, cfg['base_config'])])
    for key in ('metadata', 'cache_manifest', 'feature_matrix', 'feature_manifest'):
        if controls['inputs'].get(key): files.append(path(root, controls['inputs'][key]))
    deep_run = path(root, controls['inputs']['deep_run'])
    files += [deep_run/name for name in ('config_used.yaml', 'folds.csv', 'window_predictions.csv', 'seed_predictions.csv')]
    return {'protocol': cfg['protocol'], 'config': cfg, 'controls_config': controls,
            'models': models, 'smoke_test': smoke,
            'files': {str(p.relative_to(root) if p.is_relative_to(root) else p): file_hash(p) for p in files}}


def assert_predictions(predictions, expected):
    validate_keys(predictions, 'trained predictions')
    if set(map(tuple, predictions[KEYS].to_numpy())) != set(map(tuple, expected[KEYS].to_numpy())):
        raise ValueError('Trained predictions differ from exact frozen test windows')
    merged = expected[KEYS+['kss', 'label', 'state']].merge(predictions, on=KEYS, validate='one_to_one', suffixes=('_expected', ''))
    if any(not np.array_equal(merged[c], merged[c+'_expected']) for c in ('kss', 'label', 'state')):
        raise ValueError('Trained labels differ from frozen test labels')
    if not np.isfinite(predictions.probability).all() or not predictions.probability.between(0, 1).all():
        raise ValueError('Nonfinite/out-of-range predictions')


def train_suite(cfg, controls, root, models=None, resume=None, smoke=False, *, ablation=None):
    root = Path(root)
    models = list(models or cfg['models'])
    allowed = MODELS if ablation is None else ablation.ARMS
    if not models or len(set(models)) != len(models) or set(models)-set(allowed):
        raise ValueError('Unknown or duplicate model')
    bundle, base, windows, metadata = audit(cfg, root, controls, 'six_mlp' in models)
    lock = fingerprint(cfg, controls, root, models, smoke)
    if resume:
        run = path(root, resume)
        if json.loads((run/'protocol_lock.json').read_text()) != lock:
            raise ValueError('Resume refused: input, source, config, models or smoke mode changed')
    else:
        run = path(root, cfg['output_root'])/'training'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8])
        run.mkdir(parents=True)
        save_json(run/'protocol_lock.json', lock)
    device = resolve_device(cfg['device'])
    environment = {'python': platform.python_version(), 'torch': str(torch.__version__),
                   'device': str(device), 'cuda': torch.version.cuda,
                   'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None}
    if (run/'environment.json').exists():
        if json.loads((run/'environment.json').read_text()) != environment:
            raise ValueError('Resume refused: runtime environment changed')
    else:
        save_json(run/'environment.json', environment)
    print(f'Run directory: {run}', flush=True)
    config = deepcopy(base)
    config['training']['noise_std'] = cfg['noise_std']
    config['training']['device'] = str(device)
    seeds = base['training']['replicate_seeds'][:1] if smoke else base['training']['replicate_seeds']
    folds = bundle['folds'].sort_values('fold').iloc[:1] if smoke else bundle['folds'].sort_values('fold')
    if smoke:
        config['training'].update(epochs=1, patience=1, batches_per_epoch=1, batch_subjects=2,
                                  windows_per_state=2, windows_per_intermediate=1, validation_windows=2)
    feature_values = bundle['joined'][FEATURES].to_numpy(np.float32)
    all_outputs, seed_metrics = [], []
    try:
        for name in models:
            seed_results = []
            model_cfg = deepcopy(config)
            model_cfg['model']['variant'] = name if name in ('single_scale', 'no_adversarial', 'binary_only') else 'full'
            if ablation is not None:
                model_cfg = ablation.arm_config(config, name)
                save_json(run/'validation_config.json', config)
            model_out = run/name
            model_out.mkdir(exist_ok=True)
            save_json(model_out/'training_config.json', model_cfg)
            for fold in folds.itertuples():
                for seed in seeds:
                    task = model_out/f'fold_{int(fold.fold):02d}_seed_{seed}'
                    task.mkdir(exist_ok=True)
                    done = task/'complete.json'
                    if done.exists():
                        record = json.loads(done.read_text())
                        for filename, digest in record['hashes'].items():
                            if file_hash(task/filename) != digest:
                                raise ValueError(f'Modified completed task: {task}/{filename}')
                        pred = read_frame(task/record['predictions'])
                        print(f'[resume] {name} fold={fold.fold} seed={seed}', flush=True)
                    else:
                        attempt = task/('attempt-'+uuid4().hex[:8])
                        attempt.mkdir()
                        seed_everything(int(seed)+int(fold.fold))
                        factory = None
                        details = {}
                        if name in ('six_mlp', 'pointwise'):
                            def factory(n_subjects, train_indices):
                                scaler = None
                                if name == 'six_mlp':
                                    scaler = StandardScaler().fit(feature_values[train_indices], sample_weight=sample_weights(metadata.iloc[train_indices]))
                                model = matched_control(n_subjects, name, model_cfg['model'],
                                                        None if scaler is None else scaler.mean_,
                                                        None if scaler is None else scaler.scale_)
                                details.update(parameters=parameter_count(model), train_indices_sha256=hashlib.sha256(np.asarray(train_indices).tobytes()).hexdigest(),
                                               scaler_mean=None if scaler is None else scaler.mean_.tolist(),
                                               scaler_scale=None if scaler is None else scaler.scale_.tolist())
                                return model
                        print(f'[train] {name} fold={fold.fold} subject={fold.heldout_subject} seed={seed}', flush=True)
                        options = {}
                        if ablation is not None:
                            options.update(validation_config=config, probe=ablation.make_probe(
                                windows, model_cfg, device, attempt, int(fold.fold), int(seed)))
                        result = train_fold(feature_values if name == 'six_mlp' else windows, metadata,
                                            int(fold.fold), fold.heldout_subject, model_cfg, attempt,
                                            device, training_seed=int(seed), model_factory=factory, **options)
                        pred = result['predictions']
                        assert_predictions(pred, bundle['deep'][bundle['deep'].subject.eq(fold.heldout_subject)])
                        result['history'].to_csv(attempt/'history.csv', index=False)
                        pred.to_csv(attempt/'predictions.csv', index=False)
                        save_json(attempt/'fit.json', {**details, 'parameters': result['n_parameters'], 'split': result['split'],
                                  'best_epoch': result['best_epoch'], 'best_validation_loss': result['best_validation_loss']})
                        hashes = {str(p.relative_to(task)): file_hash(p) for p in attempt.iterdir() if p.is_file()}
                        record = {'hashes': hashes, 'predictions': str((attempt/'predictions.csv').relative_to(task))}
                        save_json(done, record)
                    expected = bundle['deep'][bundle['deep'].subject.eq(fold.heldout_subject)]
                    assert_predictions(pred, expected)
                    seed_results.append((int(seed), pred))
            by_seed = []
            for seed in seeds:
                by_seed.append((int(seed), pd.concat([p for s, p in seed_results if s == seed], ignore_index=True)))
            combined, ensemble = ensemble_seed_predictions(by_seed)
            if not ensemble.n_seeds.eq(len(seeds)).all():
                raise ValueError('Incomplete ensemble')
            combined.to_csv(model_out/'seed_predictions.csv', index=False)
            ensemble.to_csv(model_out/'window_predictions.csv', index=False)
            if not smoke:
                for seed, predictions in combined.groupby('seed'):
                    for method in ('raw', 'rank', 'center'):
                        values, _ = state_array(aggregate(calibrate(predictions, method)))
                        seed_metrics.append({'model': name, 'seed': int(seed), 'calibration': method,
                                             'auc': float(comparison_matrix(values).mean())})
            all_outputs.append(ensemble.assign(model=name))
        outputs = pd.concat(all_outputs, ignore_index=True)
        outputs.to_csv(run/'window_predictions.csv', index=False)
        if not smoke:
            pd.DataFrame(seed_metrics).to_csv(run/'seed_metrics.csv', index=False)
            if ablation is None:
                evaluate_suite(outputs, run, cfg)
            else:
                ablation.evaluate(root, outputs, run, cfg)
        else:
            save_json(run/'result.json', {'status': 'smoke_only', 'scientific_result': False})
        save_json(run/'training_status.json', {'status': 'complete', 'smoke_test': smoke})
        return run
    except BaseException as error:
        save_json(run/'training_status.json', {'status': 'failed', 'error': f'{type(error).__name__}: {error}', 'resume_allowed': True})
        raise


def evaluate_suite(outputs, run, cfg):
    states, metrics = [], []
    for name, predictions in outputs.groupby('model'):
        for method in ('raw', 'rank', 'center'):
            table = aggregate(calibrate(predictions, method)).assign(model=name, calibration=method)
            values, _ = state_array(table)
            states.append(table)
            metrics.append({'model': name, 'calibration': method, 'auc': float(comparison_matrix(values).mean())})
    states = pd.concat(states, ignore_index=True)
    states.to_csv(run/'state_predictions.csv', index=False)
    pd.DataFrame(metrics).to_csv(run/'metrics.csv', index=False)
    contrasts = []
    names = set(outputs.model)
    if 'full' in names:
        for name in sorted(names-{'full'}):
            for method in ('raw', 'rank', 'center'):
                full, subjects = state_array(states[(states.model == 'full') & (states.calibration == method)])
                other, _ = state_array(states[(states.model == name) & (states.calibration == method)], subjects)
                result, draws, _ = paired_summary(full, other, cfg['bootstrap_iterations'], cfg['evaluation_seed'], min_delta=cfg['min_delta_auc'])
                result.update(reference='full', control=name, calibration=method,
                              family='primary' if name in ('six_mlp', 'pointwise') and method == 'rank' else 'secondary')
                contrasts.append(result)
                draws.to_csv(run/f'bootstrap_full_vs_{name}_{method}.csv', index=False)
    save_json(run/'contrasts.json', contrasts)
    primary = [r for r in contrasts if r['family'] == 'primary']
    save_json(run/'result.json', {'status': 'complete', 'scope': 'exploratory; previously observed cohort; fixed-model conditional bootstrap',
              'both_primary_gates_pass': len(primary) == 2 and all(r['numeric_gate_pass'] for r in primary),
              'n_primary_contrasts': len(primary), 'independent_confirmation': False})
    lines = ['# EOG 后续实验报告', '', '同一批已观察被试上的探索性结果；bootstrap 不重训模型。', '',
             '| 模型 | 校准 | AUC |', '|---|---|---:|']
    lines += [f"| {m['model']} | {m['calibration']} | {m['auc']:.3f} |" for m in metrics]
    lines += ['', '| 对照 | 校准 | ΔAUC | 95% CI | 判定 |', '|---|---|---:|---|---|']
    lines += [f"| {r['control']} | {r['calibration']} | {r['delta_auc']:+.3f} | [{r['delta_ci'][0]:+.3f}, {r['delta_ci'][1]:+.3f}] | {r['decision']} |" for r in contrasts]
    if 'baseline_hashes' in cfg:
        lines += ['', 'Full 为历史零噪声对照，Δ = Full − 消融。三项 rank 比较的单侧整人交换检验及 Holm 校正见 rank_tests.csv。',
                  '所有消融均为探索性分析；raw、center 为敏感性分析。各版本沿用 Full 复合验证损失选择检查点。']
    else:
        lines += ['', 'rank 为主分析；raw/center 与模块消融为次分析。两个主对照均通过才支持联合主张；',
              '单个对照未通过意味着证据不足，不证明两个模型等效。所有模型共享零输入噪声的新训练协议；',
              '历史 v1.2 结果不能替代这里的 full。pointwise 保留预处理速度信息，不能解释为完全无时间信息。']
    (run/'report.md').write_text('\n'.join(lines)+'\n')
