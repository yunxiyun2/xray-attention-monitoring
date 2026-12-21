"""Training-fold-only checkpoint gradient probes; no held-out tuning or optimizer steps."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from dual_factor.run_manifest import save_json
from eog_si_mset.data import file_sha256
from .data import FEATURES
from .next_round import historical_inputs, start_run, finish_run


def gradient_probe(model, values, batch, config, reversal_scale):
    import torch
    from eog_si_mset.train import compute_loss
    model.eval()
    parameters = [p for name, p in model.named_parameters() if 'head' not in name and p.requires_grad]
    if not parameters: raise ValueError('No shared encoder parameters')
    outputs = model(values, reversal_weight=reversal_scale)
    losses = compute_loss(outputs, batch, config, reversal_scale)
    def vector(loss):
        if not loss.requires_grad: return torch.zeros(sum(p.numel() for p in parameters), dtype=torch.float64)
        grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
        return torch.cat([(torch.zeros_like(p) if g is None else g).detach().flatten().cpu().double() for p, g in zip(parameters, grads)])
    weights = {'binary': config['training']['bce_weight'], 'ordinal': config['training']['ordinal_weight'],
               'pair': config['training']['pair_weight'], 'adversarial': 1.}
    gradients = {key: vector(losses[key])*weight for key, weight in weights.items()}
    total = vector(losses['total']); summed = sum(gradients.values())
    difference = float(torch.linalg.vector_norm(total-summed)/max(float(torch.linalg.vector_norm(total)), 1e-12))
    if not np.isfinite(difference) or difference > 1e-4:
        raise ValueError(f'Weighted component gradients do not reconstruct production total: {difference}')
    base = gradients['binary']; norm = float(torch.linalg.vector_norm(base))
    row = {'loss_'+key: float(loss.detach().cpu()) for key, loss in losses.items()}
    row.update(binary_gradient_norm=norm, reversal_scale=reversal_scale, gradient_sum_relative_error=difference)
    for key, g in gradients.items():
        if key == 'binary': continue
        gn = float(torch.linalg.vector_norm(g)); dot = float(torch.dot(base, g))
        row['gradient_norm_'+key] = gn
        row['norm_ratio_'+key] = gn/norm if norm > 1e-12 else None
        row['cosine_'+key] = dot/(norm*gn) if min(norm, gn) > 1e-12 else None
        row['relative_projection_'+key] = dot/(norm*norm) if norm > 1e-12 else None
    return row


def run_gradient_audit(cfg, root, resume=None, smoke=False):
    import torch
    from eog_si_mset.model import SIMSET
    from eog_si_mset.train import PairBatchGenerator, compute_loss, resolve_device, seed_everything
    from .encoders import matched_control
    root = Path(root); bundle, base = historical_inputs(cfg, root)
    tensor_path = root/base['data']['cache_dir']/'windows.npy'
    if file_sha256(tensor_path) != bundle['cache_manifest']['windows_sha256']: raise ValueError('Historical tensor hash mismatch')
    tensors = np.load(tensor_path, mmap_mode='r', allow_pickle=False)
    features = bundle['joined'][FEATURES].to_numpy(np.float32)
    if not bundle['joined'].feature_available.all(): raise ValueError('Historical six-indicator matrix incomplete')
    device = resolve_device(cfg['device']); gc = cfg['gradient_audit']; prior = root/cfg['historical_run']
    models = gc['models'][:1] if smoke else gc['models']
    folds = bundle['folds'][bundle['folds'].fold.isin(gc['folds'])].sort_values('fold')
    if smoke: folds = folds.iloc[:1]
    seeds = gc['seeds'][:1] if smoke else gc['seeds']
    tasks = []; anchors = {}
    for name in models:
        for fold in folds.itertuples():
            for seed in seeds:
                task = prior/name/f'fold_{int(fold.fold):02d}_seed_{seed}'
                done = json.loads((task/'complete.json').read_text())
                checkpoints = [(relative, digest) for relative, digest in done['hashes'].items() if relative.endswith('.pt')]
                if len(checkpoints) != 1: raise ValueError('Exactly one historical checkpoint required')
                checkpoint, digest = checkpoints[0]; path = task/checkpoint
                if file_sha256(path) != digest: raise ValueError(f'Historical checkpoint missing or modified: {path}')
                fit_path = path.parent/'fit.json'
                relative_fit = str(fit_path.relative_to(task))
                if file_sha256(fit_path) != done['hashes'][relative_fit]: raise ValueError('Historical fit metadata changed')
                anchors[str(path.relative_to(root))] = digest
                tasks.append((name, fold, int(seed), path, json.loads(fit_path.read_text())))
    out = start_run(cfg, root, 'gradient_audit', {'checkpoints': anchors, 'tensor': bundle['cache_manifest']['windows_sha256'],
        'smoke': smoke, 'environment': {'torch': str(torch.__version__), 'device': str(device), 'numpy': np.__version__,
            'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None}}, resume)
    rows = []
    try:
        for name, fold, seed, checkpoint, fit in tasks:
            task = out/f'{name}_fold_{int(fold.fold):02d}_seed_{seed}'; task.mkdir(exist_ok=True)
            if (task/'complete.json').exists():
                done = json.loads((task/'complete.json').read_text())
                if file_sha256(task/'batches.csv') != done['batches_sha256']: raise ValueError('Completed probe modified')
                if file_sha256(task/'sampled_training_keys.csv') != done['keys_sha256']: raise ValueError('Completed sampled keys modified')
                rows.extend(pd.read_csv(task/'batches.csv').to_dict('records')); continue
            config = json.loads((prior/name/'training_config.json').read_text())
            train_ids = str(fold.train_subjects).split('|')
            if fit['split'] != {'train': train_ids, 'validation': [fold.validation_subject], 'test': [fold.heldout_subject]}:
                raise ValueError('Historical checkpoint split differs from audited source-subject fold')
            seed_everything(seed+int(fold.fold))
            model = SIMSET(n_subjects=len(train_ids), **config['model']) if name == 'full' else matched_control(len(train_ids), name, config['model'])
            model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)); model.to(device)
            scale = config['training']['adversarial_weight']*min(1., fit['best_epoch']/config['training']['adversarial_warmup_epochs'])
            training_meta = bundle['metadata'][bundle['metadata'].subject.isin(train_ids)]
            generator = PairBatchGenerator(training_meta, train_ids, gc['batch_subjects'], gc['windows_per_state'], gc['windows_per_intermediate'])
            rng = np.random.default_rng(cfg['seed']+seed+int(fold.fold)); current = []; sampled = []
            for batch_index in range(1 if smoke else gc['batches_per_checkpoint']):
                batch = generator.sample(rng)
                selected = bundle['metadata'].loc[batch['indices']]
                if set(selected.subject)-set(train_ids): raise ValueError('Validation/test sample entered gradient probe')
                values = features[batch['indices']] if name == 'six_mlp' else np.asarray(tensors[batch['indices']])
                values = torch.as_tensor(values, dtype=torch.float32, device=device)
                targets = {key: torch.as_tensor(batch[key], device=device) for key in ['binary', 'kss', 'subject_code']}
                row = gradient_probe(model, values, targets, config, scale)
                row.update(model=name, fold=int(fold.fold), seed=seed, batch=batch_index, best_epoch=fit['best_epoch'])
                current.append(row)
                sampled.extend(selected.assign(batch=batch_index)[['batch', 'subject', 'test', 'window_idx', 'label']].to_dict('records'))
            pd.DataFrame(current).to_csv(task/'batches.csv', index=False); pd.DataFrame(sampled).to_csv(task/'sampled_training_keys.csv', index=False)
            save_json(task/'complete.json', {'batches_sha256': file_sha256(task/'batches.csv'),
                'keys_sha256': file_sha256(task/'sampled_training_keys.csv'), 'checkpoint_sha256': file_sha256(checkpoint)})
            rows.extend(current); pd.DataFrame(rows).to_csv(out/'batch_gradients.csv', index=False)
            print('gradient probe', name, fold.fold, seed, flush=True)
        frame = pd.DataFrame(rows); summaries = []
        for name, group in frame.groupby('model'):
            for component in ['ordinal', 'pair', 'adversarial']:
                cosine = group['cosine_'+component].dropna(); ratio = group['norm_ratio_'+component].dropna()
                summaries.append({'model': name, 'component': component, 'n_batches': len(group), 'n_nonzero_cosines': len(cosine),
                    'negative_cosine_fraction': float((cosine < 0).mean()) if len(cosine) else None,
                    'median_cosine': float(cosine.median()) if len(cosine) else None,
                    'median_norm_ratio': float(ratio.median()) if len(ratio) else None})
        save_json(out/'summary.json', summaries)
        finish_run(out, {'stage': 'gradient_audit', 'smoke_only': smoke, 'n_checkpoints': len(tasks), 'n_batches': len(frame),
            'scope': 'No optimizer steps; fixed checkpoint eval-mode probes on training subjects only',
            'adversarial_semantics': 'Production adversarial_weight sets GRL strength; subject-head CE has unit weight. Encoder gradient already contains reversal/scale; do not multiply twice',
            'limitations': ['Checkpoint probes are not training trajectories and omit stochastic dropout/noise/AMP',
                            'Negative cosine suggests local objective conflict, not proof of generalization harm',
                            'Use results to design a separately locked loss study, not to tune against existing test AUC']})
    except BaseException as error:
        save_json(out/'failure.json', {'error': f'{type(error).__name__}: {error}', 'resume_allowed': True})
        lock = json.loads((out/'protocol_lock.json').read_text()); lock['status'] = 'failed'; save_json(out/'protocol_lock.json', lock)
        raise
    return out
