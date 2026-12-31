"""Frozen model bridge diagnostics; bridge subjects are never scored for fatigue AUC."""
import hashlib
import json
import numpy as np
import pandas as pd
import torch

from dual_factor.run_manifest import file_hash
from eog_si_mset.data import file_sha256, paired_loso_folds, split_indices
from eog_si_mset.model import SIMSET
from eog_si_mset.train import balanced_subject_indices, PairBatchGenerator, predict_indices, resolve_device
from .data import load_inputs, read_frame, KEYS
from .loss_1227 import locked, PRIOR
from .models import calibrate, aggregate
from .statistics import state_array, comparison_matrix
from .reference_1231 import rates, bootstrap, BOOT, SEED

BRIDGE = {'3','9','12','14'}
RECORD_HASH = 'f93e6088bd48b6882b669bb13800f31e22832adbf29eaae958d5bcff70617e67'
TOLERANCE = 1e-5


def bridge_rows(meta):
    rows = meta[meta.subject.isin(BRIDGE) & (meta.kss!=5) & (meta.window_idx%3==0)]
    groups = rows.groupby(['subject','test'])
    if (set(rows.subject)!=BRIDGE or len(groups)!=8 or not rows.label.isin([0,1]).all()
            or not groups.window_idx.apply(lambda x: sorted(x)==list(range(0,60,3))).all()):
        raise ValueError('Expected 160 locked bridge windows')
    return rows


def audit(root, out, metadata_only):
    _, controls = locked(root)
    prior = root/PRIOR
    lock = json.loads((prior/'protocol_lock.json').read_text())
    for name in ('data','protocol','model'):
        path = f'src/eog_si_mset/{name}.py'
        if file_hash(root/path)!=lock['files'][path]:
            raise ValueError('Model or preprocessing code changed: '+path)
    bundle = load_inputs(controls,root)
    meta = bundle['metadata']
    rows = bridge_rows(meta)
    rows[KEYS].to_csv(out/'bridge_keys.csv',index_label='cache_index')
    cfg = json.loads((prior/'full/training_config.json').read_text())
    t = cfg['training']
    files = sorted((prior/'full').glob('fold_*/complete.json'))
    if len(files)!=30 or hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()!=RECORD_HASH:
        raise ValueError('Historical completion list changed')
    tasks, evidence = [], []
    for fold in bundle['folds'].sort_values('fold').itertuples():
        i, held = int(fold.fold), fold.heldout_subject
        split = paired_loso_folds(meta,held,i+1)
        if (set(sum(split.values(),[])) & BRIDGE or split['validation']!=[fold.validation_subject]
                or split['train']!=fold.train_subjects.split('|')):
            raise ValueError('Bridge exposure or fold mismatch')
        train = meta.loc[split_indices(meta,split['train'])]
        generator = PairBatchGenerator(train,split['train'],t['batch_subjects'],
                                       t['windows_per_state'],t['windows_per_intermediate'])
        pool = np.unique(np.concatenate(list(generator.indices.values())))
        if not set(pool)<=set(train.index):
            raise ValueError('Training pool outside split')
        test = meta[(meta.subject==held)&(meta.window_idx%3==0)&(meta.label>=0)]
        for seed in t['replicate_seeds']:
            folder = prior/'full'/f'fold_{i:02d}_seed_{seed}'
            done = json.loads((folder/'complete.json').read_text())
            hashes = done['hashes']
            checkpoint, = [k for k in hashes if k.endswith('.pt')]
            for path,digest in hashes.items():
                if path == checkpoint and metadata_only:
                    continue
                if file_sha256(folder/path)!=digest:
                    raise ValueError('Artifact hash mismatch: '+str(folder/path))
            pred = folder/done['predictions']
            fit = json.loads(pred.with_name('fit.json').read_text())
            if fit['split']!=split or not read_frame(pred)[KEYS].equals(test[KEYS].reset_index(drop=True)):
                raise ValueError('Fit split or held-out keys changed')
            val = balanced_subject_indices(meta,fold.validation_subject,t['validation_windows'],
                                           np.random.default_rng(seed+100000+i))
            if set(meta.loc[val['indices'],'subject'])!={fold.validation_subject}:
                raise ValueError('Unexpected validation subjects')
            tasks.append((i,held,seed,folder/checkpoint,test.index.to_numpy(),pred))
            evidence.append(dict(fold=i,held=held,seed=seed,training_pool=len(pool),
                                 validation=fold.validation_subject,checkpoint_sha256=hashes[checkpoint],
                                 weight_verified=not metadata_only))
    pd.DataFrame(evidence).to_csv(out/'audit.csv',index=False)
    return cfg, rows, tasks, bundle['cache_manifest']['windows_sha256']


def estimate(matrix):
    centered = matrix-matrix.mean(axis=0)
    bias = centered.mean(axis=1)
    return bias, centered.sub(bias,axis=0)


def infer(model, windows, indices, device, reference=None):
    prob,_ = predict_indices(model,windows,indices,device,device.type=='cuda')
    if not np.isfinite(prob).all() or not ((prob>=0)&(prob<=1)).all():
        raise ValueError('Invalid probability')
    if reference is not None:
        error = float(np.max(np.abs(prob-reference)))
        if not np.isfinite(error) or error>TOLERANCE:
            raise ValueError(f'Historical test replay mismatch {error}')
        return error
    p = np.clip(prob.astype(float),1e-8,1-1e-8)
    return np.log(p/(1-p))


def summarize(predictions, baseline, out):
    if (len(predictions)!=4800 or predictions.duplicated(['fold','seed']+KEYS).any()
            or not predictions.groupby(['fold']+KEYS).size().eq(3).all()):
        raise ValueError('Incomplete bridge predictions')
    fused = predictions.groupby(['fold']+KEYS).logit.mean()
    matrix = fused.groupby(['fold','subject','test']).mean().groupby(['fold','subject']).mean().unstack()
    if matrix.shape!=(10,4) or not np.isfinite(matrix.values).all():
        raise ValueError('Expected 10 x 4 bridge matrix')
    matrix.to_csv(out/'matrix.csv')
    (matrix.max()-matrix.min()).to_csv(out/'ranges.csv',header=['range'])
    offsets,residual = estimate(matrix)
    residual.to_csv(out/'interaction.csv')
    biases = pd.DataFrame({'all':offsets})
    for subject in matrix:
        biases['drop_'+str(subject)] = estimate(matrix.drop(columns=subject))[0]
    mapping = predictions[['fold','held']].drop_duplicates().set_index('fold').held
    if len(mapping)!=10 or mapping.nunique()!=10 or set(mapping)!=set(baseline.subject):
        raise ValueError('Non-bijective fold to test mapping')
    biases.assign(held=mapping).to_csv(out/'bias.csv')
    raw, ids = state_array(aggregate(calibrate(baseline,'raw')))
    before = comparison_matrix(raw)
    if before.mean()!=.72:
        raise ValueError('Frozen Full raw AUC mismatch')
    rows, states = [], []
    counts = np.random.default_rng(SEED+1).multinomial(10,[.1]*10,size=BOOT)
    for condition in ['raw','rank',*biases]:
        if condition in ('raw','rank'):
            values,_ = state_array(aggregate(calibrate(baseline,condition)),ids)
        else:
            shifts = biases[condition].rename(index=mapping.to_dict()).loc[ids].to_numpy()
            values = raw-shifts[:,None]
        grid = comparison_matrix(values)
        if not np.array_equal(before.diagonal(),grid.diagonal()):
            raise ValueError('Unexpected within-subject change')
        low,high = np.quantile(bootstrap(grid-before,counts)[:,2],[.025,.975])
        within,cross,auc = rates(grid)
        rows.append(dict(condition=condition,within=within,cross=cross,auc=auc,
                         delta_auc=auc-before.mean(),low=low,high=high))
        states.extend(dict(condition=condition,subject=s,alert=a,drowsy=b)
                      for s,(a,b) in zip(ids,values))
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(states).to_csv(out/'states.csv',index=False)
    return rows[2]


def experiment(root,out,stage):
    cfg,rows,tasks,tensor_hash = audit(root,out,stage=='metadata')
    summary = dict(prior=PRIOR,bridge_windows=len(rows),tasks=len(tasks),tensor_sha256=tensor_hash,
                   audit_scope='hashed splits, training candidate pool, reconstructed validation; no historical per-batch log',
                   preprocessing='record-local median/MAD; not online',inferred=0)
    if stage=='metadata':
        return summary
    tensor = root/cfg['data']['cache_dir']/'windows.npy'
    if file_sha256(tensor)!=tensor_hash:
        raise ValueError('Historical tensor mismatch')
    windows = np.load(tensor,mmap_mode='r',allow_pickle=False)
    if windows.shape!=(2047,3,3840) or not np.isfinite(windows[rows.index]).all():
        raise ValueError('Bad tensor shape or bridge values')
    device = resolve_device('cuda')
    summary.update(torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0))
    if stage=='audit':
        return summary
    predictions, checks = [], []
    for fold,held,seed,checkpoint,indices,pred in (tasks[:1] if stage=='smoke' else tasks):
        model = SIMSET(n_subjects=8,**cfg['model']).to(device)
        model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True),strict=True)
        error = infer(model,windows,indices,device,read_frame(pred).probability.to_numpy())
        checks.append(dict(fold=fold,seed=seed,max_probability_error=error))
        z = infer(model,windows,rows.index.to_numpy(),device)
        predictions.append(rows[KEYS].assign(fold=fold,held=held,seed=seed,logit=z))
        print(f'fold={fold} seed={seed} replay_error={error:.3g}',flush=True)
    frame = pd.concat(predictions,ignore_index=True)
    frame.to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'replay.csv',index=False)
    summary.update(inferred=len(checks),tolerance=TOLERANCE)
    if stage=='bridge':
        summary['adjusted'] = summarize(frame,read_frame(root/PRIOR/'full/window_predictions.csv'),out)
    return summary
