"""Locked reference experiment: common evaluation rows and paired reference draws."""
import numpy as np
import pandas as pd

from dual_factor.run_manifest import file_hash
from .calibration_1227 import SOURCE, DIGEST, MODELS
from .data import KEYS, validate_keys
from .models import calibrate

REPEATS = 1000
SEED = 2026123101
BOOT = 10000
METRICS = ('within', 'cross', 'auc')


def plan(frame, repeats=REPEATS):
    validate_keys(frame, 'frozen')
    if not frame.index.equals(pd.RangeIndex(len(frame))) or not frame.equals(frame.sort_values(KEYS)):
        raise ValueError('Require sorted integer row IDs')
    groups = frame.groupby(['subject', 'test'])
    if (len(groups) != 27 or frame.subject.nunique() != 10 or
            not groups.window_idx.apply(lambda s: list(s) == list(range(0,60,3))).all()
            or not groups.label.nunique().eq(1).all() or not frame.label.isin([0,1]).all()):
        raise ValueError('Expected 27 complete binary phase-zero recordings')
    rng = np.random.default_rng(SEED)
    def draw(pool, size):
        if len(pool) < size:
            raise ValueError('Insufficient reference windows; no backfill')
        return pool[rng.random((repeats,len(pool))).argsort(axis=1)[:,:size]]

    for subject, g in frame.groupby('subject'):
        pool = g[g.window_idx < 30]
        ev = g[g.window_idx >= 30]
        alert = pool.index[pool.label == 0].to_numpy()
        sleepy = pool.index[pool.label == 1].to_numpy()
        first = pool.index.to_numpy()[:10]
        yield subject, ev, dict(A=np.tile(first,(repeats,1)), B=draw(pool.index.to_numpy(),10),
                                C=draw(alert,10), D=np.hstack([draw(alert,5),draw(sleepy,5)]))


def scores(x, ref, method):
    if method == 'center':
        return x[None,:]-np.median(ref,axis=1)[:,None]
    # Mid-CDF, including ties. No state labels enter this transform.
    return ((ref[:,:,None]<x).sum(1)+.5*(ref[:,:,None]==x).sum(1))/ref.shape[1]


def pair_grid(states):
    delta = states[:,:,1,None]-states[:,None,:,0]
    return (delta > 0)*1. + .5*(delta == 0)


def rates(grids):
    n = grids.shape[-1]
    diag = np.trace(grids, axis1=-2, axis2=-1)
    total = grids.sum(axis=(-1,-2))
    return np.stack([diag/n, (total-diag)/(n*(n-1)), total/n**2], axis=-1)


def bootstrap(grid, counts):
    # Whole-person resampling: two copies of one original ID are NOT a cross pair.
    n = counts.sum(1)
    within = counts @ grid.diagonal() / n
    all_pairs = ((counts @ grid)*counts).sum(1)
    denom = n**2-(counts**2).sum(1)
    cross = np.divide(all_pairs-(counts**2) @ grid.diagonal(), denom,
                      out=np.full(len(n),np.nan), where=denom>0)
    return np.stack([within,cross,all_pairs/n**2],axis=1)


def experiment(root, out):
    if file_hash(root/SOURCE) != DIGEST:
        raise ValueError('Frozen prediction hash mismatch')
    data = pd.read_csv(root/SOURCE)
    def rows(name):
        return data[data.model == name].sort_values(KEYS).reset_index(drop=True)
    frame = rows('full')[KEYS+['label','kss','state']]
    splits = list(plan(frame))
    ids = [s for s,_,_ in splits]
    frame.assign(evaluation=frame.window_idx>=30).to_csv(out/'windows.csv',index_label='row_id')
    np.savez_compressed(out/'draws.npz',subjects=ids,**{
        arm:np.stack([refs[arm] for _,_,refs in splits]) for arm in 'ABCD'})
    counts = np.random.default_rng(SEED+1).multinomial(10,[.1]*10,size=BOOT)
    metrics, contrasts, flips, pairs, draws = [], [], [], [], []
    for model in MODELS:
        p = rows(model)
        if not p[frame.columns].equals(frame) or not p.probability.between(0,1).all():
            raise ValueError('Unmatched rows or invalid scores')
        logits = calibrate(p,'raw').logit.to_numpy()
        grids = {}
        for key in ['raw']+[m+'_'+a for m in ('rank','center') for a in 'ABCD']:
            states = []
            for subject, ev, refs in splits:
                x = logits[ev.index]
                values = np.broadcast_to(x,(REPEATS,len(x))) if key=='raw' else scores(
                    x,logits[refs[key[-1]]],key.split('_')[0])
                states.append(np.stack([values[:,ev.label.to_numpy()==k].mean(1) for k in (0,1)],1))
            array = np.stack(states,axis=1)
            if key.startswith('rank'):
                array = array.round(12)  # finite rational grid, guard arithmetic ties
            grid = grids[key] = pair_grid(array)
            draws.append(pd.DataFrame(rates(grid),columns=METRICS).assign(
                model=model,condition=key,repeat=np.arange(REPEATS)))
            metrics.append(dict(model=model,condition=key,**dict(zip(METRICS,rates(grid.mean(0))))))
        comparisons = [(key,'raw') for key in grids if key!='raw']
        for method in ('rank','center'):
            comparisons.extend([(method+'_B',method+'_A'),(method+'_D',method+'_C')])
        for left,right in comparisons:
            tag = dict(model=model,contrast=left+'-minus-'+right)
            delta = grids[left]-grids[right]
            avg = delta.mean(0)
            boot = bootstrap(avg, counts)
            for j,metric in enumerate(METRICS):
                low,high = np.nanquantile(boot[:,j],[.025,.975])
                q = np.quantile(rates(delta)[:,j],[.05,.5,.95])
                contrasts.append(dict(**tag,metric=metric,delta=rates(avg)[j],low=low,high=high,
                                      undefined=int(np.isnan(boot[:,j]).sum()),
                                      ref_p05=q[0],ref_p50=q[1],ref_p95=q[2]))
            for i,subject in enumerate(ids):
                v = delta[:,i,i]
                flips.append(dict(**tag,subject=subject,improved=int((v>0).sum()),
                                  worsened=int((v<0).sum()),mean_gain=v.mean()))
                pairs.extend(dict(**tag,drowsy=subject,alert=s,gain=avg[i,j]) for j,s in enumerate(ids))
    for key,records in [('metrics',metrics),('contrasts',contrasts),('same_subject',flips),('pairs',pairs)]:
        pd.DataFrame(records).to_csv(out/(key+'.csv'),index=False,float_format='%.12g')
    pd.concat(draws).to_csv(out/'draw_metrics.csv',index=False,float_format='%.12g')
    primary = next(r for r in contrasts if r['model']=='full' and r['metric']=='cross'
                   and r['contrast']=='rank_B-minus-rank_A')
    return dict(primary=primary,source=SOURCE,sha256=DIGEST,repeats=REPEATS,seed=SEED,
                bootstrap=BOOT,bootstrap_seed=SEED+1,subjects=ids,evaluation_windows=270)
