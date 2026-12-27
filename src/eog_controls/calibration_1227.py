"""Paired decomposition of state AUC on locked DROZY predictions."""
from itertools import combinations
from math import factorial
import numpy as np
import pandas as pd

from dual_factor.run_manifest import file_hash, save_json
from .data import KEYS, read_frame, validate_keys
from .calibration_sensitivity import reference_scores, split_reference
from .models import calibrate, aggregate
from .statistics import comparison_matrix, paired_summary, state_array, weighted_auc

SOURCE = 'results/feedback_1216/controls/20261218T072646Z-0f19395b/window_predictions.csv'
DIGEST = '9ac379dead0a46937302d9f24d8c4b2e26e3097a396f0bf090557442467b2399'
MODELS = ('full', 'pointwise', 'six_mlp', 'six_lr')
SEED = 2026122701


def designs(frame):
    ordered = frame.sort_values(KEYS)
    yield 'batch', ordered, ordered
    evaluation, pool = split_reference(ordered)
    yield 'disjoint', evaluation, pool
    # Equal size on the SAME evaluation set; alert selection is oracle only.
    yield 'mixed10', evaluation, pool.groupby('subject').sample(n=10, random_state=SEED)
    yield 'alert10', evaluation, pool[pool.label == 0].groupby('subject').sample(n=10, random_state=SEED)
    position = ordered.groupby('subject').cumcount()
    for minutes in (5, 10, 15):
        mask = position < 2*minutes
        yield f'prefix{minutes}', ordered[~mask], ordered[mask]


def scores(evaluation, reference, method, batch):
    if batch:
        return calibrate(evaluation, method)
    result = evaluation.copy()
    for subject, group in evaluation.groupby('subject'):
        ref = reference.loc[reference.subject == subject, 'logit']
        result.loc[group.index, 'score'] = reference_scores(ref, group.logit, method)
    return result


def decompose(raw, other, ids):
    before, after = map(comparison_matrix, (raw, other))
    change = after-before
    rows = [dict(drowsy_subject=ids[i], alert_subject=ids[j], before=before[i,j],
                 after=after[i,j], change=change[i,j]) for i,j in zip(*np.nonzero(change))]
    return dict(improved=int((change > 0).sum()), worsened=int((change < 0).sum()),
                within_gain=float(change.trace()), cross_gain=float(change.sum()-change.trace())), rows


def bootstrap_support(n):
    # Enumerate multinomial count vectors, NOT equally likely compositions.
    bars = np.array(list(combinations(range(1, 2*n), n-1)))
    counts = np.diff(bars, axis=1, prepend=0, append=2*n)-1
    fact = np.array([factorial(i) for i in range(n+1)])
    mass = factorial(n)//fact[counts].prod(axis=1)
    assert mass.sum() == n**n
    return counts, mass


def exact_interval(raw, other, support):
    counts, mass = support
    delta = weighted_auc(comparison_matrix(other)-comparison_matrix(raw), counts)
    order = np.argsort(delta)
    return delta[order[np.searchsorted(mass[order].cumsum(), mass.sum()*np.array([.025,.975]))]]


def repeat_references(frame, name):
    ev, pool = split_reference(frame)
    rng = np.random.default_rng(SEED)
    groups = []
    for subject, group in ev.groupby('subject'):
        ref = pool[pool.subject == subject]
        groups.append((group.logit.to_numpy(), group.label.to_numpy(),
                       ref.logit.to_numpy(), ref.loc[ref.label == 0, 'logit'].to_numpy()))
    for repeat in range(100):
        refs = [(rng.choice(m,10,replace=False),rng.choice(a,10,replace=False)) for _,_,m,a in groups]
        for method in ('center','rank'):
            auc = []
            for k in (0,1):
                values = []
                for (logit, labels, _, _), pair in zip(groups, refs):
                    v = reference_scores(pair[k], logit, method)
                    values.append([v[labels == i].mean() for i in (0,1)])
                values = np.array(values)
                auc.append(comparison_matrix(values.round(12) if method == 'rank' else values).mean())
            yield dict(model=name, repeat=repeat, method=method, mixed=auc[0], alert=auc[1], delta=auc[1]-auc[0])


def analyze(root, out):
    if file_hash(root/SOURCE) != DIGEST:
        raise ValueError('Expected frozen December 18 predictions')
    data = read_frame(root/SOURCE)
    metrics, pairs, states, assignments, coverage, offsets, composition = [], [], [], [], [], [], []
    support = bootstrap_support(10)
    repeats = []
    influence = []
    expected = None
    for name in MODELS:
        frame = data[data.model == name].sort_values(KEYS).reset_index(drop=True)
        validate_keys(frame, name)
        keys = frame[KEYS+['label','state','kss']]
        if expected is None:
            expected = keys
        if not keys.equals(expected) or len(frame) != 540 or frame.subject.nunique() != 10:
            raise ValueError('Window or label mismatch')
        if not frame.groupby(['subject','test']).window_idx.apply(lambda x: list(x)==list(range(0,60,3))).all():
            raise ValueError('Prefix analysis requires complete 30s grid')
        frame = calibrate(frame, 'raw')
        repeats.extend(repeat_references(frame, name))
        matched = {}
        for design, ev, ref in designs(frame):
            if design != 'batch' and not ev.index.intersection(ref.index).empty:
                raise ValueError('Overlapping reference')
            complete = ev.groupby('subject').label.nunique().reindex(frame.subject.unique(), fill_value=0).eq(2)
            if name == 'full':
                coverage.append(dict(design=design, n_eval=len(ev), n_ref=len(ref), paired=int(complete.sum()),
                                     missing='|'.join(complete.index[~complete])))
                assignments.append(frame[KEYS+['label']].assign(design=design, evaluation=frame.index.isin(ev.index),
                                                               reference=frame.index.isin(ref.index)))
            if not complete.all():
                continue
            for method in ('raw','rank','center'):
                table = aggregate(scores(ev, ref, method, design == 'batch'))
                if method == 'rank' and design != 'batch':
                    table['score'] = table.score.round(12)
                tags = dict(model=name, design=design, method=method)
                states.append(table.assign(**tags))
                values, ids = state_array(table)
                if method == 'raw':
                    raw = values
                if design == 'batch':
                    for subject, (a,d) in zip(ids, values):
                        offsets.append(dict(**tags, subject=subject, midpoint=(a+d)/2, gap=d-a))
                if design == 'mixed10':
                    matched[method] = values
                if design == 'alert10':
                    comp, _, _ = paired_summary(values, matched[method], 2000, SEED)
                    composition.append(dict(model=name, method=method, alert_minus_mixed=comp['delta_auc'],
                                            low=comp['delta_ci'][0], high=comp['delta_ci'][1]))
                result, _, _ = paired_summary(values, raw, 2000, SEED)
                lo, hi = exact_interval(raw, values, support)
                counts, changes = decompose(raw, values, ids)
                if method != 'raw':
                    change = comparison_matrix(values)-comparison_matrix(raw)
                    for i, subject in enumerate(ids):
                        keep = np.arange(len(ids)) != i
                        influence.append(dict(**tags, omitted=subject,
                                              delta=change[np.ix_(keep,keep)].mean()))
                pairs.extend(dict(**tags, **row) for row in changes)
                metrics.append(dict(**tags, auc=result['deep_auc'], delta=result['delta_auc'],
                                    low=result['delta_ci'][0], high=result['delta_ci'][1], exact_low=lo, exact_high=hi, **counts,
                                    midpoint_sd=values.mean(axis=1).std(ddof=1),
                                    median_gap=np.median(values[:,1]-values[:,0])))
    out.mkdir(parents=True, exist_ok=True)
    repeat = pd.DataFrame(repeats)
    repeat.to_csv(out/'reference_draws.csv', index=False)
    quantiles = repeat.groupby(['model','method'])[['mixed','alert','delta']].quantile([.05,.5,.95])
    quantiles.index.names = ['model','method','quantile']
    quantiles.to_csv(out/'reference_quantiles.csv', float_format='%.6g')
    pd.DataFrame(influence).to_csv(out/'leave_one_out.csv', index=False)
    for filename, rows in [('metrics',metrics), ('changed_pairs',pairs), ('coverage',coverage),
                           ('offsets',offsets), ('alert_vs_mixed',composition)]:
        pd.DataFrame(rows).to_csv(out/(filename+'.csv'), index=False, float_format='%.12g')
    pd.concat(states).to_csv(out/'states.csv', index=False)
    pd.concat(assignments).to_csv(out/'windows.csv', index=False)
    save_json(out/'protocol.json', dict(source=SOURCE, sha256=DIGEST, seed=SEED, iterations=2000,
              unit='paired subject; fixed predictions', prefix='observed minutes by test ID; not wall time',
              alert10='oracle labels', rank='batch: pct; separate reference: mid-CDF'))
    print(pd.DataFrame(metrics).query("model == 'full'").to_string(index=False))
