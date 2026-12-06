"""Paired subject-state AUC and conditional Gaussian design sensitivity."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from sklearn.covariance import LedoitWolf


def state_array(frame, subjects=None):
    required = {'subject', 'label', 'score'}
    if not required.issubset(frame):
        raise ValueError('State predictions require subject, label, score')
    if frame.duplicated(['subject', 'label']).any():
        raise ValueError('Duplicate subject-state row')
    subjects = list(sorted(frame.subject.unique()) if subjects is None else subjects)
    pivot = frame.pivot(index='subject', columns='label', values='score')
    if set(pivot.columns) != {0, 1} or set(pivot.index) != set(subjects):
        raise ValueError('Paired states must match the exact subject set')
    values = pivot.loc[subjects, [0, 1]].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError('Missing or nonfinite paired state scores')
    return values, subjects


def comparison_matrix(values):
    values = np.asarray(values, float)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError('Expected finite n_subjects x [alert,drowsy] scores')
    diff = values[:, 1, None] - values[None, :, 0]
    return (diff > 0).astype(float) + .5 * (diff == 0)


def weighted_auc(matrix, counts):
    counts = np.asarray(counts, float)
    if counts.ndim == 1: counts = counts[None, :]
    if counts.shape[1] != len(matrix) or np.any(counts < 0) or np.any(counts.sum(axis=1) <= 0):
        raise ValueError('Invalid whole-person bootstrap weights')
    return np.sum((counts @ matrix) * counts, axis=1) / counts.sum(axis=1)**2


def paired_bootstrap(arrays, iterations, seed):
    if iterations < 2: raise ValueError('At least two bootstrap iterations required')
    sizes = {len(x) for x in arrays.values()}
    if len(sizes) != 1 or next(iter(sizes)) < 3:
        raise ValueError('All methods require the same >=3 paired subjects')
    n = next(iter(sizes))
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, np.full(n, 1/n), size=iterations)
    draws = {name: weighted_auc(comparison_matrix(x), counts) for name, x in arrays.items()}
    return pd.DataFrame(draws), counts


def paired_summary(deep, baseline, iterations, seed, ci_level=.95, min_delta=.05):
    draws, counts = paired_bootstrap({'deep': deep, 'baseline': baseline}, iterations, seed)
    draws['delta'] = draws.deep - draws.baseline
    tail = (1-ci_level)/2
    da, ba = comparison_matrix(deep).mean(), comparison_matrix(baseline).mean()
    ci = np.quantile(draws.delta, [tail, 1-tail]).tolist()
    result = {'deep_auc': float(da), 'baseline_auc': float(ba), 'delta_auc': float(da-ba),
              'deep_ci': np.quantile(draws.deep, [tail, 1-tail]).tolist(),
              'baseline_ci': np.quantile(draws.baseline, [tail, 1-tail]).tolist(),
              'delta_ci': ci, 'delta_ci_width': float(ci[1]-ci[0]),
              'n_subjects': len(deep), 'iterations': iterations,
              'numeric_gate_pass': bool(da-ba >= min_delta-1e-12 and ci[0] > 0),
              'decision': 'incremental_supported_exploratory' if da-ba >= min_delta-1e-12 and ci[0] > 0 else 'inconclusive',
              'scope': 'subject-case-mix uncertainty conditional on frozen fitted LOSO models; no refitting'}
    if ci[1] < 0: result['decision'] = 'baseline_higher_exploratory'
    return result, draws, counts


def finite_expected_auc(gap, covariance, n):
    """Expected empirical paired-state AUC, including diagonal within-person pairs."""
    cross_variance = covariance[0, 0] + covariance[1, 1]
    within_variance = cross_variance - 2*covariance[0, 1]
    if min(cross_variance, within_variance) <= 0: raise ValueError('Degenerate Gaussian covariance')
    return float((1-1/n)*norm.cdf(gap/np.sqrt(cross_variance)) + norm.cdf(gap/np.sqrt(within_variance))/n)


def gaussian_gap(target_auc, covariance, n):
    if not .01 < target_auc < .99: raise ValueError('Gaussian target AUC must be inside (0.01,0.99)')
    scale = np.sqrt(np.diag(covariance).sum())
    return brentq(lambda gap: finite_expected_auc(gap, covariance, n)-target_auc, -12*scale, 12*scale)


def template_covariance(deep, baseline):
    if deep.shape != baseline.shape or len(deep) < 3:
        raise ValueError('Power template needs matched paired scores')
    # Method-wise pooled scaling does not change either method's AUC.
    parts = []
    for values in [baseline, deep]:
        scale = values.std(ddof=0)
        if not np.isfinite(scale) or scale <= 1e-12: raise ValueError('Constant power template scores')
        parts.append((values-values.mean())/scale)
    x = np.column_stack(parts)
    fitted = LedoitWolf().fit(x)
    if np.linalg.eigvalsh(fitted.covariance_).min() <= 1e-12:
        raise ValueError('Degenerate between-person covariance; cannot simulate design power')
    return fitted.covariance_, float(fitted.shrinkage_)


def wilson_interval(successes, total, level=.95):
    z = norm.ppf((1+level)/2)
    p = successes/total
    denominator = 1+z*z/total
    center = (p+z*z/(2*total))/denominator
    half = z*np.sqrt(p*(1-p)/total+z*z/(4*total*total))/denominator
    return [float(center-half), float(center+half)]


def simulate_design(covariance, n, baseline_auc, delta, simulations, bootstrap_iterations,
                    seed, ci_level=.95, min_delta=.05, correlation_scale=1.):
    if simulations < 2 or bootstrap_iterations < 2 or n < 3 or not 0 <= correlation_scale <= 1:
        raise ValueError('Invalid power simulation settings')
    cov = np.asarray(covariance, float)
    cov = np.diag(np.diag(cov)) + correlation_scale*(cov-np.diag(np.diag(cov)))
    if cov.shape != (4, 4) or np.linalg.eigvalsh(cov).min() <= 0:
        raise ValueError('Power covariance must be positive definite 4x4')
    base_gap = gaussian_gap(baseline_auc, cov[:2, :2], n)
    deep_gap = gaussian_gap(baseline_auc+delta, cov[2:, 2:], n)
    mean = np.array([-base_gap/2, base_gap/2, -deep_gap/2, deep_gap/2])
    rng = np.random.default_rng(seed)
    tail = (1-ci_level)/2
    reject_positive = gate = rejects_two_sided = 0
    widths, estimated = [], []
    for _ in range(simulations):
        values = rng.multivariate_normal(mean, cov, size=n)
        base, deep = comparison_matrix(values[:, :2]), comparison_matrix(values[:, 2:])
        point = float(deep.mean()-base.mean())
        counts = rng.multinomial(n, np.full(n, 1/n), size=bootstrap_iterations)
        draws = weighted_auc(deep-base, counts)
        low, high = np.quantile(draws, [tail, 1-tail])
        reject_positive += low > 0
        rejects_two_sided += low > 0 or high < 0
        gate += point >= min_delta-1e-12 and low > 0
        widths.append(high-low); estimated.append(point)
    return {'n_subjects': n, 'target_baseline_auc': baseline_auc, 'target_delta_auc': delta,
            'correlation_scale': correlation_scale, 'simulations': simulations, 'inner_bootstrap_iterations': bootstrap_iterations,
            'positive_detection_probability': reject_positive/simulations,
            'positive_detection_mc_ci': wilson_interval(reject_positive, simulations),
            'combined_gate_probability': gate/simulations,
            'combined_gate_mc_ci': wilson_interval(gate, simulations),
            'two_sided_rejection_probability': rejects_two_sided/simulations,
            'mean_estimated_delta': float(np.mean(estimated)), 'median_delta_ci_width': float(np.median(widths)),
            'seed': seed, 'baseline_gap': base_gap, 'deep_gap': deep_gap,
            'expected_finite_delta': finite_expected_auc(deep_gap, cov[2:,2:], n)-finite_expected_auc(base_gap, cov[:2,:2], n)}
