"""Auditable six-indicator closure diagnostics; never a CFA acceptance certificate."""
from pathlib import Path
from itertools import product
import hashlib
import json
import platform
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize, least_squares
from factor_analyzer import FactorAnalyzer
from factor_analyzer.rotator import Rotator
import yaml

from dual_factor.analysis.sampling import structural_correlation, person_correlations, select_nonoverlap
from dual_factor.analysis.cluster_bootstrap import aligned_loadings, criterion_values
from dual_factor.data.matrix_io import load_matrix
from dual_factor.analysis.paf import fit_paf

COLS = ['FD', 'PSV', 'SA', 'FN', 'SE', 'GTE']
DIRECTION = np.array([1, -1, -1, -1, 1, 1])


def save(path, value):
    def convert(v):
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, np.generic): return v.item()
        if isinstance(v, Path): return str(v)
        raise TypeError(type(v).__name__)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert, allow_nan=False))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model(r, factors, estimator='bounded_uls', criteria=None, bound=.005, tol=1e-6):
    """Check the implied oblique common covariance, not optimizer success alone."""
    r = np.asarray(r, float)
    n = len(r)
    off = np.tril_indices(n, -1)
    if estimator == 'bounded_uls':
        start = np.clip(1 / np.diag(np.linalg.inv(r)), bound, 1)
        fit = minimize(lambda psi: FactorAnalyzer._fit_uls_objective(psi, r.copy(), factors),
                       start, method='L-BFGS-B', bounds=[(bound, 1)] * n,
                       options={'maxiter': 1000, 'ftol': 1e-12})
        load = FactorAnalyzer._normalize_uls(fit.x, r.copy(), factors)
        optimization = {'success': bool(fit.success), 'message': str(fit.message),
                        'iterations': int(fit.nit), 'uniqueness_parameters': fit.x,
                        'optimizer_boundary': bool(np.any(fit.x <= bound + 1e-5))}
    elif estimator == 'direct_minres':
        vals, vecs = np.linalg.eigh(r)
        start = vecs[:, -factors:] * np.sqrt(np.maximum(vals[-factors:] - .2, 1e-8))
        fit = least_squares(lambda flat: (r - flat.reshape(n, factors) @ flat.reshape(n, factors).T)[off],
                            start.ravel(), max_nfev=1500, ftol=1e-10, xtol=1e-10, gtol=1e-10)
        load = fit.x.reshape(n, factors)
        optimization = {'success': bool(fit.success), 'message': str(fit.message), 'evaluations': int(fit.nfev)}
    else:
        raise ValueError('Unknown estimator')
    phi = np.eye(factors)
    if factors > 1:
        rot = Rotator(method='promax')
        load = rot.fit_transform(load)
        phi = rot.phi_
    common = load @ phi @ load.T
    h = np.diag(common)
    proper = bool(optimization['success'] and np.isfinite(common).all() and
                  np.all(h >= -tol) and np.all(h <= 1 + tol) and np.linalg.eigvalsh(phi).min() > tol)
    near_boundary = bool(np.any(1 - h < bound))
    residual = (r - common)[off]
    result = {'factors': factors, 'estimator': estimator, 'optimization': optimization,
              'proper': proper, 'near_boundary': near_boundary, 'loadings': load, 'phi': phi,
              'structure': load @ phi, 'communalities': h, 'implied_uniquenesses': 1 - h,
              'common_variance': float(h.mean()), 'offdiag_rmsr': float(np.sqrt(np.mean(residual ** 2))),
              'offdiag_max_residual': float(np.max(abs(residual))),
              'degrees_of_freedom': ((n - factors)**2 - (n + factors)) / 2}
    if factors == 2 and n == 6:
        # Label by group-average absolute loading. No arbitrary mixing of factors.
        f1 = int(np.argmax(np.abs(load[:4]).mean(axis=0)))
        order = [f1, 1 - f1]
        load = load[:, order]
        signs = np.sign([load[0, 0], load[4, 1]])
        signs[signs == 0] = 1
        load = load * signs
        phi = phi[np.ix_(order, order)] * np.outer(signs, signs)
        expected = np.array([0, 0, 0, 0, 1, 1])
        checks = criterion_values(load, phi, h, criteria)
        assignments = np.argmax(abs(load), axis=1)
        direction = np.sign(load[np.arange(6), expected]) == DIRECTION
        checks.update(proper=proper, interior=not near_boundary,
                      assignment=bool(np.array_equal(assignments, expected)), direction=bool(direction.all()))
        result.update(loadings=load, phi=phi, structure=load @ phi,
                      criteria=checks, assignment=assignments, direction_match=direction,
                      joint_pass=all(checks.values()))
    return result


def correlation_parts(parts):
    """Equal-person and equal-record correlation for array-only PA surrogates."""
    people = []
    for records in parts:
        mean = np.mean([x.mean(axis=0) for x in records], axis=0)
        variance = np.mean([((x - mean)**2).mean(axis=0) for x in records], axis=0)
        if np.any(variance <= 1e-20): raise ValueError('Degenerate PA input')
        people.append(np.mean([((x - mean).T @ (x - mean) / len(x)) for x in records], axis=0)
                      / np.sqrt(np.outer(variance, variance)))
    return np.mean(people, axis=0)


def parallel(frame, mode, iterations, percentile, seed, min_segment=8):
    parts, segments = [], []
    for identity, person in frame.groupby('subject', sort=True):
        records = []
        for test, record in person.groupby('test', sort=True):
            record = record.sort_values('window_idx')
            if mode == 'iid':
                records.append(record[COLS].to_numpy(float))
            else:
                breaks = record.window_idx.diff().ne(3).cumsum()
                for number, group in record.groupby(breaks):
                    if len(group) >= min_segment:
                        x = group[COLS].to_numpy(float)
                        records.append(x - x.mean(axis=0))
                        segments.append({'subject': identity, 'test': test, 'segment': int(number),
                                         'n_windows': len(x), 'first_window': int(group.window_idx.iloc[0])})
        if records: parts.append(records)
    if len(parts) < 10: raise ValueError('PA requires at least 10 contributing subjects')
    actual = np.linalg.eigvalsh(correlation_parts(parts))[::-1]
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(iterations):
        surrogate = []
        for records in parts:
            random_records = []
            for x in records:
                if mode == 'iid': random_records.append(rng.standard_normal(x.shape))
                else:
                    random_records.append(np.column_stack([np.roll(x[:, j], rng.integers(len(x))) for j in range(x.shape[1])]))
            surrogate.append(random_records)
        samples.append(np.linalg.eigvalsh(correlation_parts(surrogate))[::-1])
    reference = np.percentile(samples, percentile, axis=0)
    count = 0
    for observed, threshold in zip(actual, reference):
        if observed <= threshold: break
        count += 1
    return {'mode': mode, 'actual_eigenvalues': actual, 'random_eigenvalues': reference,
            'suggested_n_factors': count, 'iterations': iterations, 'percentile': percentile,
            'n_subjects': len(parts), 'n_records_or_segments': sum(len(x) for x in parts),
            'n_windows': sum(len(x) for person in parts for x in person), 'segments': segments}, np.asarray(samples)


def structural_bootstrap(matrices, identities, reference, cfg, criteria):
    rng = np.random.default_rng(cfg['seed'])
    rows, fits = [], []
    for b in range(cfg['iterations']):
        draw = rng.integers(len(matrices), size=len(matrices))
        fit = model(matrices[draw].mean(axis=0), 2, criteria=criteria)
        load, phi, congruence = aligned_loadings(np.asarray(reference['loadings']), fit['loadings'], fit['phi'])
        matches = np.argmax(abs(load), axis=1) == [0, 0, 0, 0, 1, 1]
        rows.append({'replicate': b, 'source_subjects': [identities[i] for i in draw], 'proper': fit['proper'],
                     'near_boundary': fit['near_boundary'], 'joint_pass': fit['joint_pass'],
                     'congruence': congruence, 'assignment_match': matches,
                     'loadings': load, 'phi': phi, 'communalities': fit['communalities']})
        if fit['proper'] and not fit['near_boundary']: fits.append(rows[-1])
        if (b + 1) % 250 == 0: print(f'bootstrap {b + 1}/{cfg["iterations"]}', flush=True)
    summary = {'iterations': len(rows), 'n_subjects': len(identities),
               'proper_fraction': np.mean([x['proper'] for x in rows]),
               'interior_proper_fraction': len(fits) / len(rows),
               'joint_fraction': np.mean([x['joint_pass'] for x in rows]),
               'assignment_probability_all_draws': dict(zip(COLS, np.mean([x['assignment_match'] & x['proper'] & (not x['near_boundary']) for x in rows], axis=0))),
               'interval_scope': 'conditional_on_proper_interior_replicates; failed draws count against acceptance',
               'C5_pass': False}
    if fits:
        loadings = np.array([x['loadings'] for x in fits])
        sorted_abs = np.sort(abs(loadings), axis=2)
        summary.update(primary_loading_ci=np.quantile(sorted_abs[:, :, -1], [.025, .975], axis=0).T,
                       cross_loading_ci=np.quantile(sorted_abs[:, :, -2], [.025, .975], axis=0).T,
                       factor_corr_ci=np.quantile([x['phi'][0, 1] for x in fits], [.025, .975]),
                       congruence_p5=np.quantile([x['congruence'] for x in fits], .05, axis=0))
        summary['C5_pass'] = bool(summary['interior_proper_fraction'] >= .95 and summary['joint_fraction'] >= .80
            and min(summary['assignment_probability_all_draws'].values()) >= .80
            and np.all(summary['primary_loading_ci'][:, 0] >= .50)
            and np.all(summary['cross_loading_ci'][:, 1] < .30)
            and np.all(abs(summary['factor_corr_ci']) < .70) and np.all(summary['congruence_p5'] >= .90))
    return rows, summary


def redundancy(frame):
    residuals, identities = [], []
    count_error = float(abs(frame.FN * 30 - np.rint(frame.FN * 30)).max())
    if count_error > 1e-8: raise ValueError('FN does not reconstruct integer event counts')
    for identity, person in frame.groupby('subject', sort=True):
        counts = person.groupby('test').test.transform('size').to_numpy(float)
        w = 1 / (person.test.nunique() * counts)
        design = np.column_stack([np.ones(len(person)), np.log(person.FN.to_numpy() * 30)])
        y = person[['SE', 'GTE']].to_numpy(float)
        beta = np.linalg.lstsq(design * np.sqrt(w[:, None]), y * np.sqrt(w[:, None]), rcond=None)[0]
        res = y - design @ beta
        cov = (res * w[:, None]).T @ res
        residuals.append(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]))
        identities.append(identity)
    r, _, _ = structural_correlation(frame, COLS)
    return {'SE_GTE_equal_subject_correlation': float(r[4, 5]),
            'SE_GTE_event_count_adjusted_mean_subject_correlation': float(np.mean(residuals)),
            'event_count_adjusted_by_subject': dict(zip(identities, residuals)),
            'FN_count_integer_max_error': count_error,
            'GTE_definition': 'H(current_grid,next_grid), joint entropy',
            'conditional_entropy_reconstructable': False,
            'raw_event_permutation_executed': False,
            'reason': 'Saved matrix lacks event sequences, current-only marginal entropy and saccade counts'}


def composite_validity(frame, cfg):
    records = []
    for identity, person in frame.groupby('subject', sort=True):
        x = person[COLS].to_numpy(float)
        counts = person.groupby('test').test.transform('size').to_numpy(float)
        w = 1 / (person.test.nunique() * counts)
        mean = w @ x
        z = (x - mean) / np.sqrt(w @ ((x - mean) ** 2))
        values = person[['subject', 'test', 'kss']].copy()
        values['drive'] = (z[:, :4] * DIRECTION[:4]).mean(axis=1)
        values['control_composite'] = z[:, 4:].mean(axis=1)
        values['global'] = (values.drive + values.control_composite) / 2
        records.extend(values.groupby(['subject', 'test', 'kss'], as_index=False)[['drive', 'control_composite', 'global']].mean().to_dict('records'))
    records = pd.DataFrame(records)
    deltas = []
    names = ['drive', 'control_composite', 'global']
    for identity, person in records.groupby('subject', sort=True):
        a, d = person[person.kss <= cfg['alert_max']], person[person.kss >= cfg['drowsy_min']]
        if len(a) and len(d):
            delta = d[names].mean() - a[names].mean()
            deltas.append({'subject': identity, **delta.to_dict(), 'alert_records': len(a), 'drowsy_records': len(d)})
    deltas = pd.DataFrame(deltas)
    x = deltas[names].to_numpy(float)
    rng = np.random.default_rng(cfg['seed'])
    draws = x[rng.integers(len(x), size=(cfg['iterations'], len(x)))].mean(axis=1)
    signs = np.array(list(product([-1, 1], repeat=len(x))))
    null = signs @ x / len(x)
    pvalues = (abs(null) >= abs(x.mean(axis=0)) - 1e-12).mean(axis=0)
    order = np.argsort(pvalues)
    adjusted = np.zeros(3)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(pvalues[order] * np.arange(3, 0, -1)))
    summary = {name: {'n_pairs': len(x), 'mean_drowsy_minus_alert': x[:, j].mean(),
                       'ci': np.quantile(draws[:, j], [.025, .975]),
                       'p_exact_signflip': pvalues[j], 'p_holm': adjusted[j],
                       'leave_one_subject_out_delta_range': [np.delete(x[:, j], i).mean() for i in range(len(x))]}
               for j, name in enumerate(names)}
    return records, deltas, summary


def run(config_path, root):
    root = Path(root)
    config_path = Path(config_path)
    cfg = yaml.safe_load(config_path.read_text())
    if cfg['structure']['columns'] != COLS or cfg['purpose'] != 'diagnostic_closure_not_CFA_acceptance':
        raise ValueError('Closure must use the six-indicator diagnostic protocol')
    out = root / cfg['output']['root']
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'decision.json').exists(): raise ValueError('Completed closure exists; use a new output directory')
    data, audit, quality = load_matrix(root / cfg['input']['path'], root / cfg['input']['source_config'])
    # Six-column complete cases, independently of exploratory SV/SDR.
    data['complete_case'] = data.valid & np.isfinite(data[COLS].to_numpy(float)).all(axis=1)
    audit['six_complete_rows'] = int(data.complete_case.sum())
    audit['raw_edf_available_at_configured_path'] = (root / 'data_public/DROZY').exists()
    save(out / 'data_audit.json', audit)
    quality.to_csv(out / 'quality_by_record.csv', index=False)
    save(out / 'manifest.json', {'purpose': cfg['purpose'], 'config_sha256': sha(config_path),
         'input_sha256': sha(root / cfg['input']['path']), 'source_config_sha256': sha(root / cfg['input']['source_config']),
         'analysis_sha256': sha(__file__), 'python': platform.python_version(), 'numpy': np.__version__,
         'pandas': pd.__version__, 'pilot_already_observed': True, 'teacher_accepted': False})
    (out / 'config_used.yaml').write_text(config_path.read_text())
    models, pa, pa_samples, redundancies, phases = {}, {}, {}, {}, {}
    for phase in cfg['windowing']['phases']:
        frame = select_nonoverlap(data, phase=phase)
        frame = frame[frame.complete_case].reset_index(drop=True)
        phases[phase] = frame
        frame[['subject', 'test', 'kss', 'window_idx', 'start_sec', 'end_sec', *COLS]].to_csv(out / f'phase_{phase}_six.csv', index=False)
        r, matrices, identities = structural_correlation(frame, COLS)
        for estimator in ['bounded_uls', 'direct_minres']:
            for k in [1, 2, 3]:
                key = f'phase_{phase}_{estimator}_{k}'
                models[key] = model(r, k, estimator, cfg['structure']['criteria'])
                models[key].update(n_subjects=len(identities), n_records=frame.groupby(['subject', 'test']).ngroups, n_windows=len(frame), correlation=r)
        try:
            old = fit_paf(r, 2)
            models[f'phase_{phase}_paf_2'] = {'status': 'converged', 'communalities': old.communalities}
        except ValueError as err:
            models[f'phase_{phase}_paf_2'] = {'status': 'failed', 'reason': str(err)}
        redundancies[str(phase)] = redundancy(frame)
        for mode in ['iid', 'record_centered_shift']:
            settings = cfg['parallel_analysis'] | {'seed': cfg['parallel_analysis']['seed'] + phase}
            key = f'phase_{phase}_{mode}'
            pa[key], pa_samples[key] = parallel(frame, mode=mode, **settings)
            print(key, 'factors', pa[key]['suggested_n_factors'], flush=True)
    save(out / 'models.json', models)
    save(out / 'parallel_analysis.json', pa)
    np.savez_compressed(out / 'parallel_analysis_draws.npz', **pa_samples)
    save(out / 'redundancy.json', redundancies)
    frame = phases[0]
    r, matrices, identities = structural_correlation(frame, COLS)
    rows, summary = structural_bootstrap(matrices, identities, models['phase_0_bounded_uls_2'], cfg['bootstrap'], cfg['structure']['criteria'])
    save(out / 'bootstrap_draws.json', rows)
    save(out / 'bootstrap_summary.json', summary)
    loo = []
    for i, identity in enumerate(identities):
        fit = model(np.delete(matrices, i, axis=0).mean(axis=0), 2, criteria=cfg['structure']['criteria'])
        loo.append({'excluded_subject': identity, **fit})
    save(out / 'leave_one_subject_out.json', loo)
    records, deltas, validity = composite_validity(frame, cfg['validity'])
    records.to_csv(out / 'composite_record_scores.csv', index=False)
    deltas.to_csv(out / 'composite_paired_subject_deltas.csv', index=False)
    save(out / 'composite_validity.json', validity)
    both_pass = all(models[f'phase_{phase}_{estimator}_2']['joint_pass'] for phase in phases for estimator in ['bounded_uls', 'direct_minres'])
    single_supported = all(models[f'phase_{phase}_bounded_uls_1']['proper'] and models[f'phase_{phase}_bounded_uls_1']['common_variance'] > .60
                           and np.min(abs(models[f'phase_{phase}_bounded_uls_1']['loadings'])) >= .50 for phase in phases)
    if both_pass and summary['C5_pass']:
        decision, reason = 'B', 'Numerical gates passed, but independent measurement validity and matched acceptance certificate are still required; not A'
    elif single_supported:
        decision, reason = 'B', 'Single factor requires its own stability and validity confirmation before C; not established here'
    else:
        decision, reason = 'B', 'Six-indicator two-factor evidence is not supported; no stable validated one- or three-factor alternative; measurement correction is required'
    save(out / 'decision.json', {'decision': decision, 'reason': reason, 'teacher_accepted': False,
         'latent_claim': 'not_established', 'numerical_two_factor_all_checks_pass': both_pass,
         'single_factor_point_checks_pass': single_supported, 'three_factor_df': models['phase_0_bounded_uls_3']['degrees_of_freedom'],
         'C5_pass': summary['C5_pass'], 'stop_current_indicator_rescue_iterations': True,
         'next_single_question': 'Does fatigue change transition organization after matching occupancy and event count?',
         'raw_event_validation': 'not_run_missing_EDF_and_event_sequences', 'SI_MSET': 'exploratory_only'})
    plot(out, models, pa)
    print('Completed:', out, 'decision', decision, flush=True)
    return out


def plot(out, models, pa):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, mode in zip(axes, ['iid', 'record_centered_shift']):
        entry = pa[f'phase_0_{mode}']
        x = np.arange(1, 7)
        ax.plot(x, entry['actual_eigenvalues'], 'o-', label='Observed')
        ax.plot(x, entry['random_eigenvalues'], 'o--', label='Null 95th percentile')
        ax.set(title=mode, xlabel='Component', ylabel='Eigenvalue', xticks=x)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'scree_parallel_analysis.png', dpi=200)
    fig.savefig(out / 'scree_parallel_analysis.pdf')
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, phase in zip(axes, range(3)):
        load = np.asarray(models[f'phase_{phase}_bounded_uls_2']['loadings'])
        im = ax.imshow(load, vmin=-1, vmax=1, cmap='RdBu_r', aspect='auto')
        for (i, j), val in np.ndenumerate(load): ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=9)
        ax.set(xticks=[0, 1], xticklabels=['Driver candidate', 'Entropy candidate'], yticks=range(6), yticklabels=COLS, title=f'Phase {phase}')
    fig.colorbar(im, ax=axes.tolist(), shrink=.8)
    fig.savefig(out / 'six_indicator_loadings.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
