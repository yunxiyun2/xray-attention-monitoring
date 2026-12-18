"""Positive structural controls and truthful historical provenance inventory."""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from scipy.stats import norm

from dual_factor.efa_closure import COLS, model, structural_bootstrap
from dual_factor.analysis.sampling import structural_correlation
from dual_factor.run_manifest import file_hash, save_json
from .statistics import wilson_interval
from .feedback import start, finish


def known_structure(scenario):
    loadings = np.zeros((6, 2))
    loadings[:4, 0] = np.array([1, -1, -1, -1])*scenario['loading']
    loadings[4:, 1] = scenario['entropy_loading']
    phi = np.array([[1., scenario['factor_correlation']], [scenario['factor_correlation'], 1.]])
    common = loadings @ phi @ loadings.T
    covariance = common + np.diag(1-np.diag(common))
    if np.linalg.eigvalsh(covariance).min() <= 0:
        raise ValueError('Known covariance must be positive definite')
    return covariance, loadings, phi


def synthetic_frame(template, scenario, rng):
    """Keep subject/record/window counts; Gaussian copula marginals are a sensitivity."""
    covariance, _, _ = known_structure(scenario)
    frames = []
    for _, record in template.groupby(['subject', 'test'], sort=True):
        record = record.sort_values('window_idx').copy()
        noise = rng.multivariate_normal(np.zeros(6), covariance, size=len(record))
        rho = scenario['ar1']
        for i in range(1, len(noise)):
            noise[i] = rho*noise[i-1] + np.sqrt(1-rho*rho)*noise[i]
        if scenario['empirical_marginals']:
            # Nonlinear marginals need not preserve Pearson covariance / exact factor structure.
            for j, name in enumerate(COLS):
                noise[:, j] = np.quantile(template[name], norm.cdf(noise[:, j]))
        record[COLS] = noise; frames.append(record)
    return pd.concat(frames, ignore_index=True)


def run_efa(cfg, root):
    root = Path(root); prior = root/cfg['efa_run']; out = start(cfg, root, 'efa')
    prior_models = json.loads((prior/'models.json').read_text())
    rows = []
    for key, fit in prior_models.items():
        if not isinstance(fit, dict) or 'proper' not in fit: continue
        rows.append({'source_key': key, 'n_indicators': len(fit['loadings']), 'factors': fit['factors'],
            'estimator': fit['estimator'], 'proper': fit['proper'], 'near_boundary': fit['near_boundary'],
            'offdiag_rmsr': fit['offdiag_rmsr'], 'df': fit['degrees_of_freedom'],
            'common_variance': fit['common_variance'], 'joint_pass': fit.get('joint_pass')})
    pd.DataFrame(rows).to_csv(out/'existing_model_comparisons.csv', index=False)
    closure_cfg = __import__('yaml').safe_load((prior/'config_used.yaml').read_text())
    template = pd.read_csv(prior/'phase_0_six.csv', dtype={'subject': str, 'test': str})
    if template.subject.nunique() != 14: raise ValueError('Expected 14-person EFA template')
    # 2/2 is a different four-indicator measurement model, not a six-indicator fit contest.
    subset_cols = ['FD', 'PSV', 'SE', 'GTE']
    r, _, _ = structural_correlation(template, subset_cols)
    subset = model(r, 2)
    save_json(out/'two_two_four_indicator_diagnostic.json', {'columns': subset_cols, 'fit': subset,
        'interpretation': 'Four indicators/two free EFA factors have negative df; not an identified alternative or comparable six-indicator baseline'})
    analytic, simulation_rows, summary = [], [], []
    for sidx, scenario in enumerate(cfg['efa']['scenarios']):
        covariance, loadings, phi = known_structure(scenario)
        for estimator in ['bounded_uls', 'direct_minres']:
            fitted = model(covariance, 2, estimator)
            analytic.append({'scenario': scenario['name'], 'estimator': estimator, 'fit': fitted,
                             'known_covariance': covariance, 'known_loadings': loadings, 'known_phi': phi})
        rng = np.random.default_rng(cfg['seed']+1000+sidx)
        for rep in range(cfg['efa']['simulations']):
            frame = synthetic_frame(template, scenario, rng)
            r, matrices, subjects = structural_correlation(frame, COLS)
            reference = model(r, 2, criteria=closure_cfg['structure']['criteria'])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                _, bootstrap = structural_bootstrap(matrices, subjects, reference,
                    {'iterations': cfg['efa']['bootstrap_iterations'], 'seed': cfg['seed']+2000+rep},
                    closure_cfg['structure']['criteria'])
            simulation_rows.append({'scenario': scenario['name'], 'replicate': rep,
                'proper': reference['proper'], 'joint_pass': reference['joint_pass'],
                'C5_pass': bootstrap['C5_pass'], 'interior_proper_fraction': bootstrap['interior_proper_fraction'],
                'bootstrap_joint_fraction': bootstrap['joint_fraction'], 'observed_SE_GTE_r': r[4, 5]})
            if (rep+1) % 25 == 0:
                print(f'EFA {scenario["name"]}: {rep+1}/{cfg["efa"]["simulations"]}', flush=True)
                pd.DataFrame(simulation_rows).to_csv(out/'simulation_draws.csv', index=False)
        group = [r for r in simulation_rows if r['scenario'] == scenario['name']]
        total = len(group)
        row = {'scenario': scenario['name'], 'n_subjects': 14, 'simulations': total,
               'inner_bootstrap_iterations': cfg['efa']['bootstrap_iterations'], 'generator': scenario,
               'mean_SE_GTE_r': float(np.mean([r['observed_SE_GTE_r'] for r in group]))}
        for field in ['proper', 'joint_pass', 'C5_pass']:
            count = sum(r[field] for r in group)
            row[field+'_probability'] = count/total; row[field+'_mc_ci'] = wilson_interval(count, total)
        summary.append(row)
    save_json(out/'analytic_positive_controls.json', analytic)
    save_json(out/'simulation_summary.json', summary)
    save_json(out/'input_fingerprints.json', {str(p.relative_to(root)): file_hash(p) for p in
        [prior/'models.json', prior/'phase_0_six.csv', prior/'config_used.yaml']})
    finish(out, {'stage': 'efa', 'scope': 'Conditional 14-subject structural recovery sensitivity; not exact power for observed indicators',
        'n_simulations': len(simulation_rows), 'analytic_positive_control_pass': all(r['fit']['joint_pass'] for r in analytic),
        'single_fit_vs_stability': 'joint_pass is single-fit criteria; C5 is nested whole-person bootstrap stability',
        'assumptions': ['Gaussian factor generator uses known 4/2 signs and separable factors',
                        'Subject/record/window counts match the phase-0 template; no new empirical subjects',
                        'High-entropy scenario approximates SE/GTE dependence via .962 loadings, AR(1)=.5 and empirical marginals',
                        'Empirical quantile transformation changes Pearson factor structure; a copula sensitivity, not known linear 4/2 truth',
                        'Nested bootstrap B=100 differs from historical B=2000; C5 MC stability is preliminary',
                        'No null-calibrated factor-count test; recovery probability is not a test power or proof of nonexistence',
                        'Three-factor/six-indicator df=0; four-indicator/two-factor df=-1; low residual alone cannot select them']})
    return out


def run_provenance(cfg, root):
    root = Path(root); prior = root/cfg['followup_run']; out = start(cfg, root, 'provenance')
    rows = []
    for p in sorted(prior.glob('*/fold_*_seed_*/complete.json')):
        record = json.loads(p.read_text())
        for relative, digest in record['hashes'].items():
            target = p.parent/relative
            exists = target.is_file()
            rows.append({'path': str(target.relative_to(root)), 'expected_sha256': digest, 'present': exists,
                         'current_sha256': file_hash(target) if exists else None,
                         'matches': file_hash(target) == digest if exists else False})
    pd.DataFrame(rows).to_csv(out/'training_artifact_inventory.csv', index=False)
    cache = root/'results/eog_si_mset/cache_v1'
    manifest = json.loads((cache/'manifest.json').read_text())
    prep_files = [root/'src/dual_factor/data/preprocess.py', root/'src/dual_factor/features/event_detection.py',
                  root/'src/dual_factor/features/indicators.py', root/'src/eog_si_mset/data.py', root/'scripts/prepare_eog_tensor.py',
                  root/'configs/eog_si_mset_v1_2.yaml']
    save_json(out/'current_preprocessing_fingerprints.json', {str(p.relative_to(root)): file_hash(p) for p in prep_files})
    feature_manifest = json.loads((root/'results/eog_matched_controls/features/20261206T093941Z-7a7c3615/manifest.json').read_text())
    save_json(out/'matched_extraction_hash_readback.json', [
        {'path': name, 'extraction_sha256': digest, 'current_sha256': file_hash(root/name),
         'matches_extraction': file_hash(root/name) == digest}
        for name, digest in feature_manifest['code_sha256'].items()])
    pt = [r for r in rows if r['path'].endswith('.pt')]
    mismatched = [r for r in rows if r['present'] and not r['matches']]
    tensor = cache/'windows.npy'
    finish(out, {'stage': 'provenance', 'completed_tasks': len(list(prior.glob('*/fold_*_seed_*/complete.json'))),
        'checkpoint_references': len(pt), 'missing_checkpoints': sum(not r['present'] for r in pt),
        'present_artifact_hash_mismatches': mismatched, 'tensor_present': tensor.is_file(),
        'tensor_hash_matches': file_hash(tensor) == manifest['windows_sha256'] if tensor.is_file() else None,
        'historical_preprocessing_only_hash_available': False,
        'interpretation': 'Current hashes establish current snapshot only; cannot backfill historical cache provenance',
        'server_action': 'Restore .pt and windows.npy from authorized server, verify exact saved hashes; no retraining to impersonate missing originals'})
    return out
