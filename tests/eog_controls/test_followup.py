"""Scientific invariants and resumable follow-up execution."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from eog_controls.calibration_sensitivity import (
    reference_scores, split_reference, choose_reference, run_sensitivity,
)
from eog_controls.data import FEATURES

ROOT = Path(__file__).resolve().parents[2]


def prediction_fixture():
    return pd.DataFrame([
        {'subject': str(s), 'test': f'{s}-{label}', 'window_idx': i*3,
         'kss': 3+4*label, 'label': label, 'state': 'drowsy' if label else 'alert',
         'probability': .15+.65*label+.002*i+.01*s}
        for s in range(1, 6) for label in (0, 1) for i in range(12)
    ])


def test_reference_ecdf_ties_and_scores_do_not_require_labels():
    assert reference_scores([1, 2, 2, 3], [0, 1, 2, 3, 4], 'rank') == pytest.approx([0, .125, .5, .875, 1])
    assert reference_scores([1, 2, 3], [0, 4], 'center') == pytest.approx([-2, 2])
    with pytest.raises(ValueError): reference_scores([], [0], 'rank')


def test_reference_evaluation_are_disjoint_and_common_across_models():
    frame = prediction_fixture()
    evaluation, pool = split_reference(frame)
    a = set(map(tuple, evaluation[['subject', 'test', 'window_idx']].to_numpy()))
    b = set(map(tuple, pool[['subject', 'test', 'window_idx']].to_numpy()))
    assert not a & b and len(a | b) == len(frame)
    assert evaluation.groupby('subject').label.nunique().eq(2).all()
    chosen = choose_reference(pool, 8, .25, 22)
    assert chosen.groupby('subject').size().eq(8).all()
    assert chosen.groupby('subject').label.mean().eq(.25).all()
    pd.testing.assert_frame_equal(chosen, choose_reference(pool, 8, .25, 22))
    with pytest.raises(ValueError, match='reference windows'):
        choose_reference(pool, 100, .5, 22)


def test_sensitivity_real_workflow_marks_impossible_conditions(tmp_path):
    frame = prediction_fixture()
    filename = tmp_path/'predictions.csv'
    pd.concat([frame.assign(model='a'), frame.assign(model='b')]).to_csv(filename, index=False)
    cfg = yaml.safe_load((ROOT/'configs/eog_followup.yaml').read_text())
    cfg['output_root'] = str(tmp_path/'out')
    run = run_sensitivity(filename, cfg, ROOT, smoke=True)
    metrics = pd.read_csv(run/'metrics.csv')
    assert metrics.query("calibration == 'raw'").delta_vs_full_same_evaluation.abs().max() == 0
    a = metrics[metrics.model == 'a'].drop(columns='model').reset_index(drop=True)
    b = metrics[metrics.model == 'b'].drop(columns='model').reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert json.loads((run/'not_estimable.json').read_text())
    assert json.loads((run/'result.json').read_text())['smoke_test'] is True


def test_sensitivity_rejects_incomplete_model_window_set(tmp_path):
    frame = prediction_fixture()
    file = tmp_path/'bad.csv'
    pd.concat([frame.assign(model='a'), frame.iloc[1:].assign(model='b')]).to_csv(file, index=False)
    cfg = yaml.safe_load((ROOT/'configs/eog_followup.yaml').read_text())
    with pytest.raises(ValueError, match='identical windows'):
        run_sensitivity(file, cfg, ROOT, output_root=tmp_path/'out')


def test_encoder_is_permutation_invariant_and_has_matched_capacity():
    torch = pytest.importorskip('torch')
    from eog_controls.encoders import matched_control, parameter_count
    from eog_si_mset.model import SIMSET
    cfg = dict(variant='full', d_model=16, transformer_layers=1, attention_heads=2,
               ffn_dim=32, sequence_tokens=4, dropout=.2)
    torch.manual_seed(8)
    point = matched_control(3, 'pointwise', cfg).eval()
    six = matched_control(3, 'six_mlp', cfg)
    target = parameter_count(SIMSET(3, **cfg))
    for model in (point, six): assert .9 < parameter_count(model)/target < 1.1
    values = torch.randn(2, 3, 37)
    order = torch.randperm(37)
    a, b = point(values), point(values[:, :, order])
    assert torch.allclose(a['binary_logit'], b['binary_logit'], atol=1e-6)
    # Reversal keeps the classifier gradient, but reverses the representation gradient.
    from eog_si_mset.model import GradientReversal
    x = torch.ones(2, requires_grad=True)
    GradientReversal.apply(x, .3).sum().backward()
    assert x.grad.tolist() == pytest.approx([-.3, -.3])


def test_three_model_training_smoke_resume_and_tamper_rejection(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    from eog_controls import followup
    from eog_si_mset.data import paired_loso_folds
    original_train_fold = followup.train_fold
    torch.set_num_threads(1)
    meta = prediction_fixture().drop(columns='probability')
    rng = np.random.default_rng(13)
    features = pd.DataFrame(rng.normal(size=(len(meta), 6)), columns=FEATURES)
    joined = pd.concat([meta, features], axis=1)
    windows = rng.normal(size=(len(meta), 3, 64)).astype('float32')
    rows = []
    for i, subject in enumerate(sorted(meta.subject.unique())):
        split = paired_loso_folds(meta, subject, i+1)
        rows.append(dict(fold=i, heldout_subject=subject, validation_subject=split['validation'][0],
                         train_subjects='|'.join(split['train'])))
    bundle = {'joined': joined, 'deep': prediction_fixture(), 'folds': pd.DataFrame(rows)}
    base = yaml.safe_load((ROOT/'configs/eog_si_mset_v1_2.yaml').read_text())
    base['model'].update(d_model=16, transformer_layers=1, attention_heads=2, ffn_dim=32, sequence_tokens=4)
    monkeypatch.setattr(followup, 'audit', lambda *args: (bundle, deepcopy(base), windows, meta))
    cfg = followup.load_followup(ROOT/'configs/eog_followup.yaml', ROOT)
    cfg['output_root'] = str(tmp_path/'runs')
    cfg['device'] = 'cpu'
    controls = yaml.safe_load((ROOT/'configs/eog_matched_controls.yaml').read_text())
    run = followup.train_suite(cfg, controls, ROOT, smoke=True)
    assert json.loads((run/'result.json').read_text())['scientific_result'] is False
    outputs = pd.read_csv(run/'window_predictions.csv')
    assert set(outputs.model) == {'full', 'six_mlp', 'pointwise'}
    fit = next((run/'six_mlp').glob('fold*/attempt*/fit.json'))
    details = json.loads(fit.read_text())
    assert not set(details['split']['train']) & set(details['split']['test'])
    train_features = joined[joined.subject.isin(details['split']['train'])][FEATURES]
    assert details['scaler_mean'] == pytest.approx(train_features.mean().tolist())
    monkeypatch.setattr(followup, 'train_fold', lambda *a, **k: pytest.fail('Completed task was retrained'))
    assert followup.train_suite(cfg, controls, ROOT, resume=run, smoke=True) == run
    changed = deepcopy(cfg); changed['evaluation_seed'] += 1
    with pytest.raises(ValueError, match='Resume refused'):
        followup.train_suite(changed, controls, ROOT, resume=run, smoke=True)
    pred_file = next((run/'full').glob('fold*/attempt*/predictions.csv'))
    pred_file.write_text(pred_file.read_text()+'\n')
    with pytest.raises(ValueError, match='Modified completed task'):
        followup.train_suite(cfg, controls, ROOT, resume=run, smoke=True)
    # Exercise every fold, ensembling and statistical reporting with a small real
    # optimizer workload. This is synthetic verification, not research evidence.
    monkeypatch.setattr(followup, 'train_fold', original_train_fold)
    base['training'].update(epochs=1, patience=1, batches_per_epoch=1, batch_subjects=2,
                            windows_per_state=2, windows_per_intermediate=0,
                            validation_windows=2, replicate_seeds=[11, 12])
    cfg['bootstrap_iterations'] = 20
    full_run = followup.train_suite(cfg, controls, ROOT)
    assert json.loads((full_run/'training_status.json').read_text())['status'] == 'complete'
    assert len(pd.read_csv(full_run/'seed_metrics.csv')) == 18
    assert len(pd.read_csv(full_run/'window_predictions.csv')) == len(meta)*3
    assert len(json.loads((full_run/'contrasts.json').read_text())) == 6


def test_paired_reporting_does_not_claim_identical_models_are_superior(tmp_path):
    pytest.importorskip('torch')
    from eog_controls.followup import evaluate_suite
    cfg = yaml.safe_load((ROOT/'configs/eog_followup.yaml').read_text())
    cfg['bootstrap_iterations'] = 30
    frame = prediction_fixture()
    outputs = pd.concat([frame.assign(model=m) for m in ('full', 'six_mlp', 'pointwise')])
    evaluate_suite(outputs, tmp_path, cfg)
    contrasts = json.loads((tmp_path/'contrasts.json').read_text())
    assert len(contrasts) == 6 and all(c['delta_auc'] == 0 for c in contrasts)
    assert all(c['decision'] == 'inconclusive' for c in contrasts)
    assert not json.loads((tmp_path/'result.json').read_text())['both_primary_gates_pass']
