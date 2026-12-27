from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eog_controls.calibration_1227 import bootstrap_support, exact_interval, analyze
from eog_controls.statistics import comparison_matrix

ROOT = Path(__file__).resolve().parents[2]


def test_exact_bootstrap_against_ordered_resampling():
    raw = np.array([[1,0],[3,4],[5,6],[0,2]])
    other = np.array([[1,1],[1,2],[2,3],[0,2]])
    delta = comparison_matrix(other)-comparison_matrix(raw)
    draws = [delta[np.ix_(i,i)].mean() for i in product(range(4), repeat=4)]
    np.testing.assert_allclose(exact_interval(raw, other, bootstrap_support(4)),
                               np.quantile(draws,[.025,.975],method='inverted_cdf'))


def test_calibration_reproduces_controls_and_keeps_cohort(tmp_path):
    analyze(ROOT, tmp_path)
    metrics = pd.read_csv(tmp_path/'metrics.csv')
    prior = pd.read_csv(ROOT/'results/feedback_1216/controls/20261218T072646Z-0f19395b/metrics.csv')
    batch = metrics.query("design == 'batch'").merge(prior, left_on=['model','method'],
                                                   right_on=['model','calibration'])
    assert len(batch) == 12
    np.testing.assert_allclose(batch.auc_x, batch.auc_y)
    np.testing.assert_allclose(100*metrics.delta, metrics.cross_gain+metrics.within_gain)
    coverage = pd.read_csv(tmp_path/'coverage.csv').set_index('design')
    assert set(metrics.design) == set(coverage.index[coverage.paired == 10])
    windows = pd.read_csv(tmp_path/'windows.csv').query("design != 'batch'")
    assert not (windows.reference & windows.evaluation).any()
    assert windows.query("design == 'alert10' and reference").label.eq(0).all()


def test_loss_smoke_resume(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    from eog_controls import followup, loss_1227
    from eog_controls.data import load_inputs
    from eog_si_mset.config import load_config
    torch.set_num_threads(1)
    cfg, controls = loss_1227.locked(ROOT)
    cfg.update(device='cpu', output_root=str(tmp_path))
    bundle = load_inputs(controls, ROOT)
    meta = bundle['metadata']
    windows = np.random.default_rng(2).normal(size=(len(meta),3,64)).astype('float32')
    base = load_config(ROOT/cfg['base_config'])
    base['model'].update(d_model=16,transformer_layers=1,attention_heads=2,ffn_dim=32,sequence_tokens=4)
    monkeypatch.setattr(followup, 'audit', lambda *args: (bundle,base,windows,meta))
    run = followup.train_suite(cfg, controls, ROOT, smoke=True, ablation=loss_1227)
    for arm in loss_1227.ARMS:
        probes = pd.read_csv(next((run/arm).glob('fold_*/attempt-*/probes.csv')))
        assert probes.binary_gradient_norm.gt(0).all()
        assert probes.gradient_norm_adversarial.gt(0).all() == (arm == 'without_pair')
        if arm == 'bce_only':
            assert probes.loss_total.eq(probes.loss_binary).all()
        if arm != 'without_adv':
            assert probes.gradient_norm_pair.eq(0).all()
    followup.train_suite(cfg, controls, ROOT, smoke=True, resume=run, ablation=loss_1227)
    next(run.glob('*/fold_*/attempt-*/probes.csv')).write_text('tampered')
    with pytest.raises(ValueError, match='Modified completed task'):
        followup.train_suite(cfg, controls, ROOT, smoke=True, resume=run, ablation=loss_1227)
