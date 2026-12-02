"""Known-covariance and weighting checks for the closure's scientific safeguards."""
import numpy as np
import pandas as pd
import pytest

from dual_factor.efa_closure import COLS, model, correlation_parts
from dual_factor.analysis.sampling import structural_correlation


@pytest.mark.parametrize('estimator', ['bounded_uls', 'direct_minres'])
def test_known_proper_two_factor_covariance_is_recovered(estimator):
    load = np.zeros((6, 2))
    load[:4, 0] = [.82, -.82, -.82, -.82]
    load[4:, 1] = .82
    phi = np.array([[1., .25], [.25, 1.]])
    corr = load @ phi @ load.T
    np.fill_diagonal(corr, 1.)
    result = model(corr, 2, estimator)
    assert result['proper']
    assert result['joint_pass']
    assert result['offdiag_rmsr'] < 1e-5
    assert result['common_variance'] == pytest.approx(.82**2, abs=2e-4)
    assert np.allclose(result['communalities'], np.diag(result['loadings'] @ result['phi'] @ result['loadings'].T))


def test_successful_optimizer_can_still_have_heywood_solution():
    # Positive definite observed correlation; its 1-factor algebraic solution
    # has h1^2 = .8*.8/.3 > 1. Numerical convergence must not certify it.
    corr = np.array([[1., .8, .8], [.8, 1., .3], [.8, .3, 1.]])
    assert np.linalg.eigvalsh(corr).min() > 0
    result = model(corr, 1, 'bounded_uls')
    assert result['optimization']['success']
    assert not result['proper']
    assert result['communalities'].max() > 1


def test_array_pa_retains_equal_person_equal_record_weighting():
    rng = np.random.default_rng(731)
    parts, frames = [], []
    for subject, lengths in enumerate([[12, 40], [20], [10, 11, 21]]):
        records = []
        for test, length in enumerate(lengths):
            x = rng.normal(size=(length, 6)) + rng.normal(size=6) * 3
            records.append(x)
            f = pd.DataFrame(x, columns=COLS)
            f['subject'], f['test'] = str(subject), str(test)
            frames.append(f)
        parts.append(records)
    reference, _, _ = structural_correlation(pd.concat(frames), COLS)
    assert np.allclose(correlation_parts(parts), reference)


def test_six_indicator_three_factor_fit_has_zero_degrees_of_freedom():
    corr = np.eye(6) * .6 + np.ones((6, 6)) * .4
    result = model(corr, 3)
    assert result['degrees_of_freedom'] == 0
