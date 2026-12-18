import numpy as np
import pytest
from eog_controls.feedback import holm_adjust, exact_method_swap
from eog_controls.feedback_audit import known_structure


def test_holm_preserves_input_order_and_is_monotone():
    assert holm_adjust([.04, .01, .2]).tolist() == pytest.approx([.08, .03, .2])
    with pytest.raises(ValueError): holm_adjust([float('nan')])


def test_identical_methods_have_exact_one_sided_p_one():
    x = np.array([[0., 1.], [.5, .6], [1., 0.]])
    p, draws = exact_method_swap(x, x)
    assert p == 1. and len(draws) == 8 and np.all(draws == 0.)


def test_exact_method_swap_distribution_is_symmetric():
    a = np.array([[0., 1.], [.4, .7], [.7, .8]])
    b = np.array([[.8, .2], [.3, .1], [.5, .6]])
    _, draws = exact_method_swap(a, b)
    assert np.allclose(np.sort(draws), np.sort(-draws))


def test_analytic_control_has_known_positive_definite_covariance():
    cov, load, phi = known_structure({'loading': .82, 'entropy_loading': .962, 'factor_correlation': .25})
    assert np.allclose(np.diag(cov), 1.)
    assert np.linalg.eigvalsh(cov).min() > 0
    assert cov[4, 5] == pytest.approx(.962**2)
    assert np.diag(load@phi@load.T).mean() > .6
