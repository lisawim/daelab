import numpy as np
import pytest

from daelab.impl.base.problems.semi_explicit_dae_problem import IMEXSplitting
from daelab.impl.problems.linear_stiff_dae import LinearStiffDAE


@pytest.mark.parametrize(
    "t, expected_diff, expected_alg",
    [
        (0.0, [1.0, 1.0, 0.0], [-1.0]),
        (1.0, [np.cos(1.0), np.exp(1.0), np.sin(1.0)], [-np.cos(1.0)]),
    ],
)
def test_exact_solution_returns_correct_values_at_a_time(
    t, expected_diff, expected_alg
):
    prob = LinearStiffDAE()
    u_ex = prob.u_exact(t)

    assert np.allclose(u_ex.diff.values, expected_diff, rtol=0.0, atol=1e-14)
    assert np.allclose(u_ex.alg.values, expected_alg, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize(
    "t, expected",
    [(0.0, [0.0, 1.0, 1.0]), (1.0, [-np.sin(1.0), np.exp(1.0), np.cos(1.0)])],
)
def test_f_diff_returns_exact_derivatives_at_a_time(t, expected):
    prob = LinearStiffDAE()
    u_ex = prob.u_exact(t)

    f_diff = prob.f_diff(u_ex, t)

    assert np.allclose(f_diff.values, expected, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("t", [(0.0), (1.0)])
def test_f_alg_is_zero_at_a_time(t):
    prob = LinearStiffDAE()
    u_ex = prob.u_exact(t)

    f_alg = prob.f_alg(u_ex, t)

    assert np.allclose(f_alg.values, 0.0, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize(
    "t, expected_diff_impl, expected_diff_expl",
    [
        (0.0, [0.0, 0.0, 0.0], [0.0, 1.0, 1.0]),
        (1.0, [0.0, 0.0, 0.0], [-np.sin(1.0), np.exp(1.0), np.cos(1.0)]),
    ],
)
def test_imex_parts_matches_for_a_given_state(
    t, expected_diff_impl, expected_diff_expl
):
    prob = LinearStiffDAE()
    u_ex = prob.u_exact(t)

    f_diff_impl = prob.f_diff_impl(u_ex, t)
    f_diff_expl = prob.f_diff_expl(u_ex, t)
    f_diff = prob.f_diff(u_ex, t)

    assert np.allclose(f_diff_impl.values, expected_diff_impl, rtol=0.0, atol=1e-14)
    assert np.allclose(f_diff_expl.values, expected_diff_expl, rtol=0.0, atol=1e-14)
    assert np.allclose(
        f_diff.values, f_diff_impl.values + f_diff_expl.values, rtol=0.0, atol=1e-14
    )


@pytest.mark.parametrize("factor", [0.1, 0.025, 0.005])
def test_solve_system_computes_solution_that_solves_implicit_equations(factor):
    prob = LinearStiffDAE()

    t = 0.37
    u_ex = prob.u_exact(t)
    rhs = prob.dtype_u(prob.init)
    rhs.diff[:] = (0.3, -1.2, 0.7)
    rhs.alg[:] = 0.0

    u = prob.solve_system(factor, u_ex, t, rhs)

    assert np.allclose(
        u.diff - factor * prob.f_diff(u, t), rhs.diff, rtol=0.0, atol=1e-13
    )
    assert np.allclose(prob.f_alg(u, t), 0.0, rtol=0.0, atol=1e-13)


def test_problem_supports_imex():
    prob = LinearStiffDAE()

    assert isinstance(prob, IMEXSplitting)
    assert prob.supports_imex is True
    assert prob.f_diff_impl is not None and prob.f_diff_expl is not None


@pytest.mark.parametrize("factor", [0.1, 0.025, 0.005])
def test_solve_system_imex_computes_solution_that_solves_implicit_equations(factor):
    prob = LinearStiffDAE()

    t = 0.37
    u_ex = prob.u_exact(t)
    rhs = prob.dtype_u(prob.init)
    rhs.diff[:] = (0.5, 3.0, 0.25)
    rhs.alg[:] = 0.0

    u = prob.solve_system_imex(factor, u_ex, t, rhs)

    assert np.allclose(
        u.diff - factor * prob.f_diff_impl(u, t), rhs.diff, rtol=0.0, atol=1e-13
    )
    assert np.allclose(prob.f_alg(u, t), 0.0, rtol=0.0, atol=1e-13)
