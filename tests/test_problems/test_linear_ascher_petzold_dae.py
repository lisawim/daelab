import logging
import numpy as np
import pytest
import re

from daelab.impl.base.datatypes.semiexplicit import SemiexplicitArray
from daelab.impl.base.errors.errors import NewtonError
from daelab.impl.problems.linear_ascher_petzold_dae import LinearAscherPetzoldDAE


def u_of(problem, x, z):
    arr = problem.dtype_u(problem.init)
    arr[:] = (x, z)
    return arr


def make_problem_with_newton_params(
    newton_tol=1e-13, newton_maxiter=10, stop_at_maxiter=False
):
    problem = LinearAscherPetzoldDAE(
        newton_tol=newton_tol,
        newton_maxiter=newton_maxiter,
        stop_at_maxiter=stop_at_maxiter,
    )
    return problem


def fake_solve(dg, g):
    return np.full(3, np.nan)


def test_attributes_are_initialized_by_default_after_instantiation():
    problem = LinearAscherPetzoldDAE()

    assert problem.dtype_u is SemiexplicitArray, (
        "dtype_u is not of SemiexplicitArray type."
    )
    assert problem.dtype_f is SemiexplicitArray, (
        "dtype_f is not of SemiexplicitArray type."
    )

    assert problem.nvars_diff == (2,), "nvars_diff is not set to (2,)!"
    assert problem.nvars_alg == (1,), "nvars_alg is not set to (1,)!"
    assert problem.dtype == float, "dtype is not set to float!"
    assert problem.init == (problem.nvars_diff, problem.nvars_alg, problem.dtype), (
        "init is not correctly set!"
    )
    assert problem.is_semiexplicit_dae, "is_semiexplicit_dae is not set to True!"
    assert problem.diff_index == 2, "diff_index is not initialized as two!"
    assert problem.t_span[1] < 2.0, "The equations are singular for t = 2.0!"
    assert problem.name == "Linear Ascher-Petzold DAE", (
        "name is not initialized as 'Ascher-Petzold'!"
    )


@pytest.mark.parametrize("t", np.random.uniform(0.0, 1.0, size=100))
def test_f_diff_returns_correct_rhs(t):
    """
    Checks if f_diff returns correct rhs, and also checks consistency of values.
    """
    problem = LinearAscherPetzoldDAE()

    x, z = (np.exp(t), np.exp(t)), -np.exp(t) / (2.0 - t)
    u = u_of(problem, x, z)

    expected = (np.exp(t), np.exp(t))
    np.testing.assert_allclose(problem.f_diff(u, t), expected, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("t", np.random.uniform(0.0, 1.0, size=100))
def test_f_alg_returns_zero(t):
    """
    Checks if f_alg is zero, and also checks consistency of values.
    """
    problem = LinearAscherPetzoldDAE()

    x, z = (np.exp(t), np.exp(t)), -np.exp(t) / (2.0 - t)
    u = u_of(problem, x, z)

    np.testing.assert_allclose(problem.f_alg(u, t), 0.0, rtol=0.0, atol=1e-14)


def test_solve_system_accurately_solves_the_node_system():
    prob = LinearAscherPetzoldDAE()
    t0 = 0.0
    u0 = prob.u_exact(t=t0)
    x0, z0 = u0

    u0, rhs = prob.dtype_u(prob.init), prob.dtype_u(prob.init)
    u0[:], rhs[:] = (x0, z0), (x0, z0)

    dt = 0.001
    u = prob.solve_system(factor=dt, u0=u0, t=t0, rhs=rhs)
    x, z = u

    u1 = prob.u_exact(t=t0 + dt)
    x1, z1 = u1
    np.testing.assert_allclose(x, x1, atol=0.01, rtol=0)
    np.testing.assert_allclose(z, z1, atol=0.5, rtol=0)


@pytest.mark.parametrize("stop_at_maxiter", [True, False])
def test_solve_system_handles_the_run_setting_stop_at_maxiter(caplog, stop_at_maxiter):
    prob = make_problem_with_newton_params(
        newton_maxiter=1, stop_at_maxiter=stop_at_maxiter
    )
    t0 = 0.0
    u0 = prob.u_exact(t=t0)
    x0, z0 = u0

    u0, rhs = prob.dtype_u(prob.init), prob.dtype_u(prob.init)
    u0[:], rhs[:] = (x0, z0), (x0, z0)

    dt = 0.001
    match = "Newton did not converge after 1 iterations, error is 0.0010."
    if stop_at_maxiter:
        with pytest.raises(Exception, match=match):
            prob.solve_system(factor=dt, u0=u0, t=t0, rhs=rhs)
    else:
        with caplog.at_level(logging.WARNING):
            prob.solve_system(factor=dt, u0=u0, t=t0, rhs=rhs)

        assert match in caplog.text


def test_solve_system_handles_correctly_if_nan_values_arise(monkeypatch):
    monkeypatch.setattr(np.linalg, "solve", fake_solve)

    prob = make_problem_with_newton_params(newton_maxiter=2)
    t0 = 0.0

    u_init = prob.u_exact(t0)
    x0, z0 = u_init

    u0, rhs = prob.dtype_u(prob.init), prob.dtype_u(prob.init)
    u0[:], rhs[:] = (x0, z0), (x0, z0)

    dt = 0.01
    match = "Newton computed infinite values after 2 iteration(s)."
    with pytest.raises(NewtonError, match=re.escape(match)):
        prob.solve_system(factor=dt, u0=u0, t=t0, rhs=rhs)


@pytest.mark.parametrize("t", [0.0, 0.5, 1.0])
def test_u_exact_returns_correct_solution(t):
    problem = LinearAscherPetzoldDAE()

    u = problem.u_exact(t)
    x, z = u

    np.testing.assert_allclose(x, (np.exp(t), np.exp(t)))
    np.testing.assert_allclose(z, -np.exp(t) / (2 - t))


@pytest.mark.parametrize("t", [0.0, 0.5, 1.0])
def test_f_returns_f_diff_and_f_alg(t):
    problem = LinearAscherPetzoldDAE()

    u = problem.u_exact(t)
    f = problem.f(u, t)
    f_diff = problem.f_diff(u, t)
    f_alg = problem.f_alg(u, t)

    assert type(f) is problem.dtype_f
    assert isinstance(f_diff, problem.dtype_diff)
    assert isinstance(f_alg, problem.dtype_alg)
    np.testing.assert_allclose(f.diff, f_diff)
    np.testing.assert_allclose(f.alg, f_alg)
    assert f.diff.shape == f_diff.shape == problem.nvars_diff
    assert f.alg.shape == f_alg.shape == problem.nvars_alg


@pytest.mark.parametrize("name", ["f_diff", "f_alg", "f"])
def test_rhs_methods_return_new_objects_and_leave_u_unchanged(name):
    problem = LinearAscherPetzoldDAE()
    u = u_of(problem, (1.0, 2.0), 0.5)
    diff_before, alg_before = u.diff.values.copy(), u.alg.values.copy()

    first, second = getattr(problem, name)(u, 0.5), getattr(problem, name)(u, 0.5)

    assert first is not second
    assert np.array_equal(u.diff.values, diff_before)
    assert np.array_equal(u.alg.values, alg_before)

    parts = (first.diff, first.alg) if name == "f" else (first,)
    for part in parts:
        assert not np.shares_memory(part.values, u.diff.values)
        assert not np.shares_memory(part.values, u.alg.values)

    first_part = first.diff if name == "f" else first
    second_part = second.diff if name == "f" else second
    first_part[0] = 1234.0
    assert second_part[0] != 1234.0
