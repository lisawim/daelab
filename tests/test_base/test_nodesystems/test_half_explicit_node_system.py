import numpy as np
import pytest

from daelab.impl.base.node_solvers.node_solvers import (
    LinearDirectSolve,
    fd_jacobian,
)
from daelab.impl.base.nodesystems.half_explicit_node_systems import (
    HalfExplicitNodeSystem,
    HiddenConstraintNodeSystem,
)
from daelab.impl.problems.linear_ascher_petzold_dae import (
    LinearAscherPetzoldDAE,
)

T = 0.3


@pytest.fixture
def problem():
    return LinearAscherPetzoldDAE()


def _random_u(problem, seed):
    rng = np.random.default_rng(seed)
    u = problem.dtype_u(problem.init)
    u.diff[...] = rng.standard_normal(problem.nvars_diff)
    u.alg[...] = rng.standard_normal(problem.nvars_alg)
    return u


def _alg(problem, values):
    z = problem.dtype_alg(problem.init_alg)
    z[...] = values
    return z


def _half_explicit_system(problem, alpha=0.05):
    c = _random_u(problem, 1).diff
    y_prev = _random_u(problem, 2).diff
    return HalfExplicitNodeSystem(problem, T, T - 0.01, c, y_prev, alpha)


def test_half_explicit_state_is_explicit_step(problem):
    system = _half_explicit_system(problem)
    Z = _alg(problem, 0.7)

    u = system.state(Z)

    u_prev = system.state_prev(Z)
    expected = system.c[...] + system.alpha * problem.f_diff(
        u_prev, system.t_prev
    )[...]
    np.testing.assert_allclose(u.diff[...], expected)
    np.testing.assert_allclose(u_prev.alg[...], [0.7])


def test_half_explicit_residual_is_constraint_at_new_y(problem):
    system = _half_explicit_system(problem)
    Z = _alg(problem, 0.7)

    expected = problem.f_alg(system.state(Z), T).flat()

    np.testing.assert_allclose(system.residual(Z), expected)


@pytest.mark.parametrize("alpha", [1e-3, 0.05, 0.5])
def test_half_explicit_jacobian_matches_finite_differences(problem, alpha):
    system = _half_explicit_system(problem, alpha)
    Z = _alg(problem, 0.7)

    J = system.jacobian(Z)

    assert J.shape == (1, 1)
    np.testing.assert_allclose(J, fd_jacobian(system, Z), rtol=1e-6)


def test_half_explicit_system_is_solvable(problem):
    system = _half_explicit_system(problem)

    Z = LinearDirectSolve().solve(system, _alg(problem, 0.0))

    np.testing.assert_allclose(system.residual(Z), 0.0, atol=1e-12)


@pytest.mark.parametrize("t", [0.0, 0.37, 0.9])
def test_hidden_constraint_holds_for_exact_solution(problem, t):
    u = problem.u_exact(t)
    system = HiddenConstraintNodeSystem(problem, t, u.diff)

    np.testing.assert_allclose(system.residual(u.alg), 0.0, atol=1e-12)


def test_hidden_constraint_recovers_exact_z(problem, t=0.37):
    u = problem.u_exact(t)
    system = HiddenConstraintNodeSystem(problem, t, u.diff)

    z = LinearDirectSolve().solve(system, _alg(problem, 0.0))

    np.testing.assert_allclose(z[...], u.alg[...], rtol=1e-12)


def test_hidden_constraint_jacobian_matches_finite_differences(problem):
    system = HiddenConstraintNodeSystem(problem, T, _random_u(problem, 3).diff)
    z = _alg(problem, 0.4)

    np.testing.assert_allclose(
        system.jacobian(z), fd_jacobian(system, z), rtol=1e-6
    )
