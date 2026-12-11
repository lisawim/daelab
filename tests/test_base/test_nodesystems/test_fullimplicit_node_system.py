import numpy as np
import pytest

from daelab.impl.base.datatypes.array import Array
from daelab.impl.base.node_solvers.node_solvers import (
    LinearDirectSolve,
    fd_jacobian,
)
from daelab.impl.base.nodesystems.fullimplicit_node_system import (
    FullimplicitNodeSystem,
)
from daelab.impl.base.nodesystems.semiexplicit_node_system import (
    SemiexplicitNodeSystem,
)
from daelab.impl.problems.linear_ascher_petzold_dae import (
    LinearAscherPetzoldDAE,
)
from daelab.impl.problems.linear_manufactured_dae import LinearManufacturedDAE
from daelab.impl.problems.linear_stiff_dae import LinearStiffDAE


ALPHA = 0.05
T = 0.3
PROBLEMS = [LinearManufacturedDAE, LinearStiffDAE, LinearAscherPetzoldDAE]


@pytest.fixture(params=PROBLEMS, ids=lambda cls: cls.__name__)
def problem(request):
    return request.param()


def _random(problem, seed):
    rng = np.random.default_rng(seed)
    u = problem.dtype_u(problem.init)
    u.diff[...] = rng.standard_normal(problem.nvars_diff)
    u.alg[...] = rng.standard_normal(problem.nvars_alg)
    return u


def _system(problem, alpha=ALPHA, seed=0):
    return FullimplicitNodeSystem(problem, T, _random(problem, seed), alpha)


# ---------------------------------------------------------------------------
# Fully implicit stub problem with plain Array (no diff/alg parts)
# ---------------------------------------------------------------------------


class LinearArrayDAE:
    r"""
    Stub ``F(u_dot, u, t) = M u_dot - A u - b(t)`` with ``dtype_u = Array``,

    .. math::
        M = \begin{pmatrix} 1 & 0 \\ 0 & 0 \end{pmatrix}, \quad
        A = \begin{pmatrix} -2 & 1 \\ -2 & -1 \end{pmatrix}, \quad
        b(t) = (t, 0).
    """

    dtype_u = Array
    M = np.array([[1.0, 0.0], [0.0, 0.0]])
    A = np.array([[-2.0, 1.0], [-2.0, -1.0]])

    def __init__(self):
        self.init = ((2,), float)

    def F(self, u_dot, u, t):
        r = self.dtype_u(self.init)
        r[...] = self.M @ u_dot[...] - self.A @ u[...] - np.array([t, 0.0])
        return r

    def jac_F(self, u_dot, u, t):
        return self.M, -self.A


def _array(values):
    a = Array(((2,), float))
    a[...] = values
    return a


# ---------------------------------------------------------------------------
# state u(u_dot) = base + alpha u_dot
# ---------------------------------------------------------------------------


def test_state_is_base_plus_alpha_times_derivative(problem):
    system = _system(problem)
    u_dot = _random(problem, 1)

    u = system.state(u_dot)

    np.testing.assert_allclose(
        u.flat(), system.base.flat() + ALPHA * u_dot.flat(), atol=1e-14
    )


def test_state_returns_new_object_of_same_type(problem):
    system = _system(problem)
    u_dot = _random(problem, 1)

    u = system.state(u_dot)

    assert type(u) is type(u_dot)
    assert u is not u_dot and u is not system.base


def test_state_for_alpha_zero_is_base(problem):
    system = _system(problem, alpha=0.0)

    u = system.state(_random(problem, 1))

    np.testing.assert_array_equal(u.flat(), system.base.flat())


def test_state_does_not_modify_derivative_or_base(problem):
    system = _system(problem)
    u_dot = _random(problem, 1)
    u_dot_before = u_dot.flat().copy()
    base_before = system.base.flat().copy()

    system.state(u_dot)

    np.testing.assert_array_equal(u_dot.flat(), u_dot_before)
    np.testing.assert_array_equal(system.base.flat(), base_before)


# ---------------------------------------------------------------------------
# residual
# ---------------------------------------------------------------------------


def test_residual_is_F_at_state(problem):
    system = _system(problem)
    u_dot = _random(problem, 2)

    expected = problem.F(u_dot, system.state(u_dot), T).flat()

    np.testing.assert_allclose(system.residual(u_dot), expected, atol=1e-14)


def test_residual_has_semiexplicit_form(problem):
    """(u_dot.diff - f(u), g(u)) with u = base + alpha u_dot."""
    system = _system(problem)
    u_dot = _random(problem, 2)
    u = system.state(u_dot)

    expected_diff = u_dot.diff[...] - problem.f_diff(u, T)[...]
    expected_alg = problem.f_alg(u, T)[...]

    np.testing.assert_allclose(
        system.residual(u_dot),
        np.concatenate([np.ravel(expected_diff), np.ravel(expected_alg)]),
        rtol=0.0,
        atol=1e-12,
    )


def test_residual_does_not_modify_derivative(problem):
    u_dot = _random(problem, 3)
    before = u_dot.flat().copy()

    _system(problem).residual(u_dot)

    np.testing.assert_array_equal(u_dot.flat(), before)


# ---------------------------------------------------------------------------
# Jacobian
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [1e-3, 0.05, 0.5])
def test_jacobian_matches_finite_differences(problem, alpha):
    system = _system(problem, alpha=alpha)
    u_dot = _random(problem, 4)

    J = system.jacobian(u_dot)
    J_fd = fd_jacobian(system, u_dot)

    n = u_dot.flat().size
    assert J.shape == (n, n)
    scale = max(1.0, np.max(np.abs(J)))
    np.testing.assert_allclose(J, J_fd, rtol=1e-6, atol=1e-6 * scale)


@pytest.mark.parametrize("alpha", [0.0, 0.05, 0.5])
def test_jacobian_is_dF_du_dot_plus_alpha_dF_du(problem, alpha):
    system = _system(problem, alpha=alpha)
    u_dot = _random(problem, 5)

    F_u_dot, F_u = problem.jac_F(u_dot, system.state(u_dot), T)

    np.testing.assert_allclose(system.jacobian(u_dot), F_u_dot + alpha * F_u)


def test_jacobian_is_regular_for_positive_alpha(problem):
    """Index-1 and index-2 problems are solvable at a node for alpha > 0."""
    J = _system(problem).jacobian(_random(problem, 6))
    assert np.linalg.matrix_rank(J) == J.shape[0]


def test_jacobian_is_singular_for_alpha_zero(problem):
    """For semi-explicit DAEs, alpha = 0 removes the algebraic rows."""
    J = _system(problem, alpha=0.0).jacobian(_random(problem, 6))
    assert np.linalg.matrix_rank(J) < J.shape[0]


def test_jacobian_is_none_if_problem_provides_none():
    class NoJacobian(LinearManufacturedDAE):
        def jac_F(self, u_dot, u, t):
            raise NotImplementedError

    problem = NoJacobian()
    system = _system(problem)

    assert system.jacobian(_random(problem, 7)) is None


# ---------------------------------------------------------------------------
# Equivalence with SemiexplicitNodeSystem (FI parameters)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [1e-3, 0.05, 0.5])
def test_equals_semiexplicit_node_system_with_fi_parameters(problem, alpha):
    base, u_dot = _random(problem, 8), _random(problem, 9)
    fi = FullimplicitNodeSystem(problem, T, base, alpha)
    se = SemiexplicitNodeSystem(
        problem,
        T,
        problem.f_diff,
        problem.jac_f_diff,
        base=base,
        s_diff=alpha,
        s_alg=alpha,
    )

    np.testing.assert_allclose(fi.residual(u_dot), se.residual(u_dot))
    np.testing.assert_allclose(fi.jacobian(u_dot), se.jacobian(u_dot))


# ---------------------------------------------------------------------------
# Together with a node solver
# ---------------------------------------------------------------------------


def test_linear_direct_solve_solves_system(problem):
    system = _system(problem)

    u_dot = LinearDirectSolve().solve(system, problem.dtype_u(problem.init))

    scale = max(1.0, np.max(np.abs(system.jacobian(u_dot))))
    np.testing.assert_allclose(
        system.residual(u_dot), 0.0, atol=1e-12 * scale
    )


# ---------------------------------------------------------------------------
# Fully implicit problem with plain Array
# ---------------------------------------------------------------------------


def test_works_with_plain_array_problem():
    problem = LinearArrayDAE()
    base, u_dot = _array([1.0, 2.0]), _array([3.0, -1.0])
    system = FullimplicitNodeSystem(problem, T, base, ALPHA)

    u = system.state(u_dot)
    np.testing.assert_allclose(u[...], [1.15, 1.95])

    expected = problem.M @ u_dot[...] - problem.A @ u[...] - [T, 0.0]
    np.testing.assert_allclose(system.residual(u_dot), expected)

    np.testing.assert_allclose(
        system.jacobian(u_dot), problem.M - ALPHA * problem.A
    )

    solution = LinearDirectSolve().solve(system, _array([0.0, 0.0]))
    assert type(solution) is Array
    np.testing.assert_allclose(system.residual(solution), 0.0, atol=1e-13)
