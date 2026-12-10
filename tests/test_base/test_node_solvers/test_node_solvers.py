import numpy as np
import pytest

from daelab.impl.base.datatypes.semiexplicit import SemiexplicitArray
from daelab.impl.base.errors.errors import NewtonError
from daelab.impl.base.nodesystems.semiexplicit_node_system import (
    SemiexplicitNodeSystem,
)
from daelab.impl.base.problems.semi_explicit_dae_problem import (
    SemiexplicitDAEProblem,
)
from daelab.impl.base.node_solvers.node_solvers import (
    LinearDirectSolve,
    Newton,
    add_flat,
)
from daelab.impl.problems.linear_stiff_dae import LinearStiffDAE


@pytest.fixture
def problem():
    return LinearStiffDAE()


def _random(problem, seed):
    rng = np.random.default_rng(seed)
    u = problem.dtype_u(problem.init)
    u.diff[...] = rng.standard_normal(problem.nvars_diff)
    u.alg[...] = rng.standard_normal(problem.nvars_alg)
    return u


def _constrained_system(problem, t, rhs, factor, implicit="full"):
    if implicit == "full":
        return SemiexplicitNodeSystem(
            problem, t, problem.f_diff, problem.jac_f_diff, rhs=rhs, c=factor
        )
    return SemiexplicitNodeSystem(
        problem, t, problem.f_diff_impl, problem.jac_f_diff_impl, rhs=rhs, c=factor
    )


def _direct_solve_reference(problem, factor, t, rhs, implicit="full"):
    et = np.exp(t)
    if implicit == "full":
        C = [
            [1.0 - factor, 0.0, factor, -factor],
            [0.0, 1.0 + factor * 1e4, 0.0, 0.0],
            [-factor, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 1.0],
        ]
        b = [rhs.diff[0], rhs.diff[1] + factor * (1.0 + 1e4) * et, rhs.diff[2], et]
    else:
        C = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0 + factor * 1e4, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 1.0],
        ]
        b = [rhs.diff[0], rhs.diff[1] + factor * 1e4 * et, rhs.diff[2], et]
    return np.linalg.solve(np.array(C), np.array(b))


def make_x(y, z=0.0):
    x = SemiexplicitArray(((1,), (1,), float))
    x[:] = ((y,), (z,))
    return x


class SquareRootSystem:
    """Node system with residual (y^2 - 2, z) and exact Jacobian."""

    def residual(self, x):
        return np.array([x.diff[0] ** 2 - 2.0, x.alg[0]])

    def jacobian(self, x):
        return np.array([[2.0 * x.diff[0], 0.0], [0.0, 1.0]])


def test_add_flat_is_counterpart_of_flat(problem):
    u = _random(problem, 0)
    before = u.flat().copy()
    dx = np.arange(before.size, dtype=float)

    add_flat(u, dx)

    np.testing.assert_allclose(u.flat(), before + dx, rtol=0.0, atol=1e-14)


def test_add_flat_works_for_nested_parts(problem):
    f = problem.dtype_f_imex(problem.init)
    add_flat(f, np.arange(7, dtype=float))

    np.testing.assert_allclose(f.diff.impl[...], [0.0, 1.0, 2.0], rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(f.diff.expl[...], [3.0, 4.0, 5.0], rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(f.alg[...], [6.0], rtol=0.0, atol=1e-14)


def test_add_flat_works_with_spatial_dimensions():
    from daelab.impl.base.datatypes.semiexplicit import SemiexplicitArray

    u = SemiexplicitArray(((2, 3), (1, 3), float))
    add_flat(u, np.arange(9, dtype=float))

    np.testing.assert_allclose(
        u.diff[...], [[0, 1, 2], [3, 4, 5]], rtol=0.0, atol=1e-14
    )
    np.testing.assert_allclose(u.alg[...], [[6, 7, 8]], rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("implicit", ["full", "imex"])
@pytest.mark.parametrize("factor", [1e-3, 0.05, 0.5])
@pytest.mark.parametrize("t", [0.0, 0.37, 1.0])
def test_linear_solve_equals_former_direct_solve(problem, implicit, factor, t):
    rhs, x0 = _random(problem, 1), _random(problem, 2)
    system = _constrained_system(problem, t, rhs, factor, implicit)

    x = LinearDirectSolve().solve(system, x0)

    np.testing.assert_allclose(
        x.flat(),
        _direct_solve_reference(problem, factor, t, rhs, implicit),
        rtol=1e-12,
        atol=1e-12,
    )


def test_linear_solve_is_independent_of_initial_guess(problem):
    system = _constrained_system(problem, 0.3, _random(problem, 3), 0.05)

    x_a = LinearDirectSolve().solve(system, problem.dtype_u(problem.init))
    x_b = LinearDirectSolve().solve(system, _random(problem, 4))

    np.testing.assert_allclose(x_a.flat(), x_b.flat(), rtol=1e-12, atol=1e-12)


def test_linear_solve_requires_jacobian(problem):
    system = SemiexplicitNodeSystem(
        problem, 0.0, problem.f_diff, rhs=_random(problem, 5), c=0.1
    )
    with pytest.raises(NotImplementedError, match="Jacobian"):
        LinearDirectSolve().solve(system, problem.dtype_u(problem.init))


@pytest.mark.parametrize("solver", [LinearDirectSolve(), Newton()])
def test_solvers_do_not_modify_initial_guess(problem, solver):
    x0 = _random(problem, 6)
    before = x0.flat().copy()

    solver.solve(_constrained_system(problem, 0.3, _random(problem, 7), 0.05), x0)

    np.testing.assert_array_equal(x0.flat(), before)


def test_constrained_and_si_systems_give_the_same_state(problem):
    """Same equations in different unknowns (see SemiexplicitNodeSystem)."""
    y_base = _random(problem, 8)
    alpha = 0.05
    constrained = _constrained_system(problem, 0.3, y_base, alpha)
    base = problem.dtype_u(problem.init)
    base.diff[...] = y_base.diff[...]
    si = SemiexplicitNodeSystem(
        problem, 0.3, problem.f_diff, problem.jac_f_diff, base=base, s_diff=alpha
    )

    x0 = problem.dtype_u(problem.init)
    u_c = constrained.state(LinearDirectSolve().solve(constrained, x0))
    u_si = si.state(LinearDirectSolve().solve(si, x0))

    np.testing.assert_allclose(u_si.flat(), u_c.flat(), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("implicit", ["full", "imex"])
def test_newton_needs_one_iteration_for_linear_problem(problem, implicit):
    system = _constrained_system(problem, 0.3, _random(problem, 9), 0.05, implicit)
    newton = Newton(tol=1e-9)

    x = newton.solve(system, _random(problem, 10))

    assert newton.niter == 1
    np.testing.assert_allclose(
        x.flat(), LinearDirectSolve().solve(system, x).flat(), rtol=1e-12, atol=1e-12
    )


class _NonlinearDAE(SemiexplicitDAEProblem):
    """y' = -y^3 + z,  0 = z - sin(y)."""

    def __init__(self, with_jacobians=True):
        super().__init__(nvars_diff=(1,), nvars_alg=(1,))
        self.with_jacobians = with_jacobians

    def f_diff(self, u, t):
        f = self.dtype_diff(self.init_diff)
        f[...] = -(u.diff[0] ** 3) + u.alg[0]
        return f

    def f_alg(self, u, t):
        g = self.dtype_alg(self.init_alg)
        g[...] = u.alg[0] - np.sin(u.diff[0])
        return g

    def jac_f_diff(self, u, t):
        if not self.with_jacobians:
            raise NotImplementedError
        return np.array([[-3.0 * u.diff[0] ** 2]]), np.array([[1.0]])

    def jac_f_alg(self, u, t):
        if not self.with_jacobians:
            raise NotImplementedError
        return np.array([[-np.cos(u.diff[0])]]), np.array([[1.0]])


def _nonlinear_system(problem):
    rhs = problem.dtype_u(problem.init)
    rhs.diff[...] = 0.7
    return SemiexplicitNodeSystem(
        problem, 0.0, problem.f_diff, problem.jac_f_diff, rhs=rhs, c=0.1
    )


@pytest.mark.parametrize("with_jacobians", [True, False])
def test_newton_solves_nonlinear_system(with_jacobians):
    problem = _NonlinearDAE(with_jacobians)
    system = _nonlinear_system(problem)
    newton = Newton(tol=1e-12)

    x = newton.solve(system, problem.dtype_u(problem.init))

    np.testing.assert_allclose(system.residual(x), 0.0, atol=1e-12)
    assert 1 < newton.niter <= 8


def test_newton_raises_with_stop_at_maxiter():
    problem = _NonlinearDAE()
    with pytest.raises(NewtonError, match="did not converge"):
        Newton(maxiter=1, stop_at_maxiter=True).solve(
            _nonlinear_system(problem), problem.dtype_u(problem.init)
        )


def test_newton_returns_last_iterate_if_not_converged():
    x0 = make_x(1.0)
    newton = Newton(tol=1e-12, maxiter=1, stop_at_maxiter=False)

    x = newton.solve(SquareRootSystem(), x0)

    # one Newton step from y = 1: y = 1 - (1 - 2) / 2 = 1.5
    assert np.isclose(x.diff[0], 1.5)
    assert np.isclose(x.alg[0], 0.0)
    assert newton.niter == 1
    assert x is not x0
    assert x0.diff[0] == 1.0, "Initial guess has been modified."


def test_newton_without_iterations_returns_copy_of_initial_guess():
    x0 = make_x(1.0)
    newton = Newton(maxiter=0)

    x = newton.solve(SquareRootSystem(), x0)

    assert x is not x0
    np.testing.assert_array_equal(x.flat(), x0.flat())
    assert newton.niter == 0


def test_newton_converges_for_square_root_system():
    newton = Newton(tol=1e-12)

    x = newton.solve(SquareRootSystem(), make_x(1.0))

    assert np.isclose(x.diff[0], np.sqrt(2.0), rtol=0.0, atol=1e-12)
    assert 1 < newton.niter <= 6


def test_newton_converges_in_last_allowed_iteration(problem):
    """Linear problem: the single allowed step is exact."""
    rhs = _random(problem, 9)
    system = SemiexplicitNodeSystem(
        problem, 0.3, problem.f_diff, problem.jac_f_diff, rhs=rhs, c=0.05
    )
    newton = Newton(tol=1e-9, maxiter=1)

    x = newton.solve(system, problem.dtype_u(problem.init))

    assert newton.niter == 1
    np.testing.assert_allclose(system.residual(x), 0.0, atol=1e-9)
