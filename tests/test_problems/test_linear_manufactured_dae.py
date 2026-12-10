import numpy as np
import pytest

from daelab.impl.base.datatypes.semiexplicit import SemiexplicitArray
from daelab.impl.base.node_solvers.node_solvers import LinearDirectSolve
from daelab.impl.problems.linear_manufactured_dae import LinearManufacturedDAE


SAMPLES = [
    (
        np.random.default_rng(s).standard_normal(1),
        np.random.default_rng(s + 50).standard_normal(1),
        t,
    )
    for s, t in [(0, 0.0), (1, 0.37), (2, 1.0)]
]


@pytest.fixture
def problem():
    return LinearManufacturedDAE()


def _make(problem, y, z):
    u = problem.dtype_u(problem.init)
    u.diff[...] = y
    u.alg[...] = z
    return u


def test_attributes_are_initialized_by_default_after_instantiation(problem):
    assert problem.dtype_u is SemiexplicitArray, (
        "dtype_u is not of SemiexplicitArray type."
    )
    assert problem.dtype_f is SemiexplicitArray, (
        "dtype_f is not of SemiexplicitArray type."
    )

    assert problem.nvars_diff == problem.nvars_alg == (1,), (
        "nvars_diff and nvars_alg are not set to (1,)!"
    )
    assert problem.dtype == float, "dtype is not set to float!"
    assert problem.init == (problem.nvars_diff, problem.nvars_alg, problem.dtype), (
        "init is not correctly set!"
    )
    assert problem.is_semiexplicit_dae, "is_semiexplicit_dae is not set to True!"
    assert problem.diff_index == 1, "diff_index is not initialized as one!"
    assert problem.t_span == (0.0, 1.0), "t_span is not initialized as (0.0, 1.0)!"
    assert problem.name == "Linear manufactured DAE", (
        "name is not initialized as 'Linear manufactured DAE'!"
    )


@pytest.mark.parametrize(
    "y, z, t, expected",
    [
        (1.0, -2.0, 0.0, -4.0),
        (np.exp(-2.0), -2.0 * np.exp(-2.0), 0.5, -4.0 * np.exp(-2.0)),
        (np.exp(-4.0), -2.0 * np.exp(-4.0), 1.0, -4.0 * np.exp(-4.0)),
    ],
)
def test_f_diff_returns_correct_rhs(problem, y, z, t, expected):
    u = _make(problem, y, z)

    np.testing.assert_allclose(problem.f_diff(u, t), expected)


@pytest.mark.parametrize(
    "y, z, t",
    [
        (1.0, -2.0, 0.0),
        (np.exp(-2.0), -2.0 * np.exp(-2.0), 0.5),
        (np.exp(-4.0), -2.0 * np.exp(-4.0), 1.0),
    ],
)
def test_f_alg_returns_zero(problem, y, z, t):
    u = _make(problem, y, z)
    np.testing.assert_allclose(problem.f_alg(u, t), 0.0)


@pytest.mark.parametrize("t", [0.0, 0.5, 1.0])
def test_u_exact_returns_correct_solution(problem, t):
    u = problem.u_exact(t)
    y, z = u

    np.testing.assert_allclose(y, np.exp(-4 * t))
    np.testing.assert_allclose(z, -2 * np.exp(-4 * t))


@pytest.mark.parametrize("t", [0.0, 0.5, 1.0])
def test_exact_solution_is_consistent_with_dae(problem, t):
    u = problem.u_exact(t)

    y_dot = -4 * np.exp(-4 * t)

    # Consistency checked for y_dot; consistency for g is already checked above
    np.testing.assert_allclose(y_dot, problem.f_diff(u, t))


@pytest.mark.parametrize("t", [0.0, 0.5, 1.0])
def test_f_returns_f_diff_and_f_alg(problem, t):
    u = problem.u_exact(t)
    f = problem.f(u, t)
    f_diff = problem.f_diff(u, t)
    f_alg = problem.f_alg(u, t)

    np.testing.assert_allclose(f.diff, f_diff)
    np.testing.assert_allclose(f.alg, f_alg)
    assert f.diff.shape == f_diff.shape == problem.init[0]
    assert f.alg.shape == f_alg.shape == problem.init[1]


def test_jacobians_have_the_correct_shape(problem):
    y, z, t = SAMPLES[0]
    u = _make(problem, y, z)

    n_d = int(np.prod(problem.nvars_diff))
    n_a = int(np.prod(problem.nvars_alg))

    fy, fz = problem.jac_f_diff(u, t)
    gy, gz = problem.jac_f_alg(u, t)
    assert fy.shape == (n_d, n_d) and fz.shape == (n_d, n_a)
    assert gy.shape == (n_a, n_d) and gz.shape == (n_a, n_a)


def _fd_blocks(func, problem, y, z, t, eps=1e-7):
    f0 = np.asarray(func(_make(problem, y, z), t)[...]).ravel()
    jy, jz = np.zeros((f0.size, y.size)), np.zeros((f0.size, z.size))
    for J, var, n in ((jy, "y", y.size), (jz, "z", z.size)):
        for j in range(n):
            e = np.zeros(n)
            e[j] = eps
            args_p = (y + e, z) if var == "y" else (y, z + e)
            args_m = (y - e, z) if var == "y" else (y, z - e)
            J[:, j] = (
                np.ravel(func(_make(problem, *args_p), t)[...])
                - np.ravel(func(_make(problem, *args_m), t)[...])
            ) / (2 * eps)
    return jy, jz


@pytest.mark.parametrize("y, z, t", SAMPLES)
@pytest.mark.parametrize(
    "func, jac", [("f_diff", "jac_f_diff"), ("f_alg", "jac_f_alg")]
)
def test_jacobians_match_finite_differences(problem, func, jac, y, z, t):
    jy, jz = getattr(problem, jac)(_make(problem, y, z), t)
    jy_fd, jz_fd = _fd_blocks(getattr(problem, func), problem, y, z, t)

    np.testing.assert_allclose(jy, jy_fd, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(jz, jz_fd, rtol=1e-9, atol=1e-9)


def test_default_node_solver_is_linear_solve(problem):
    assert isinstance(problem.default_node_solver(), LinearDirectSolve)


def test_hand_written_solve_is_gone(problem):
    assert not hasattr(problem, "solve_system")
