import numpy as np
import pytest

from daelab.impl.base.datatypes.semiexplicit import SemiexplicitArray
from daelab.impl.base.node_solvers.node_solvers import LinearDirectSolve
from daelab.impl.problems.linear_ascher_petzold_dae import LinearAscherPetzoldDAE


SAMPLES = [
    (
        np.random.default_rng(s).standard_normal(2),
        np.random.default_rng(s + 50).standard_normal(1),
        t,
    )
    for s, t in [(0, 0.0), (1, 0.37), (2, 1.0)]
]


T = 0.3


@pytest.fixture
def problem():
    return LinearAscherPetzoldDAE()


def _make(problem, y, z):
    u = problem.dtype_u(problem.init)
    u.diff[...] = y
    u.alg[...] = z
    return u


def _random_u(problem, seed):
    rng = np.random.default_rng(seed)
    y = rng.standard_normal(problem.nvars_diff)
    z = rng.standard_normal(problem.nvars_alg)
    return _make(problem, y, z)


def test_attributes_are_initialized_by_default_after_instantiation(problem):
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
def test_f_diff_returns_correct_rhs(problem, t):
    """
    Checks if f_diff returns correct rhs, and also checks consistency of values.
    """
    x, z = (np.exp(t), np.exp(t)), -np.exp(t) / (2.0 - t)
    u = _make(problem, x, z)

    expected = (np.exp(t), np.exp(t))
    np.testing.assert_allclose(problem.f_diff(u, t), expected, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("t", np.random.uniform(0.0, 1.0, size=100))
def test_f_alg_returns_zero(problem, t):
    """
    Checks if f_alg is zero, and also checks consistency of values.
    """
    x, z = (np.exp(t), np.exp(t)), -np.exp(t) / (2.0 - t)
    u = _make(problem, x, z)

    np.testing.assert_allclose(problem.f_alg(u, t), 0.0, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("t", [0.0, 0.5, 1.0])
def test_u_exact_returns_correct_solution(problem, t):
    u = problem.u_exact(t)
    x, z = u

    np.testing.assert_allclose(x, (np.exp(t), np.exp(t)))
    np.testing.assert_allclose(z, -np.exp(t) / (2 - t))


@pytest.mark.parametrize("t", [0.0, 0.5, 1.0])
def test_f_returns_f_diff_and_f_alg(problem, t):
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
def test_rhs_methods_return_new_objects_and_leave_u_unchanged(problem, name):
    u = _make(problem, (1.0, 2.0), 0.5)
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


@pytest.mark.parametrize("t", [0.0, 0.37, 0.9])
def test_dt_f_alg_matches_finite_differences(problem, t, eps=1e-6):
    u = _random_u(problem, 0)
    fd = (
        problem.f_alg(u, t + eps).flat() - problem.f_alg(u, t - eps).flat()
    ) / (2 * eps)

    np.testing.assert_allclose(
        problem.dt_f_alg(u, t).flat(), fd, rtol=1e-7, atol=1e-7
    )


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
