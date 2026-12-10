import numpy as np
import pytest

from daelab.impl.base.datatypes.semiexplicit import (
    SemiexplicitArray,
    SemiexplicitIMEXArray,
)
from daelab.impl.base.problems.semi_explicit_dae_problem import (
    SemiexplicitDAEProblem,
)
from daelab.impl.base.node_solvers.node_solvers import LinearDirectSolve, Newton
from daelab.impl.base.problems.semi_explicit_dae_problem import IMEXSplitting
from daelab.impl.problems.linear_stiff_dae import LinearStiffDAE


@pytest.fixture
def problem():
    return LinearStiffDAE()


def _make(problem, y, z):
    u = problem.dtype_u(problem.init)
    u.diff[...] = y
    u.alg[...] = z
    return u


SAMPLES = [
    (
        np.random.default_rng(s).standard_normal(3),
        np.random.default_rng(s + 50).standard_normal(1),
        t,
    )
    for s, t in [(0, 0.0), (1, 0.37), (2, 1.0)]
]


def test_types_and_flags(problem):
    assert problem.dtype_f is SemiexplicitArray
    assert problem.dtype_f_imex is SemiexplicitIMEXArray
    assert problem.supports_imex is True
    assert SemiexplicitDAEProblem.supports_imex is False


@pytest.mark.parametrize(
    "t, expected_diff, expected_alg",
    [
        (0.0, [1.0, 1.0, 0.0], [-1.0]),
        (1.0, [np.cos(1.0), np.exp(1.0), np.sin(1.0)], [-np.cos(1.0)]),
    ],
)
def test_exact_solution_returns_correct_values_at_a_time(
    problem, t, expected_diff, expected_alg
):
    u_ex = problem.u_exact(t)

    assert np.allclose(u_ex.diff.values, expected_diff, rtol=0.0, atol=1e-14)
    assert np.allclose(u_ex.alg.values, expected_alg, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize(
    "t, expected",
    [(0.0, [0.0, 1.0, 1.0]), (1.0, [-np.sin(1.0), np.exp(1.0), np.cos(1.0)])],
)
def test_f_diff_returns_exact_derivatives_at_a_time(problem, t, expected):
    u_ex = problem.u_exact(t)

    f_diff = problem.f_diff(u_ex, t)

    assert np.allclose(f_diff.values, expected, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("t", [(0.0), (1.0)])
def test_f_alg_is_zero_at_a_time(problem, t):
    u_ex = problem.u_exact(t)

    f_alg = problem.f_alg(u_ex, t)

    assert np.allclose(f_alg.values, 0.0, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize(
    "t, expected_diff_impl, expected_diff_expl",
    [
        (0.0, [0.0, 0.0, 0.0], [0.0, 1.0, 1.0]),
        (1.0, [0.0, 0.0, 0.0], [-np.sin(1.0), np.exp(1.0), np.cos(1.0)]),
    ],
)
def test_imex_parts_matches_for_a_given_state(
    problem, t, expected_diff_impl, expected_diff_expl
):
    u_ex = problem.u_exact(t)

    f_diff_impl = problem.f_diff_impl(u_ex, t)
    f_diff_expl = problem.f_diff_expl(u_ex, t)
    f_diff = problem.f_diff(u_ex, t)

    assert np.allclose(f_diff_impl.values, expected_diff_impl, rtol=0.0, atol=1e-14)
    assert np.allclose(f_diff_expl.values, expected_diff_expl, rtol=0.0, atol=1e-14)
    assert np.allclose(
        f_diff.values, f_diff_impl.values + f_diff_expl.values, rtol=0.0, atol=1e-14
    )


def test_jacobians_have_the_correct_shape(problem):
    y, z, t = SAMPLES[0]
    u = _make(problem, y, z)

    n_d = int(np.prod(problem.nvars_diff))
    n_a = int(np.prod(problem.nvars_alg))

    fy, fz = problem.jac_f_diff(u, t)
    fy_i, fz_i = problem.jac_f_diff_impl(u, t)
    fy_e, fz_e = problem.jac_f_diff_expl(u, t)
    gy, gz = problem.jac_f_alg(u, t)
    assert fy.shape == (n_d, n_d) and fz.shape == (n_d, n_a)
    assert fy_i.shape == (n_d, n_d) and fz_i.shape == (n_d, n_a)
    assert fy_e.shape == (n_d, n_d) and fz_e.shape == (n_d, n_a)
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
    "func, jac",
    [
        ("f_diff", "jac_f_diff"),
        ("f_diff_impl", "jac_f_diff_impl"),
        ("f_alg", "jac_f_alg"),
    ],
)
def test_jacobians_match_finite_differences(problem, func, jac, y, z, t):
    jy, jz = getattr(problem, jac)(_make(problem, y, z), t)
    jy_fd, jz_fd = _fd_blocks(getattr(problem, func), problem, y, z, t)

    np.testing.assert_allclose(jy, jy_fd, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(jz, jz_fd, rtol=1e-6, atol=1e-6)


def test_default_node_solver_is_linear_solve(problem):
    assert isinstance(problem.default_node_solver(), LinearDirectSolve)


def test_default_node_solver_of_base_class_is_newton():
    assert SemiexplicitDAEProblem.default_node_solver(None).__class__ is Newton


def test_hand_written_solves_are_gone(problem):
    assert not hasattr(problem, "solve_system")
    assert not hasattr(problem, "solve_system_imex")


def test_problem_supports_imex():
    prob = LinearStiffDAE()

    assert isinstance(prob, IMEXSplitting)
    assert prob.supports_imex is True
    assert prob.f_diff_impl is not None and prob.f_diff_expl is not None
