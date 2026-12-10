import numpy as np
import pytest

from daelab.impl.base.nodesystems.semiexplicit_node_system import SemiexplicitNodeSystem
from daelab.impl.base.node_solvers.node_solvers import fd_jacobian
from daelab.impl.problems.linear_stiff_dae import LinearStiffDAE


ALPHA = 0.05
T = 0.3


@pytest.fixture
def problem():
    return LinearStiffDAE()


def _make(problem, y, z):
    u = problem.dtype_u(problem.init)
    u.diff[...] = y
    u.alg[...] = z
    return u


def _random(problem, seed):
    rng = np.random.default_rng(seed)
    return _make(problem, rng.standard_normal(3), rng.standard_normal(1))


def _system(problem, case, alpha=ALPHA, seed=0):
    known = _random(problem, seed + 100)
    if case == "constrained":
        return SemiexplicitNodeSystem(
            problem, T, problem.f_diff, problem.jac_f_diff, rhs=known, c=alpha
        )
    if case == "imex":
        return SemiexplicitNodeSystem(
            problem, T, problem.f_diff_impl, problem.jac_f_diff_impl, rhs=known, c=alpha
        )
    if case == "si":
        base = _make(problem, known.diff[...], 0.0)
        return SemiexplicitNodeSystem(
            problem, T, problem.f_diff, problem.jac_f_diff, base=base, s_diff=alpha
        )
    if case == "fi":
        return SemiexplicitNodeSystem(
            problem,
            T,
            problem.f_diff,
            problem.jac_f_diff,
            base=known,
            s_diff=alpha,
            s_alg=alpha,
        )
    raise ValueError(case)


def _affine_system(problem, base=None, s_diff=1.0, s_alg=1.0):
    """System with a freely chosen affine map, for testing ``state``."""
    return SemiexplicitNodeSystem(
        problem,
        T,
        problem.f_diff,
        problem.jac_f_diff,
        base=base,
        s_diff=s_diff,
        s_alg=s_alg,
    )


CASES = ["constrained", "imex", "si", "fi"]


def test_state_is_identity_for_constrained_methods(problem):
    system = _system(problem, "constrained")
    x = _random(problem, 1)
    assert system.state(x) is x


@pytest.mark.parametrize("case", ["si", "fi"])
def test_state_is_affine_map_of_unknowns(problem, case):
    system = _system(problem, case)
    x = _random(problem, 1)

    u = system.state(x)

    s_a = ALPHA if case == "fi" else 1.0
    b_z = system.base.alg[...]

    np.testing.assert_allclose(
        u.diff[...], system.base.diff[...] + ALPHA * x.diff[...], rtol=0.0, atol=1e-14
    )
    np.testing.assert_allclose(u.alg[...], b_z + s_a * x.alg[...], rtol=0.0, atol=1e-14)


def test_state_scales_unknowns_without_base(problem):
    """base is None, but the scaling is not the identity."""
    x = _make(problem, [1.0, 2.0, 3.0], 4.0)
    system = _affine_system(problem, s_diff=2.0, s_alg=3.0)

    u = system.state(x)

    assert u is not x
    np.testing.assert_allclose(u.diff[...], [2.0, 4.0, 6.0])
    np.testing.assert_allclose(u.alg[...], [12.0])


def test_state_adds_base_after_scaling(problem):
    x = _make(problem, [1.0, 2.0, 3.0], 4.0)
    base = _make(problem, [10.0, 20.0, 30.0], 40.0)
    system = _affine_system(problem, base=base, s_diff=2.0, s_alg=3.0)

    u = system.state(x)

    np.testing.assert_allclose(u.diff[...], [12.0, 24.0, 36.0])
    np.testing.assert_allclose(u.alg[...], [52.0])


def test_state_with_base_and_unit_scaling_is_shifted(problem):
    """base given, s_diff = s_alg = 1: not the identity shortcut."""
    x = _make(problem, [1.0, 2.0, 3.0], 4.0)
    base = _make(problem, [10.0, 20.0, 30.0], 40.0)
    system = _affine_system(problem, base=base)

    u = system.state(x)

    assert u is not x
    np.testing.assert_allclose(u.diff[...], [11.0, 22.0, 33.0])
    np.testing.assert_allclose(u.alg[...], [44.0])


@pytest.mark.parametrize("case", ["si", "fi", "scaled_without_base"])
def test_state_does_not_modify_unknowns(problem, case):
    if case == "scaled_without_base":
        system = _affine_system(problem, s_diff=2.0)
    else:
        system = _system(problem, case)
    x = _random(problem, 1)
    before = x.flat().copy()

    system.state(x)

    np.testing.assert_array_equal(x.flat(), before)


@pytest.mark.parametrize("case", CASES)
def test_residual_has_expected_form(problem, case):
    system = _system(problem, case)
    x = _random(problem, 2)
    u = system.state(x)
    r = 0.0 if system.rhs is None else system.rhs.diff[...]

    expected_diff = x.diff[...] - r - system.c * system.f_diff(u, T)[...]
    expected_alg = problem.f_alg(u, T)

    np.testing.assert_allclose(
        system.residual(x),
        np.concatenate([expected_diff, expected_alg]),
        rtol=0.0,
        atol=1e-14,
    )


@pytest.mark.parametrize("case", CASES)
def test_residual_does_not_modify_unknowns(problem, case):
    x = _random(problem, 3)
    before = x.flat().copy()

    _system(problem, case).residual(x)

    np.testing.assert_array_equal(x.flat(), before)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("alpha", [1e-3, 0.05, 0.5])
def test_jacobian_matches_finite_differences(problem, case, alpha):
    system = _system(problem, case, alpha=alpha)
    x = _random(problem, 4)

    J = system.jacobian(x)
    J_fd = fd_jacobian(system, x)

    assert J.shape == (4, 4)
    np.testing.assert_allclose(J, J_fd, rtol=1e-6, atol=1e-6 * max(1.0, alpha * 1e4))


def _hand_written_matrix(case, a=ALPHA):
    return np.array(
        {
            "constrained": [
                [1 - a, 0, a, -a],
                [0, 1 + 1e4 * a, 0, 0],
                [-a, 0, 1, 0],
                [1, 1, 0, 1],
            ],
            "imex": [[1, 0, 0, 0], [0, 1 + 1e4 * a, 0, 0], [0, 0, 1, 0], [1, 1, 0, 1]],
            "si": [
                [1 - a, 0, a, -1],
                [0, 1 + 1e4 * a, 0, 0],
                [-a, 0, 1, 0],
                [a, a, 0, 1],
            ],
            "fi": [
                [1 - a, 0, a, -a],
                [0, 1 + 1e4 * a, 0, 0],
                [-a, 0, 1, 0],
                [a, a, 0, a],
            ],
        }[case],
        dtype=float,
    )


@pytest.mark.parametrize("case", CASES)
def test_jacobian_equals_hand_written_matrix(problem, case):
    system = _system(problem, case)
    np.testing.assert_allclose(
        system.jacobian(_random(problem, 5)), _hand_written_matrix(case)
    )


@pytest.mark.parametrize("case", ["constrained", "imex", "si"])
def test_jacobian_is_regular_for_alpha_zero(problem, case):
    J = _system(problem, case, alpha=0.0).jacobian(_random(problem, 6))
    assert np.linalg.matrix_rank(J) == 4


def test_jacobian_is_none_without_jac_f_diff_impl(problem):
    system = SemiexplicitNodeSystem(
        problem, T, problem.f_diff, rhs=_random(problem, 7), c=ALPHA
    )
    assert system.jacobian(_random(problem, 8)) is None


def test_jacobian_is_none_if_problem_raises(problem):
    def no_jac(u, t):
        raise NotImplementedError

    system = SemiexplicitNodeSystem(
        problem, T, problem.f_diff, no_jac, rhs=_random(problem, 7), c=ALPHA
    )
    assert system.jacobian(_random(problem, 8)) is None
