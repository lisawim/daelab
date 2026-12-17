import numpy as np
import pytest

from daelab.impl.base.datatypes.semiexplicit import SemiexplicitArray
from daelab.impl.base.node_solvers.node_solvers import (
    LinearDirectSolve,
    NodeSolver,
)
from daelab.impl.base.nodesystems.semiexplicit_node_system import (
    SemiexplicitNodeSystem,
)
from daelab.impl.methods.sdc_methods.constrained_sdc import ConstrainedSDCBase
from daelab.impl.methods.sdc_methods.semi_integrating_sdc import SemiIntegratingSDC
from daelab.impl.problems.linear_manufactured_dae import LinearManufacturedDAE
from daelab.impl.problems.linear_ascher_petzold_dae import LinearAscherPetzoldDAE


@pytest.fixture
def problem_index_one():
    return LinearManufacturedDAE()


@pytest.fixture
def problem_index_two():
    return LinearAscherPetzoldDAE()


def make_method(num_nodes, QD_type, quad_type="RADAU-RIGHT", problem=None, **kwargs):
    sdc = SemiIntegratingSDC(
        num_nodes=num_nodes, quad_type="RADAU-RIGHT", QD_type=QD_type, **kwargs
    )

    if problem is not None:
        sdc.setup(problem=problem)

    return sdc


def random_u(problem, seed):
    rng = np.random.default_rng(seed)
    u = problem.dtype_u(problem.init)
    u.diff[...] = rng.standard_normal(problem.nvars_diff)
    u.alg[...] = rng.standard_normal(problem.nvars_alg)
    return u


def snapshot(node_list):
    """Independent copy of all node values (flat() may return a view)."""
    return [node.flat().copy() for node in node_list]


def start(method, problem, t, dt):
    method.u[0] = problem.u_exact(t)
    method.init_node_values(t, dt)
    return method, [t] + [t + dt * node for node in method.nodes]


class RecordingSolver(NodeSolver):
    """
    Records every node system it gets. Delegates to ``inner`` if given,
    otherwise returns x with x.diff = rhs.diff and x.alg = 0 (stub).
    """

    def __init__(self, inner=None, y_prime_new=5.0, z_new=-1.0):
        self.inner = inner
        self.y_prime_new, self.z_new = y_prime_new, z_new
        self.calls = []

    def solve(self, system, x0):
        guess = x0.copy()
        if self.inner is not None:
            x = self.inner.solve(system, x0)
        else:
            x = x0.copy()
            x.diff[...] = self.y_prime_new
            x.alg[...] = self.z_new
        known = system.rhs if system.rhs is not None else system.base
        self.calls.append(
            {
                "system": system,
                "known": known.copy(),
                "guess": guess,
                "result": x.copy(),
            }
        )
        return x


class ConstantRhsProblem:
    """Stub: f_diff is constant, g = 0, node solver is chosen by the test."""

    dtype_u = dtype_f = SemiexplicitArray

    def __init__(self, c, solver):
        self.nvars_diff, self.nvars_alg = (1,), (1,)
        self.init = (self.nvars_diff, self.nvars_alg, float)
        self.c = c
        self.solver = solver

    def f(self, u, t):
        r = self.dtype_f(self.init)
        r[:] = ((self.c,), (0.0,))
        return r

    def f_diff(self, u, t):
        return self.f(u, t).diff

    def jac_f_diff(self, u, t):
        raise NotImplementedError

    def f_alg(self, u, t):
        return self.f(u, t).alg

    def default_node_solver(self):
        return self.solver


def test_init_passes_parameters_to_method():
    num_nodes = 4
    QD_type = "LU"
    sdc = make_method(num_nodes, QD_type)

    assert isinstance(sdc, SemiIntegratingSDC)
    assert sdc.num_nodes == num_nodes
    assert sdc.QD_type == QD_type


def test_initial_guess_per_class():
    assert ConstrainedSDCBase.INITIAL_GUESSES == ("spread", "impl_euler", "expl_euler")
    assert ConstrainedSDCBase.INITIAL_GUESSES == SemiIntegratingSDC.INITIAL_GUESSES


def test_si_sdc_derivative_guesses():
    assert SemiIntegratingSDC.DERIVATIVE_GUESSES == ("zero", "rhs")
    si_sdc = SemiIntegratingSDC(3, "RADAU-RIGHT", "IE")
    assert si_sdc.derivative_guess == "zero"


def test_si_sdc_default_initial_guess_is_spread():
    si_sdc = SemiIntegratingSDC(3, "RADAU-RIGHT", "IE")
    assert si_sdc.initial_guess == "spread"


def test_unknown_initial_guess_raises_value_error():
    match = "Unknown initial guess"
    with pytest.raises(ValueError, match=match):
        SemiIntegratingSDC(3, "RADAU-RIGHT", "IE", initial_guess="runge_kutta")


def test_unknown_derivative_guess_raises_value_error():
    match = "Unknown derivative guess"
    with pytest.raises(ValueError, match=match):
        SemiIntegratingSDC(3, "RADAU-RIGHT", "IE", derivative_guess="one")


def test_si_sdc_initializes_derivatives_with_zero(problem_index_one):
    t, dt = 0.0, 0.5
    method = make_method(3, "IE", problem=problem_index_one, derivative_guess="zero")

    method, _ = start(method, problem_index_one, t, dt)

    for m in range(1, method.num_nodes + 1):
        assert np.all(method.f[m].flat() == 0.0)


def test_si_sdc_zero_derivatives_keep_the_states(problem_index_one):
    t, dt = 0.0, 0.5
    method_zero = make_method(
        3, "IE", problem=problem_index_one, derivative_guess="zero"
    )
    method_rhs = make_method(3, "IE", problem=problem_index_one, derivative_guess="rhs")

    zero, _ = start(method_zero, problem_index_one, t, dt)
    rhs, _ = start(method_rhs, problem_index_one, t, dt)

    for m in range(1, zero.num_nodes + 1):
        assert np.array_equal(zero.u[m].flat(), rhs.u[m].flat())


def test_sweep_uses_QD_of_sweep_k(check_sweeps_use_QD_of_sweep_k):
    check_sweeps_use_QD_of_sweep_k(
        lambda QD_type: SemiIntegratingSDC(3, "RADAU-RIGHT", QD_type),
        LinearAscherPetzoldDAE(),
    )


@pytest.mark.parametrize("num_nodes", [3, 4, 5])
@pytest.mark.parametrize("QD_type", ["IE", "EE", "LU", "MIN-SR-S", "MIN-SR-NS"])
def test_si_sdc_correctly_updates_values_at_nodes_for_index_one_problem(
    problem_index_one,
    num_nodes,
    QD_type,
    t=0.0,
    dt=0.01,
):
    sdc = make_method(num_nodes, QD_type, problem=problem_index_one)

    sdc.u[0] = problem_index_one.u_exact(t)
    sdc.init_node_values(t, dt)

    for k in range(2 * num_nodes):
        sdc.update_node_values(t, dt, k + 1)

    u = sdc.u

    u_ex = problem_index_one.u_exact(t + dt)
    assert np.allclose(u[-1].diff[:], u_ex.diff[:], rtol=0.0, atol=2e-12)
    assert np.allclose(u[-1].alg[:], u_ex.alg[:], rtol=0.0, atol=2e-12)


@pytest.mark.parametrize("num_nodes", [3, 4, 5])
@pytest.mark.parametrize("QD_type", ["IE", "LU", "MIN-SR-S"])
def test_si_sdc_correctly_updates_values_at_nodes_for_index_two_problem(
    problem_index_two,
    num_nodes,
    QD_type,
    t=0.0,
    dt=0.01,
):
    sdc = make_method(num_nodes, QD_type, problem=problem_index_two)

    sdc.u[0] = problem_index_two.u_exact(t)
    sdc.init_node_values(t, dt)

    for k in range(2 * num_nodes + 4):
        sdc.update_node_values(t, dt, k + 1)

    u = sdc.u

    u_ex = problem_index_two.u_exact(t + dt)
    assert np.allclose(u[-1].diff[:], u_ex.diff[:], rtol=0.0, atol=2e-7)
    assert np.allclose(u[-1].alg[:], u_ex.alg[:], rtol=0.0, atol=4e-6)


@pytest.mark.parametrize("num_nodes", [4, 5])
@pytest.mark.parametrize("QD_type", ["IE", "LU", "MIN-SR-S"])
def test_update_node_values_decreases_residual_down_to_collocation_solution(
    problem_index_one, num_nodes, QD_type, t=0.0, dt=0.01
):
    sdc = make_method(num_nodes, QD_type, problem=problem_index_one)

    sdc.u[0] = problem_index_one.u_exact(t)
    sdc.init_node_values(t, dt)

    res = []
    for k in range(2 * num_nodes):
        sdc.update_node_values(t, dt, k + 1)
        res.append(float(sdc.compute_residual(dt)))

    assert all(r1 <= r0 or r1 < 1e-13 for r0, r1 in zip(res, res[1:], strict=False))
    assert res[-1] < 1e-13

    u_converged = snapshot(sdc.u)
    sdc.update_node_values(t, dt, 2 * num_nodes + 1)
    for node, values in zip(sdc.u, u_converged, strict=False):
        assert np.allclose(node.flat(), values, rtol=0.0, atol=1e-14)


def test_compute_residual_is_max_norm_over_nodes_and_components(
    problem_index_one, t=0.0, dt=0.5
):
    sdc = make_method(3, QD_type="IE", problem=problem_index_one)

    tau = [t + dt * node for node in sdc.nodes]

    sdc.u[0] = problem_index_one.u_exact(t)

    sdc.init_node_values(t, dt)

    residual = sdc.compute_residual(dt)

    expected_res_norm = []
    for m in range(sdc.num_nodes):
        u, t = sdc.u[m + 1], tau[m]

        r_diff = sdc.f[m + 1].diff[...] - problem_index_one.f_diff(u, t)[...]
        r_alg = problem_index_one.f_alg(u, t)[...]

        expected_res_norm.append(max(np.max(np.abs(r_diff)), np.max(np.abs(r_alg))))

    expected_residual = max(expected_res_norm)

    assert np.isclose(residual, expected_residual, rtol=0.0, atol=1e-14)


def test_f_implicit_is_full_differential_rhs(problem_index_one):
    sdc = make_method(3, QD_type="IE", problem=problem_index_one)
    u, t = random_u(problem_index_one, 0), 0.3

    np.testing.assert_allclose(
        sdc.f_implicit(u, t)[...], problem_index_one.f_diff(u, t)[...]
    )
    for block, ref in zip(
        sdc.jac_f_implicit(u, t), problem_index_one.jac_f_diff(u, t), strict=True
    ):
        np.testing.assert_allclose(block, ref, rtol=0.0, atol=1e-14)


def test_node_system_has_expected_parameters(problem_index_one):
    sdc = make_method(3, QD_type="IE", problem=problem_index_one)
    y_base, t, alpha = random_u(problem_index_one, 1), 0.3, 0.05

    system = sdc.node_system(t, alpha, y_base)

    assert isinstance(system, SemiexplicitNodeSystem)
    assert system.problem is problem_index_one
    assert system.t == t
    assert system.c == 1.0
    assert system.rhs is None
    assert system.f_diff == sdc.f_implicit
    assert system.jac_f_diff == sdc.jac_f_implicit
    assert system.base is y_base
    assert system.s_diff == alpha
    assert system.s_alg == 1.0


def test_node_system_residual_is_semi_integrating_sdc_equation(problem_index_two):
    sdc = make_method(3, QD_type="IE", problem=problem_index_two)
    y_base, x, t, alpha = (
        random_u(problem_index_two, 2),
        random_u(problem_index_two, 3),
        0.3,
        0.05,
    )

    residual = sdc.node_system(t, alpha, y_base).residual(x)

    c, s_diff, s_alg = 1.0, alpha, 1.0
    u = x.copy()
    u.diff[...] = s_diff * x.diff[...] + y_base.diff[...]
    u.alg[...] = s_alg * x.alg[...] + y_base.alg[...]

    u_state_expected = sdc.node_system(t, alpha, y_base).state(x)
    np.testing.assert_allclose(
        u_state_expected.diff[...], u.diff[...], rtol=0.0, atol=1e-14
    )
    np.testing.assert_allclose(
        u_state_expected.alg[...], u.alg[...], rtol=0.0, atol=1e-14
    )

    expected_diff = x.diff[...] - c * problem_index_two.f_diff(u, t)[...]
    expected_alg = problem_index_two.f_alg(u, t)[...]
    np.testing.assert_allclose(
        residual, np.concatenate([expected_diff, expected_alg]), rtol=0.0, atol=1e-14
    )


def test_node_solver_defaults_to_problem_choice(problem_index_one, problem_index_two):
    assert isinstance(
        make_method(3, QD_type="IE", problem=problem_index_one).node_solver,
        LinearDirectSolve,
    )
    assert isinstance(
        make_method(3, QD_type="IE", problem=problem_index_one).node_solver,
        LinearDirectSolve,
    )


Y0 = 2.0
Y_PRIME_NEW, Z_NEW = 5.0, -1.0


@pytest.mark.parametrize("QD_type", ["IE", "LU"])
def test_update_passes_expected_system_per_node(QD_type, t=0.0, dt=0.5):
    solver = RecordingSolver(y_prime_new=Y_PRIME_NEW, z_new=Z_NEW)
    problem = ConstantRhsProblem(Y_PRIME_NEW, solver)
    method = make_method(3, QD_type=QD_type, problem=problem)
    method.u[0][:] = ((Y0,), (0.0,))
    for j in range(1, 4):
        method.u[j][:] = ((7.0 * j,), (0.5 * j,))
        method.f[j][:] = ((3.0 * j,), (0.0,))
    tau = [t + dt * node for node in method.nodes]

    method.update_node_values(t, dt, 1)

    Q, QD, M = method.Q, method.QD, method.num_nodes
    y_prime_old = [3.0 * (j + 1) for j in range(M)]
    assert len(solver.calls) == M, "Solver must be called once per node."
    for m, call in enumerate(solver.calls):
        system = call["system"]
        expected_y_base = (
            Y0
            + dt * sum((Q[m, j] - QD[m, j]) * y_prime_old[j] for j in range(M))
            + dt * sum(QD[m, j] * Y_PRIME_NEW for j in range(m))
        )
        expected_y = Y0 + dt * sum(Q[m, j] * Y_PRIME_NEW for j in range(M))
        assert isinstance(system, SemiexplicitNodeSystem)
        assert np.isclose(system.c, 1.0)
        assert np.isclose(system.t, tau[m])
        assert system.f_diff == method.f_implicit

        # base = (y_base, 0)
        assert np.allclose(
            call["known"].diff[...], expected_y_base, rtol=0.0, atol=1e-14
        )
        assert np.all(call["known"].alg[...] == 0.0)

        # initial guess = old unknowns (Y'_m, Z_m)
        assert np.all(call["guess"].diff[...] == 3.0 * (m + 1)), (
            "Guess for Y' is not the old derivative at the node."
        )
        assert np.all(call["guess"].alg[...] == 0.5 * (m + 1)), (
            "Guess for Z is not the old algebraic value at the node."
        )

        # stored results
        assert np.allclose(method.u[m + 1].diff[...], expected_y, rtol=0.0, atol=1e-14)
        assert np.allclose(method.f[m + 1].diff[...], Y_PRIME_NEW)
        assert np.allclose(method.u[m + 1].alg[...], Z_NEW)
    assert np.all(method.u[0].diff[...] == Y0), "Initial value has been changed."


@pytest.mark.parametrize("QD_type", ["IE", "LU"])
def test_each_node_value_solves_its_node_system(
    problem_index_one, QD_type, t=0.0, dt=0.01
):
    solver = RecordingSolver(inner=LinearDirectSolve())
    method = make_method(
        3, QD_type=QD_type, problem=problem_index_one, node_solver=solver
    )
    method, tau = start(method, problem_index_one, t, dt)

    method.update_node_values(t, dt, 1)

    for m, call in enumerate(solver.calls):
        result, system = call["result"], call["system"]

        # unknowns (Y'_m, Z_m) are stored in f[m + 1].diff and u[m + 1].alg
        np.testing.assert_allclose(method.f[m + 1].diff[...], result.diff[...])
        np.testing.assert_allclose(method.u[m + 1].alg[...], result.alg[...])

        # the stored unknowns solve the node system
        x = problem_index_one.dtype_u(problem_index_one.init)
        x[:] = (method.f[m + 1].diff, method.u[m + 1].alg)
        np.testing.assert_allclose(system.residual(x), 0.0, atol=1e-10)
