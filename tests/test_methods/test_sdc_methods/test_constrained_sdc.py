import numpy as np
import pytest

from daelab.impl.base.datatypes.node_list import NodeList
from daelab.impl.base.datatypes.semiexplicit import SemiexplicitArray
from daelab.impl.base.methods.sdc import SDCMethod
from daelab.impl.base.node_solvers.node_solvers import (
    LinearDirectSolve,
    Newton,
    NodeSolver,
)
from daelab.impl.base.nodesystems.semiexplicit_node_system import (
    SemiexplicitNodeSystem,
)
from daelab.impl.methods.sdc_methods.constrained_sdc import (
    ConstrainedSDCBase,
    ConstrainedSDC,
)
from daelab.impl.problems.linear_manufactured_dae import LinearManufacturedDAE
from daelab.impl.problems.linear_ascher_petzold_dae import LinearAscherPetzoldDAE
from daelab.impl.problems.linear_stiff_dae import LinearStiffDAE

from qmat import QDELTA_GENERATORS


class DummyQDeltaGenerator:
    def __init__(self, qGen):
        self.gGen = qGen

    def getQDelta(self, k: int = None):
        return np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 4.0], [0.0, 0.0, 0.0]])


class RecordingSolver(NodeSolver):
    """
    Records every node system it gets. Delegates to ``inner`` if given,
    otherwise returns x with x.diff = rhs.diff and x.alg = 0 (stub).
    """

    def __init__(self, inner=None):
        self.inner = inner
        self.calls = []

    def solve(self, system, x0):
        guess = x0.copy()
        if self.inner is not None:
            x = self.inner.solve(system, x0)
        else:
            x = x0.copy()
            x.diff[...] = system.rhs.diff[...]
            x.alg[...] = 0.0
        self.calls.append(
            {
                "system": system,
                "rhs": system.rhs.copy(),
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


def make_method(problem, num_nodes, QD_type, **kwargs):
    sdc_c = ConstrainedSDC(
        num_nodes=num_nodes, quad_type="RADAU-RIGHT", QD_type=QD_type, **kwargs
    )

    sdc_c.setup(problem=problem)

    return sdc_c


def snapshot(node_list):
    """Independent copy of all node values (flat() may return a view)."""
    return [node.flat().copy() for node in node_list]


def assert_unchanged(node_list, snap):
    for node, values in zip(node_list, snap, strict=True):
        assert np.array_equal(node.flat(), values)


def random_u(problem, seed):
    rng = np.random.default_rng(seed)
    u = problem.dtype_u(problem.init)
    u.diff[...] = rng.standard_normal(problem.nvars_diff)
    u.alg[...] = rng.standard_normal(problem.nvars_alg)
    return u


def start(method, problem, t, dt):
    method.u[0] = problem.u_exact(t)
    method.init_node_values(t, dt)
    return method, [t] + [t + dt * node for node in method.nodes]


def test_init_passes_parameters_to_method():
    kwargs = {"num_nodes": 4, "quad_type": "RADAU-RIGHT", "QD_type": "IE"}
    sdc_c, sdc = ConstrainedSDC(**kwargs), SDCMethod(**kwargs)

    assert isinstance(sdc_c, SDCMethod)
    assert sdc_c.num_nodes == 4
    assert np.array_equal(sdc_c.nodes, sdc.nodes)
    assert np.array_equal(sdc_c.Q, sdc.Q)


def test_initial_guess_per_class():
    assert ConstrainedSDCBase.INITIAL_GUESSES == ("spread", "impl_euler", "expl_euler")
    assert ConstrainedSDCBase.INITIAL_GUESSES == ConstrainedSDC.INITIAL_GUESSES


def test_default_initial_guess_is_spread():
    sdc_c = ConstrainedSDC(3, "RADAU-RIGHT", "IE")
    assert sdc_c.initial_guess == "spread"


def test_unknown_initial_guess_raises_value_error():
    match = "Unknown initial guess"
    with pytest.raises(ValueError, match=match):
        ConstrainedSDC(3, "RADAU-RIGHT", "IE", initial_guess="runge_kutta")


def test_implicit_euler_steps():
    t, dt = 0.0, 0.01
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "LU", initial_guess="impl_euler")
    method, tau = start(method, problem, t, dt)

    for m in range(1, method.num_nodes + 1):
        h = tau[m] - tau[m - 1]
        u, u_prev = method.u[m], method.u[m - 1]
        lhs = u.diff[...] - h * problem.f_diff(u, tau[m])[...]
        np.testing.assert_allclose(lhs, u_prev.diff[...], atol=1e-12)
        np.testing.assert_allclose(problem.f_alg(u, tau[m])[...], 0.0, atol=1e-12)


def test_explicit_euler_steps():
    t, dt = 0.0, 0.01
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "LU", initial_guess="expl_euler")
    method, tau = start(method, problem, t, dt)

    for m in range(1, method.num_nodes + 1):
        h = tau[m] - tau[m - 1]
        u, u_prev = method.u[m], method.u[m - 1]
        expected = u_prev.diff[...] + h * problem.f_diff(u_prev, tau[m - 1])[...]
        np.testing.assert_allclose(expected, u.diff[...], atol=1e-12)
        np.testing.assert_allclose(problem.f_alg(u, tau[m])[...], 0.0, atol=1e-12)


@pytest.mark.parametrize("guess", ["impl_euler", "expl_euler"])
def test_initial_value_is_not_changed(guess):
    t, dt = 0.0, 0.01
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "LU", initial_guess=guess)
    method, tau = start(method, problem, t, dt)

    np.testing.assert_array_equal(method.u[0].flat(), problem.u_exact(t).flat())


@pytest.mark.parametrize("QD_type", ["IE", "LU", "MIN-SR-S"])
@pytest.mark.parametrize("num_nodes", [2, 3, 4, 5])
def test_QD_attributes_are_correctly_stored(QD_type, num_nodes):
    kwargs = {"num_nodes": num_nodes, "quad_type": "RADAU-RIGHT", "QD_type": QD_type}
    sdc_c = ConstrainedSDC(**kwargs)

    assert sdc_c.QD_type == QD_type
    assert isinstance(sdc_c.QD, np.ndarray)
    assert sdc_c.QD.shape == (num_nodes, num_nodes)


def test_get_QDelta_should_raise_value_error_if_matrix_is_upper_triangular(
    monkeypatch,
):
    monkeypatch.setitem(QDELTA_GENERATORS, "TRIU", DummyQDeltaGenerator)

    err_msg_match = "QDelta matrix must be of lower-triangular form!"
    with pytest.raises(ValueError, match=err_msg_match):
        ConstrainedSDC(num_nodes=3, quad_type="RADAU-RIGHT", QD_type="TRIU")


def test_get_QDelta_returns_lower_triangular_matrix():
    num_nodes = 3
    quad_type = "RADAU-RIGHT"
    QD_type = "IE"
    sdc = ConstrainedSDC(num_nodes=num_nodes, quad_type=quad_type, QD_type=QD_type)

    QD = sdc.get_QDelta(QD_type=QD_type)
    assert isinstance(QD, np.ndarray)
    assert QD.shape == (num_nodes, num_nodes)


@pytest.mark.parametrize("QD_type", ["BE", "LU", "VDHS", "MIN3", "MIN-SR-FLEX"])
def test_QDelta_generator_works_for_a_collection_of_QD_matrices(QD_type):
    ConstrainedSDC(num_nodes=3, quad_type="RADAU-RIGHT", QD_type=QD_type)


def test_sweep_uses_QD_of_sweep_k(check_sweeps_use_QD_of_sweep_k):
    """Also covers IMEXConstrainedSDC, which uses the same sweep."""
    check_sweeps_use_QD_of_sweep_k(
        lambda QD_type: ConstrainedSDC(3, "RADAU-RIGHT", QD_type),
        LinearStiffDAE(),
    )


@pytest.mark.parametrize("QD_type", ["IE", "LU", "MIN-SR-S"])
@pytest.mark.parametrize("num_nodes", [2, 3, 4, 5])
def test_compute_defect_equals_dt_times_Q_minus_QD_applied_to_f(
    num_nodes, QD_type, dt=0.5
):
    problem = LinearManufacturedDAE()
    sdc_c = make_method(problem, num_nodes, QD_type)

    t = 0.0
    u0 = problem.u_exact(t)

    sdc_c.u[0] = u0.copy()
    sdc_c.init_node_values(t, dt)

    u_before, f_before = snapshot(sdc_c.u), snapshot(sdc_c.f)
    F = np.stack([sdc_c.f[j + 1].diff.values for j in range(num_nodes)])

    defect = sdc_c.compute_defect(dt)

    expected = dt * np.tensordot(sdc_c.Q - sdc_c.QD, F, axes=(1, 0))
    assert isinstance(defect, NodeList) and len(defect) == num_nodes

    for m in range(num_nodes):
        assert isinstance(defect[m], SemiexplicitArray)
        assert np.allclose(defect[m].diff, expected[m], rtol=0.0, atol=1e-14)
        assert np.all(defect[m].alg.values == 0.0)

    assert_unchanged(sdc_c.u, u_before)
    assert_unchanged(sdc_c.f, f_before)


@pytest.mark.parametrize("num_nodes", [3, 4, 5])
@pytest.mark.parametrize("QD_type", ["IE", "EE", "LU", "MIN-SR-S", "MIN-SR-NS"])
def test_update_node_values_correctly_updates_values_at_nodes_for_index_one_problem(
    num_nodes,
    QD_type,
    t=0.0,
    dt=0.01,
):
    problem = LinearManufacturedDAE()
    sdc_c = make_method(problem, num_nodes, QD_type)

    sdc_c.u[0] = problem.u_exact(t)
    sdc_c.init_node_values(t, dt)

    for k in range(2 * num_nodes):
        sdc_c.update_node_values(t, dt, k + 1)

    u = sdc_c.u

    u_ex = problem.u_exact(t + dt)
    assert np.allclose(u[-1].diff[:], u_ex.diff[:], rtol=0.0, atol=2e-12)
    assert np.allclose(u[-1].alg[:], u_ex.alg[:], rtol=0.0, atol=2e-12)


@pytest.mark.parametrize("num_nodes", [4, 5])
@pytest.mark.parametrize("QD_type", ["IE", "LU", "MIN-SR-S"])
def test_update_node_values_correctly_updates_values_at_nodes_for_index_two_problem(
    num_nodes,
    QD_type,
    t=0.0,
    dt=0.01,
):
    problem = LinearAscherPetzoldDAE()
    sdc_c = make_method(problem, num_nodes, QD_type)

    sdc_c.u[0] = problem.u_exact(t)
    sdc_c.init_node_values(t, dt)

    for k in range(12):
        sdc_c.update_node_values(t, dt, k + 1)

    u = sdc_c.u

    u_ex = problem.u_exact(t + dt)
    assert np.allclose(u[-1].diff[:], u_ex.diff[:], rtol=0.0, atol=3e-9)
    assert np.allclose(u[-1].alg[:], u_ex.alg[:], rtol=0.0, atol=4e-6)


@pytest.mark.parametrize("num_nodes", [4, 5])
@pytest.mark.parametrize("QD_type", ["IE", "LU", "MIN-SR-S"])
def test_update_node_values_decreases_residual_down_to_collocation_solution(
    num_nodes, QD_type, t=0.0, dt=0.01
):
    problem = LinearManufacturedDAE()
    sdc_c = make_method(problem, num_nodes, QD_type)

    sdc_c.u[0] = problem.u_exact(t)
    sdc_c.init_node_values(t, dt)

    res = []
    for k in range(12):
        sdc_c.update_node_values(t, dt, k + 1)
        res.append(float(sdc_c.compute_residual(dt)))

    assert all(r1 <= r0 or r1 < 1e-13 for r0, r1 in zip(res, res[1:], strict=False))
    assert res[-1] < 1e-13

    u_converged = snapshot(sdc_c.u)
    sdc_c.update_node_values(t, dt, 13)
    for node, values in zip(sdc_c.u, u_converged, strict=False):
        assert np.allclose(node.flat(), values, rtol=0.0, atol=1e-14)


def test_compute_residual_is_max_norm_over_nodes_and_components(t=0.0, dt=0.5):
    problem = LinearAscherPetzoldDAE()

    num_nodes = 3
    sdc_c = ConstrainedSDC(num_nodes=num_nodes, quad_type="RADAU-RIGHT", QD_type="IE")

    sdc_c.setup(problem=problem)

    tau = [t + dt * node for node in sdc_c.nodes]

    sdc_c.u[0] = problem.u_exact(t)
    sdc_c.f[0] = problem.f(sdc_c.u[0], t)

    # Initialization of provisional solution by spreading it to each node
    for m in range(1, sdc_c.num_nodes + 1):
        sdc_c.u[m] = problem.u_exact(tau[m - 1])
        sdc_c.f[m] = problem.f(sdc_c.u[m], tau[m - 1])

    residual = sdc_c.compute_residual(dt)

    u0 = problem.u_exact(t)

    expected_res_norm = []
    expected_res = NodeList(problem.dtype_u, problem.init, sdc_c.num_nodes - 1)
    for m in range(sdc_c.num_nodes):
        expected_res[m].diff[:] += u0.diff[:] - sdc_c.u[m + 1].diff[:]
        for j in range(sdc_c.num_nodes):
            expected_res[m].diff[:] += dt * sdc_c.Q[m, j] * sdc_c.f[j + 1].diff[:]

        expected_res_norm.append(max(abs(expected_res[m].diff[:])))

    expected_residual = max(expected_res_norm)

    assert np.isclose(residual, expected_residual, rtol=0.0, atol=1e-14)
    for m in range(sdc_c.num_nodes):
        assert np.isclose(expected_res[m].alg, 0.0, rtol=0.0, atol=1e-14)


def test_f_implicit_is_full_differential_rhs():
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "IE")
    u, t = random_u(problem, 0), 0.3

    np.testing.assert_allclose(method.f_implicit(u, t)[...], problem.f_diff(u, t)[...])
    for block, ref in zip(
        method.jac_f_implicit(u, t), problem.jac_f_diff(u, t), strict=True
    ):
        np.testing.assert_allclose(block, ref)


def test_f_explicit_is_None():
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "IE")
    u, t = random_u(problem, 0), 0.3

    assert method.f_explicit(u, t) is None


def test_f_impl_at_returns_differential_rhs_at_node():
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "IE")

    t, dt = 0.0, 0.5
    u0 = problem.u_exact(t)
    method.u[0] = u0.copy()
    method.init_node_values(t, dt)

    for m in range(1, method.num_nodes + 1):
        assert np.array_equal(method.f[m].diff, method.f_impl_at(m))


def test_f_expl_at_returns_None():
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "IE")

    t, dt = 0.0, 0.5
    u0 = problem.u_exact(t)
    method.u[0] = u0.copy()
    method.init_node_values(t, dt)

    for m in range(1, method.num_nodes + 1):
        assert method.f_expl_at(m) is None


def test_node_system_has_expected_parameters():
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "IE")
    rhs, t, alpha = random_u(problem, 1), 0.3, 0.05

    system = method.node_system(t, alpha, rhs)

    assert isinstance(system, SemiexplicitNodeSystem)
    assert system.problem is problem
    assert system.t == t
    assert system.c == alpha
    assert system.rhs is rhs
    assert system.f_diff == method.f_implicit
    assert system.jac_f_diff == method.jac_f_implicit
    assert system.base is None
    assert system.s_diff == system.s_alg == 1.0


def test_node_system_residual_is_constrained_sdc_equation():
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "IE")
    rhs, x, t, alpha = random_u(problem, 2), random_u(problem, 3), 0.3, 0.05

    residual = method.node_system(t, alpha, rhs).residual(x)

    expected_diff = x.diff[...] - alpha * problem.f_diff(x, t)[...] - rhs.diff[...]
    expected_alg = problem.f_alg(x, t)[...]
    np.testing.assert_allclose(residual, np.concatenate([expected_diff, expected_alg]))


def test_node_solver_defaults_to_problem_choice():
    assert isinstance(
        make_method(LinearStiffDAE(), 3, "IE").node_solver, LinearDirectSolve
    )


def test_explicitly_passed_node_solver_is_used():
    method = make_method(LinearStiffDAE(), 3, "IE", node_solver=Newton(tol=1e-10))
    assert isinstance(method.node_solver, Newton)
    assert method.node_solver.tol == 1e-10


Y0, F_OLD, F_NEW = 2.0, 3.0, 5.0


@pytest.mark.parametrize("QD_type", ["IE", "LU"])
def test_update_passes_expected_system_per_node(QD_type, t=0.0, dt=0.5):
    solver = RecordingSolver()
    problem = ConstantRhsProblem(F_NEW, solver)
    method = make_method(problem, 3, QD_type)
    method.u[0][:] = ((Y0,), (0.0,))
    for j in range(1, 4):
        method.u[j][:] = ((7.0 * j,), (0.0,))
        method.f[j][:] = ((F_OLD,), (0.0,))
    tau = [t + dt * node for node in method.nodes]

    method.update_node_values(t, dt, 1)

    Q, QD, M = method.Q, method.QD, method.num_nodes
    assert len(solver.calls) == M, "Solver must be called once per node."
    for m, call in enumerate(solver.calls):
        system = call["system"]
        expected_rhs = (
            Y0
            + dt * sum((Q[m, j] - QD[m, j]) * F_OLD for j in range(M))
            + dt * sum(QD[m, j] * F_NEW for j in range(m))
        )
        assert isinstance(system, SemiexplicitNodeSystem)
        assert np.isclose(system.c, dt * QD[m, m])
        assert np.isclose(system.t, tau[m])
        assert system.f_diff == method.f_implicit
        assert np.allclose(call["rhs"].diff[...], expected_rhs, rtol=0.0, atol=1e-14)
        assert np.all(call["guess"].diff[...] == 7.0 * (m + 1)), (
            "Guess is not the old node value."
        )
        assert np.allclose(
            method.u[m + 1].diff[...], expected_rhs, rtol=0.0, atol=1e-14
        )
        assert np.allclose(method.f[m + 1].diff[...], F_NEW), (
            "f not evaluated at new value."
        )
    assert np.all(method.u[0].diff[...] == Y0), "Initial value has been changed."


@pytest.mark.parametrize("QD_type", ["IE", "LU"])
def test_each_node_value_solves_its_node_system(QD_type, t=0.0, dt=0.01):
    problem = LinearStiffDAE()
    solver = RecordingSolver(inner=LinearDirectSolve())
    method = make_method(problem, 3, QD_type, node_solver=solver)
    method, tau = start(method, problem, t, dt)

    method.update_node_values(t, dt, 1)

    for m, call in enumerate(solver.calls):
        np.testing.assert_allclose(method.u[m + 1].flat(), call["result"].flat())
        np.testing.assert_allclose(
            call["system"].residual(method.u[m + 1]), 0.0, atol=1e-10
        )


@pytest.mark.parametrize("QD_type", ["IE", "LU"])
def test_solver_choice_does_not_change_the_sweep(QD_type, t=0.0, dt=0.01):
    problem = LinearStiffDAE()
    direct = make_method(problem, 3, QD_type, node_solver=LinearDirectSolve())
    newton = make_method(problem, 3, QD_type, node_solver=Newton(tol=1e-12))
    for method in (direct, newton):
        method, tau = start(method, problem, t, dt)

    for k in range(3):
        direct.update_node_values(t, dt, k + 1)
        newton.update_node_values(t, dt, k + 1)
        np.testing.assert_allclose(
            newton.u.as_flat(), direct.u.as_flat(), rtol=1e-12, atol=1e-12
        )
