import numpy as np
import pytest

from daelab.impl.base.datatypes.node_list import NodeList
from daelab.impl.base.datatypes.semiexplicit import (
    SemiexplicitArray,
    SemiexplicitIMEXArray,
)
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
from daelab.impl.methods.sdc_methods.imex_constrained_sdc import IMEXConstrainedSDC
from daelab.impl.problems.linear_stiff_dae import LinearStiffDAE
from daelab.impl.simulation.time_stepper import TimeStepper

from qmat import QDELTA_GENERATORS


C_IMPL_OLD, C_EXPL_OLD = 3.0, 4.0
C_IMPL_NEW, C_EXPL_NEW = 5.0, 6.0
Y0 = 2.0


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


class ConstantRhsIMEXProblem:
    """
    Stub: f_impl, f_expl and g are constant, solve_system_imex returns rhs
    and records its arguments.
    """

    dtype_u = dtype_f = SemiexplicitArray
    dtype_f_imex = SemiexplicitIMEXArray
    supports_imex = True

    def __init__(self, c_impl, c_expl, solver):
        self.nvars_diff, self.nvars_alg = (1,), (1,)
        self.init = (self.nvars_diff, self.nvars_alg, float)
        self.c_impl = c_impl
        self.c_expl = c_expl
        self.solver = solver

    def f_imex(self, u, t):
        r = self.dtype_f_imex(self.init)
        r[:] = (((self.c_impl,), (self.c_expl,)), (0.0,))
        return r

    def f(self, u, t):
        r = self.dtype_f(self.init)
        r[:] = ((self.c_impl + self.c_expl,), (0.0,))
        return r

    def f_diff_impl(self, u, t):
        return self.f_imex(u, t).diff.impl

    def jac_f_diff_impl(self, u, t):
        raise NotImplementedError

    def f_alg(self, u, t):
        return self.f(u, t).alg

    def default_node_solver(self):
        return self.solver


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


def make_method(problem, num_nodes, QD_type, QE_type, imex=True, **kwargs):
    if imex:
        sdc = IMEXConstrainedSDC(
            num_nodes=num_nodes,
            quad_type="RADAU-RIGHT",
            QD_type=QD_type,
            QE_type=QE_type,
            **kwargs,
        )
    else:
        sdc = ConstrainedSDC(
            num_nodes=num_nodes,
            quad_type="RADAU-RIGHT",
            QD_type=QD_type,
            **kwargs,
        )

    sdc.setup(problem=problem)

    return sdc


@pytest.mark.parametrize("QD_type", ["IE", "LU", "MIN-SR-S", "MIN-SR-NS"])
@pytest.mark.parametrize("QE_type", ["EE", "PIC"])
@pytest.mark.parametrize("num_nodes", [2, 3, 4, 5])
def test_QD_QE_attributes_are_correctly_stored(QD_type, QE_type, num_nodes):
    kwargs = {
        "num_nodes": num_nodes,
        "quad_type": "RADAU-RIGHT",
        "QD_type": QD_type,
        "QE_type": QE_type,
    }
    sdc_c = IMEXConstrainedSDC(**kwargs)

    assert sdc_c.QD_type == QD_type and sdc_c.QE_type == QE_type
    assert isinstance(sdc_c.QD, np.ndarray) and isinstance(sdc_c.QE, np.ndarray)
    assert sdc_c.QD.shape == sdc_c.QE.shape == (num_nodes, num_nodes)


def test_imex_sdc_c_initial_guess_per_class():
    assert ConstrainedSDCBase.INITIAL_GUESSES == ("spread", "impl_euler", "expl_euler")
    assert ConstrainedSDCBase.INITIAL_GUESSES == IMEXConstrainedSDC.INITIAL_GUESSES


def test_imex_sdc_c_default_initial_guess_is_spread():
    imex_sdc_c = IMEXConstrainedSDC(3, "RADAU-RIGHT", "IE", "EE")
    assert imex_sdc_c.initial_guess == "spread"


def test_unknown_initial_guess_for_imex_sdc_c_raises_value_error():
    match = "Unknown initial guess"
    with pytest.raises(ValueError, match=match):
        ConstrainedSDC(3, "RADAU-RIGHT", "IE", initial_guess="runge_kutta")


def test_explicit_euler_steps_for_imex_sdc_c():
    t, dt = 0.0, 0.01
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "LU", "EE", initial_guess="expl_euler")
    method, tau = start(method, problem, t, dt)

    for m in range(1, method.num_nodes + 1):
        h = tau[m] - tau[m - 1]
        u, u_prev = method.u[m], method.u[m - 1]
        expected = u_prev.diff[...] + h * problem.f_diff(u_prev, tau[m - 1])[...]
        np.testing.assert_allclose(expected, u.diff[...], atol=1e-12)
        np.testing.assert_allclose(problem.f_alg(u, tau[m])[...], 0.0, atol=1e-12)


def test_imex_euler_steps_treats_explicit_part_explicitly():
    t, dt = 0.0, 0.01
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "LU", "EE", initial_guess="impl_euler")
    method, tau = start(method, problem, t, dt)

    for m in range(1, method.num_nodes + 1):
        h = tau[m] - tau[m - 1]
        u, u_prev = method.u[m], method.u[m - 1]
        lhs = u.diff[...] - h * problem.f_diff_impl(u, tau[m])[...]
        rhs = u_prev.diff[...] + h * problem.f_diff_expl(u_prev, tau[m - 1])[...]
        np.testing.assert_allclose(lhs, rhs, atol=1e-12)
        np.testing.assert_allclose(problem.f_alg(u, tau[m])[...], 0.0, atol=1e-12)


@pytest.mark.parametrize("guess", ["impl_euler", "expl_euler"])
def test_imex_sdc_c_initial_value_is_not_changed(guess):
    t, dt = 0.0, 0.01
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "LU", "EE", initial_guess="impl_euler")
    method, tau = start(method, problem, t, dt)

    np.testing.assert_array_equal(method.u[0].flat(), problem.u_exact(t).flat())


def test_get_QDelta_explicit_should_raise_value_error_if_matrix_is_upper_triangular(
    monkeypatch,
):
    monkeypatch.setitem(QDELTA_GENERATORS, "TRIU", DummyQDeltaGenerator)

    err_msg_match = "Explicit QDelta matrix must be of lower-triangular form!"
    with pytest.raises(ValueError, match=err_msg_match):
        IMEXConstrainedSDC(
            num_nodes=3, quad_type="RADAU-RIGHT", QD_type="IE", QE_type="TRIU"
        )


def test_get_QDelta_implicit_should_raise_value_error_if_matrix_is_upper_triangular(
    monkeypatch,
):
    monkeypatch.setitem(QDELTA_GENERATORS, "TRIU", DummyQDeltaGenerator)

    err_msg_match = "QDelta matrix must be of lower-triangular form!"
    with pytest.raises(ValueError, match=err_msg_match):
        IMEXConstrainedSDC(
            num_nodes=3, quad_type="RADAU-RIGHT", QD_type="TRIU", QE_type="EE"
        )


def test_get_QDelta_explicit_should_raise_value_error_if_diagonal_entries_are_nonzero():
    err_msg_match = "Explicit QDelta matrix must have zero diagonal entries."
    with pytest.raises(ValueError, match=err_msg_match):
        IMEXConstrainedSDC(
            num_nodes=3, quad_type="RADAU-RIGHT", QD_type="IE", QE_type="IE"
        )


@pytest.mark.parametrize("QD_type", ["IE", "LU", "MIN-SR-S"])
@pytest.mark.parametrize("QE_type", ["EE", "PIC"])
@pytest.mark.parametrize("num_nodes", [2, 3, 4, 5])
def test_compute_defect_equals_dt_times_Q_minus_QD_f_impl_plus_Q_minus_QE_f_expl(
    num_nodes, QD_type, QE_type, dt=0.5
):
    problem = LinearStiffDAE()
    imex_sdc_c = make_method(problem, num_nodes, QD_type, QE_type)

    t = 0.0
    u0 = problem.u_exact(t)

    imex_sdc_c.u[0] = u0.copy()
    imex_sdc_c.init_node_values(t, dt)

    u_before, f_before = snapshot(imex_sdc_c.u), snapshot(imex_sdc_c.f)
    F_impl = np.stack([imex_sdc_c.f[j + 1].diff.impl[:] for j in range(num_nodes)])
    F_expl = np.stack([imex_sdc_c.f[j + 1].diff.expl[:] for j in range(num_nodes)])

    defect = imex_sdc_c.compute_defect(dt)

    expected = dt * np.tensordot(imex_sdc_c.Q - imex_sdc_c.QD, F_impl, axes=(1, 0))
    expected += dt * np.tensordot(imex_sdc_c.Q - imex_sdc_c.QE, F_expl, axes=(1, 0))
    assert isinstance(defect, NodeList) and len(defect) == num_nodes

    for m in range(num_nodes):
        assert isinstance(defect[m], SemiexplicitArray)
        assert np.allclose(defect[m].diff, expected[m], rtol=0.0, atol=3e-13)
        assert np.all(defect[m].alg.values == 0.0)

    assert_unchanged(imex_sdc_c.u, u_before)
    assert_unchanged(imex_sdc_c.f, f_before)


@pytest.mark.parametrize("num_nodes", [3, 4, 5])
@pytest.mark.parametrize("QD_type", ["IE", "LU", "MIN-SR-S"])
@pytest.mark.parametrize("QE_type", ["EE", "PIC"])
def test_update_node_values_correctly_updates_values_at_nodes_for_index_one_problem(
    num_nodes,
    QD_type,
    QE_type,
    t=0.0,
    dt=0.01,
):
    sdc = IMEXConstrainedSDC(
        num_nodes=num_nodes, quad_type="RADAU-RIGHT", QD_type=QD_type, QE_type=QE_type
    )
    problem = LinearStiffDAE()

    maxiter, restol = 45, 1e-14
    stepper = TimeStepper(problem=problem, method=sdc, maxiter=maxiter, restol=restol)
    prob = stepper.problem

    u_init = prob.u_exact(t)
    u_end = stepper.step(u_init, t, dt)

    u_ex = problem.u_exact(t + dt)
    assert np.allclose(u_end.diff[:], u_ex.diff[:], rtol=0.0, atol=3e-11)
    assert np.allclose(u_end.alg[:], u_ex.alg[:], rtol=0.0, atol=3e-11)


@pytest.mark.parametrize("num_nodes", [4, 5])
@pytest.mark.parametrize("QD_type", ["IE", "LU", "MIN-SR-S"])
@pytest.mark.parametrize("QE_type", ["EE", "PIC"])
def test_update_node_values_decreases_residual_down_to_collocation_solution(
    num_nodes, QD_type, QE_type, t=0.0, dt=0.01
):
    problem = LinearStiffDAE()
    sdc_c = make_method(problem, num_nodes, QD_type, QE_type)

    sdc_c.u[0] = problem.u_exact(t)
    sdc_c.init_node_values(t, dt)

    res = []
    for k in range(45):
        sdc_c.update_node_values(t, dt, k + 1)
        res.append(float(sdc_c.compute_residual(dt)))

    assert res[-1] < 5e-10

    u_converged = snapshot(sdc_c.u)
    sdc_c.update_node_values(t, dt, 46)
    for node, values in zip(sdc_c.u, u_converged, strict=True):
        assert np.allclose(node.flat(), values, rtol=0.0, atol=1e-10)


def test_compute_residual_in_imex_sdc_is_max_norm_over_nodes_and_components(
    t=0.0, dt=0.5
):
    problem = LinearStiffDAE()

    num_nodes = 3
    imex_sdc_c = IMEXConstrainedSDC(
        num_nodes=num_nodes, quad_type="RADAU-RIGHT", QD_type="IE", QE_type="EE"
    )

    imex_sdc_c.setup(problem=problem)

    tau = [t + dt * node for node in imex_sdc_c.nodes]

    imex_sdc_c.u[0] = problem.u_exact(t)
    imex_sdc_c.f[0] = imex_sdc_c.eval_f(imex_sdc_c.u[0], t)

    # Initialization of provisional solution by spreading it to each node
    for m in range(1, imex_sdc_c.num_nodes + 1):
        imex_sdc_c.u[m] = problem.u_exact(tau[m - 1])
        imex_sdc_c.f[m] = imex_sdc_c.eval_f(imex_sdc_c.u[m], tau[m - 1])

    residual = imex_sdc_c.compute_residual(dt)

    u0 = problem.u_exact(t)

    expected_res_norm = []
    expected_res = NodeList(problem.dtype_u, problem.init, imex_sdc_c.num_nodes - 1)
    for m in range(imex_sdc_c.num_nodes):
        expected_res[m].diff[:] += u0.diff[:] - imex_sdc_c.u[m + 1].diff[:]
        for j in range(imex_sdc_c.num_nodes):
            expected_res[m].diff[:] += (
                dt * imex_sdc_c.Q[m, j] * imex_sdc_c.f[j + 1].diff.full_rhs[:]
            )

        expected_res_norm.append(np.max(np.abs(expected_res[m].diff[:])))

    expected_residual = np.max(expected_res_norm)

    assert np.isclose(residual, expected_residual, rtol=0.0, atol=1e-14)
    for m in range(imex_sdc_c.num_nodes):
        assert np.isclose(expected_res[m].alg, 0.0, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("num_nodes", [3, 4, 5])
@pytest.mark.parametrize("QD_type", ["IE", "LU", "MIN-SR-S"])
def test_results_of_both_sdc_c_schemes_match(num_nodes, QD_type, t=0.0, dt=0.01):
    imex_sdc_c = IMEXConstrainedSDC(
        num_nodes=num_nodes, quad_type="RADAU-RIGHT", QD_type=QD_type, QE_type="EE"
    )
    sdc_c = ConstrainedSDC(
        num_nodes=num_nodes, quad_type="RADAU-RIGHT", QD_type=QD_type
    )
    problem = LinearStiffDAE()

    maxiter, restol = 45, 1e-14
    imex_stepper = TimeStepper(
        problem=problem, method=imex_sdc_c, maxiter=maxiter, restol=restol
    )
    stepper = TimeStepper(problem=problem, method=sdc_c, maxiter=maxiter, restol=restol)
    prob = stepper.problem

    u_init = prob.u_exact(t)
    u_end_imex, u_end = imex_stepper.step(u_init, t, dt), stepper.step(u_init, t, dt)

    u_ex = problem.u_exact(t + dt)
    assert np.allclose(u_end.diff[:], u_ex.diff[:], rtol=0.0, atol=3e-11)
    assert np.allclose(u_end.alg[:], u_ex.alg[:], rtol=0.0, atol=3e-11)
    assert np.allclose(u_end_imex.diff[:], u_ex.diff[:], rtol=0.0, atol=3e-11)
    assert np.allclose(u_end_imex.alg[:], u_ex.alg[:], rtol=0.0, atol=3e-11)
    assert np.allclose(u_end_imex.diff[:], u_end.diff[:], rtol=0.0, atol=3e-11)
    assert np.allclose(u_end_imex.alg[:], u_end.alg[:], rtol=0.0, atol=3e-11)


def test_f_implicit_is_only_the_implicit_part():
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "IE", "EE")
    u, t = random_u(problem, 0), 0.3

    np.testing.assert_allclose(
        method.f_implicit(u, t)[...], problem.f_diff_impl(u, t)[...]
    )
    for block, ref in zip(
        method.jac_f_implicit(u, t), problem.jac_f_diff_impl(u, t), strict=True
    ):
        np.testing.assert_allclose(block, ref)


def test_f_implicit_differs_from_full_rhs():
    """Guards against accidentally treating all of f implicitly."""
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "IE", "EE")
    u, t = random_u(problem, 0), 0.3

    assert not np.allclose(method.f_implicit(u, t)[...], problem.f_diff(u, t)[...])


def test_f_impl_at_returns_implicit_part_of_differential_rhs_at_node():
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "IE", "EE")

    t, dt = 0.0, 0.5
    u0 = problem.u_exact(t)
    method.u[0] = u0.copy()
    method.init_node_values(t, dt)

    for m in range(1, method.num_nodes + 1):
        assert np.array_equal(method.f[m].diff.impl, method.f_impl_at(m))


def test_f_expl_at_returns_explicit_part_of_differential_rhs_at_node():
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "IE", "EE")

    t, dt = 0.0, 0.5
    u0 = problem.u_exact(t)
    method.u[0] = u0.copy()
    method.init_node_values(t, dt)

    for m in range(1, method.num_nodes + 1):
        assert np.array_equal(method.f[m].diff.expl, method.f_expl_at(m))


def test_node_system_has_expected_parameters():
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "IE", "EE")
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


def test_node_system_residual_is_imex_constrained_sdc_equation():
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "IE", "EE")
    rhs, x, t, alpha = random_u(problem, 2), random_u(problem, 3), 0.3, 0.05

    residual = method.node_system(t, alpha, rhs).residual(x)

    expected_diff = x.diff[...] - alpha * problem.f_diff_impl(x, t)[...] - rhs.diff[...]
    expected_alg = problem.f_alg(x, t)[...]
    np.testing.assert_allclose(residual, np.concatenate([expected_diff, expected_alg]))


def test_node_solver_defaults_to_problem_choice():
    assert isinstance(
        make_method(LinearStiffDAE(), 3, "IE", "EE").node_solver, LinearDirectSolve
    )


def test_explicitly_passed_node_solver_is_used():
    method = make_method(LinearStiffDAE(), 3, "IE", "EE", node_solver=Newton(tol=1e-10))
    assert isinstance(method.node_solver, Newton)
    assert method.node_solver.tol == 1e-10


@pytest.mark.parametrize("QD_type", ["IE", "LU"])
@pytest.mark.parametrize("QE_type", ["EE", "PIC"])
def test_update_passes_expected_system_per_node(QD_type, QE_type, t=0.0, dt=0.5):
    solver = RecordingSolver()
    problem = ConstantRhsIMEXProblem(C_IMPL_NEW, C_EXPL_NEW, solver)
    method = make_method(problem, 3, QD_type, QE_type)
    method.u[0][:] = ((Y0,), (0.0,))
    for j in range(1, 4):
        method.u[j][:] = ((7.0 * j,), (0.0,))
        method.f[j][:] = (((C_IMPL_OLD,), (C_EXPL_OLD,)), (0.0,))
    tau = [t + dt * node for node in method.nodes]

    method.update_node_values(t, dt, 1)

    Q, QD, QE, M = method.Q, method.QD, method.QE, method.num_nodes
    assert len(solver.calls) == M, "Solver must be called once per node."
    for m, call in enumerate(solver.calls):
        system = call["system"]
        expected_rhs = (
            Y0
            + dt
            * sum(
                (Q[m, j] - QD[m, j]) * C_IMPL_OLD + (Q[m, j] - QE[m, j]) * C_EXPL_OLD
                for j in range(M)
            )
            + dt * sum(QD[m, j] * C_IMPL_NEW + QE[m, j] * C_EXPL_NEW for j in range(m))
        )
        assert isinstance(system, SemiexplicitNodeSystem)
        assert np.isclose(system.c, dt * QD[m, m]), "Factor must use QD, not QE."
        assert np.isclose(system.t, tau[m])
        assert system.f_diff == method.f_implicit
        assert np.allclose(call["rhs"].diff[...], expected_rhs, rtol=0.0, atol=1e-14)
        assert np.all(call["guess"].diff[...] == 7.0 * (m + 1)), (
            "Guess is not the old node value."
        )
        assert np.allclose(
            method.u[m + 1].diff[...], expected_rhs, rtol=0.0, atol=1e-14
        )

        f = method.f[m + 1]
        assert type(f) is SemiexplicitIMEXArray
        assert np.allclose(f.diff.impl[...], C_IMPL_NEW)
        assert np.allclose(f.diff.expl[...], C_EXPL_NEW)
    assert np.all(method.u[0].diff[...] == Y0), "Initial value has been changed."


@pytest.mark.parametrize("QD_type", ["IE", "LU"])
@pytest.mark.parametrize("QE_type", ["EE", "PIC"])
def test_each_node_value_solves_its_node_system(QD_type, QE_type, t=0.0, dt=0.01):
    problem = LinearStiffDAE()
    solver = RecordingSolver(inner=LinearDirectSolve())
    method = make_method(problem, 3, QD_type, QE_type, node_solver=solver)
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
    direct = make_method(problem, 3, QD_type, "EE", node_solver=LinearDirectSolve())
    newton = make_method(problem, 3, QD_type, "EE", node_solver=Newton(tol=1e-12))
    for method in (direct, newton):
        method, tau = start(method, problem, t, dt)

    for k in range(3):
        direct.update_node_values(t, dt, k + 1)
        newton.update_node_values(t, dt, k + 1)
        np.testing.assert_allclose(
            newton.u.as_flat(), direct.u.as_flat(), rtol=1e-12, atol=1e-12
        )


def test_sweep_uses_QD_of_sweep_k(check_sweeps_use_QD_of_sweep_k):
    check_sweeps_use_QD_of_sweep_k(
        lambda QD_type: IMEXConstrainedSDC(3, "RADAU-RIGHT", QD_type, "EE"),
        LinearStiffDAE(),
    )
