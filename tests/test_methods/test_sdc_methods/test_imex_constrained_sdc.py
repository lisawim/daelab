import numpy as np
import pytest

from daelab.impl.base.datatypes.node_list import NodeList
from daelab.impl.base.datatypes.semiexplicit import (
    SemiexplicitArray,
    SemiexplicitIMEXArray,
)
from daelab.impl.methods.sdc_methods.constrained_sdc import ConstrainedSDC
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


class ConstantRhsIMEXProblem:
    """
    Stub: f_impl, f_expl and g are constant, solve_system_imex returns rhs
    and records its arguments.
    """

    dtype_u = dtype_f = SemiexplicitArray
    dtype_f_imex = SemiexplicitIMEXArray

    def __init__(self, c_impl_new, c_expl_new):
        self.nvars_diff, self.nvars_alg = (1,), (1,)
        self.init = (self.nvars_diff, self.nvars_alg, float)
        self.c_impl_new = c_impl_new
        self.c_expl_new = c_expl_new
        self.calls = []

    def f(self, u, t):
        r = self.dtype_f(self.init)
        r[:] = ((self.c_impl_new + self.c_expl_new,), (0.0,))
        return r

    def f_imex(self, u, t):
        r = self.dtype_f_imex(self.init)
        r[:] = (((self.c_impl_new,), (self.c_expl_new,)), (0.0,))
        return r

    def solve_system_imex(self, factor, u0, t, rhs):
        self.calls.append((factor, t, u0.diff.values.copy(), rhs.diff.values.copy()))
        return rhs.copy()


def prepare_stub_run_imex(QI_type, QE_type):
    problem = ConstantRhsIMEXProblem(C_IMPL_NEW, C_EXPL_NEW)
    imex_sdc_c = make_method(problem, 3, QI_type, QE_type)
    imex_sdc_c.u[0][:] = ((Y0,), (0.0,))

    for j in range(1, 4):
        imex_sdc_c.u[j][:] = ((7.0 * j,), (0.0,))
        imex_sdc_c.f[j][:] = (((C_IMPL_OLD,), (C_EXPL_OLD,)), (0.0,))

    return problem, imex_sdc_c


def expected_rhs_imex(method, m, dt):
    """
    rhs_m = y0 + dt * sum_j [(Q - QI)_mj f_impl_old + (Q - QE)_mj f_expl_old]
               + dt * sum_{j<m} [QI_mj f_impl_new + QE_mj f_expl_new]
    """
    Q, QI, QE = method.Q, method.QI, method.QE
    M = method.num_nodes

    rhs = Y0
    rhs += dt * sum(
        (Q[m, j] - QI[m, j]) * C_IMPL_OLD + (Q[m, j] - QE[m, j]) * C_EXPL_OLD
        for j in range(M)
    )
    rhs += dt * sum(QI[m, j] * C_IMPL_NEW + QE[m, j] * C_EXPL_NEW for j in range(m))
    return rhs


def assert_unchanged(node_list, snap):
    for node, (diff, alg) in zip(node_list, snap, strict=False):
        assert np.array_equal(node.diff, diff)
        assert np.array_equal(node.alg, alg)


def make_method(problem, num_nodes, QI_type, QE_type, imex=True):
    if imex:
        sdc = IMEXConstrainedSDC(
            num_nodes=num_nodes,
            quad_type="RADAU-RIGHT",
            QI_type=QI_type,
            QE_type=QE_type,
        )
    else:
        sdc = ConstrainedSDC(
            num_nodes=num_nodes,
            quad_type="RADAU-RIGHT",
            QD_type=QI_type,
        )

    sdc.setup(problem=problem)

    return sdc


@pytest.mark.parametrize("QI_type", ["IE", "LU", "MIN-SR-S", "MIN-SR-NS"])
@pytest.mark.parametrize("QE_type", ["EE", "PIC"])
@pytest.mark.parametrize("num_nodes", [2, 3, 4, 5])
def test_QI_QE_attributes_are_correctly_stored(QI_type, QE_type, num_nodes):
    kwargs = {
        "num_nodes": num_nodes,
        "quad_type": "RADAU-RIGHT",
        "QI_type": QI_type,
        "QE_type": QE_type,
    }
    sdc_c = IMEXConstrainedSDC(**kwargs)

    assert sdc_c.QI_type == QI_type and sdc_c.QE_type == QE_type
    assert isinstance(sdc_c.QI, np.ndarray) and isinstance(sdc_c.QE, np.ndarray)
    assert sdc_c.QI.shape == sdc_c.QE.shape == (num_nodes, num_nodes)


def test_get_QDelta_explicit_should_raise_value_error_if_matrix_is_upper_triangular(
    monkeypatch,
):
    monkeypatch.setitem(QDELTA_GENERATORS, "TRIU", DummyQDeltaGenerator)

    err_msg_match = "Explicit QDelta matrix must be of lower-triangular form!"
    with pytest.raises(ValueError, match=err_msg_match):
        IMEXConstrainedSDC(
            num_nodes=3, quad_type="RADAU-RIGHT", QI_type="IE", QE_type="TRIU"
        )


def test_get_QDelta_implicit_should_raise_value_error_if_matrix_is_upper_triangular(
    monkeypatch,
):
    monkeypatch.setitem(QDELTA_GENERATORS, "TRIU", DummyQDeltaGenerator)

    err_msg_match = "Implicit QDelta matrix must be of lower-triangular form!"
    with pytest.raises(ValueError, match=err_msg_match):
        IMEXConstrainedSDC(
            num_nodes=3, quad_type="RADAU-RIGHT", QI_type="TRIU", QE_type="EE"
        )


def test_get_QDelta_explicit_should_raise_value_error_if_diagonal_entries_are_nonzero():
    err_msg_match = "Explicit QDelta matrix must have zero diagonal entries."
    with pytest.raises(ValueError, match=err_msg_match):
        IMEXConstrainedSDC(
            num_nodes=3, quad_type="RADAU-RIGHT", QI_type="IE", QE_type="IE"
        )


@pytest.mark.parametrize("QI_type", ["IE", "LU", "MIN-SR-S"])
@pytest.mark.parametrize("QE_type", ["EE", "PIC"])
@pytest.mark.parametrize("num_nodes", [2, 3, 4, 5])
def test_compute_defect_equals_dt_times_Q_minus_QI_f_impl_plus_Q_minus_QE_f_expl(
    num_nodes, QI_type, QE_type, dt=0.5
):
    problem = LinearStiffDAE()
    imex_sdc_c = make_method(problem, num_nodes, QI_type, QE_type)

    t = 0.0
    u0 = problem.u_exact(t)

    imex_sdc_c.u[0] = u0.copy()
    imex_sdc_c.init_node_values(t, dt)

    u_before, f_before = imex_sdc_c.u, imex_sdc_c.f
    F_impl = np.stack([imex_sdc_c.f[j + 1].diff.impl[:] for j in range(num_nodes)])
    F_expl = np.stack([imex_sdc_c.f[j + 1].diff.expl[:] for j in range(num_nodes)])

    defect = imex_sdc_c.compute_defect(dt)

    expected = dt * np.tensordot(imex_sdc_c.Q - imex_sdc_c.QI, F_impl, axes=(1, 0))
    expected += dt * np.tensordot(imex_sdc_c.Q - imex_sdc_c.QE, F_expl, axes=(1, 0))
    assert isinstance(defect, NodeList) and len(defect) == num_nodes

    for m in range(num_nodes):
        assert isinstance(defect[m], SemiexplicitArray)
        assert np.allclose(defect[m].diff, expected[m], rtol=0.0, atol=3e-13)
        assert np.all(defect[m].alg.values == 0.0)

    assert_unchanged(imex_sdc_c.u, u_before)
    assert_unchanged(imex_sdc_c.f, f_before)


@pytest.mark.parametrize("num_nodes", [3, 4, 5])
@pytest.mark.parametrize("QI_type", ["IE", "LU", "MIN-SR-S"])
@pytest.mark.parametrize("QE_type", ["EE", "PIC"])
def test_update_node_values_correctly_updates_values_at_nodes_for_index_one_problem(
    num_nodes,
    QI_type,
    QE_type,
    t=0.0,
    dt=0.01,
):
    sdc = IMEXConstrainedSDC(
        num_nodes=num_nodes, quad_type="RADAU-RIGHT", QI_type=QI_type, QE_type=QE_type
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


@pytest.mark.parametrize("QI_type", ["IE", "LU", "MIN-SR-S"])
@pytest.mark.parametrize("QE_type", ["EE", "PIC"])
def test_update_node_values_solves_each_node_with_expected_arguments(
    QI_type, QE_type, t=0.0, dt=0.5
):
    problem, imex_sdc_c = prepare_stub_run_imex(QI_type, QE_type)
    tau = [t + dt * node for node in imex_sdc_c.nodes]

    imex_sdc_c.update_node_values(t, dt)

    assert len(problem.calls) == imex_sdc_c.num_nodes
    for m, (factor, time, guess, rhs) in enumerate(problem.calls):
        expected = expected_rhs_imex(imex_sdc_c, m, dt)

        assert np.isclose(factor, dt * imex_sdc_c.QI[m, m])
        assert np.isclose(time, tau[m])
        assert np.all(guess == 7.0 * (m + 1)), (
            "Initial guess is not the old value at the node."
        )
        assert np.allclose(rhs, expected, rtol=0.0, atol=1e-14)
        assert np.allclose(imex_sdc_c.u[m + 1].diff[:], expected, rtol=0.0, atol=1e-14)

        f = imex_sdc_c.f[m + 1]
        assert type(f) is SemiexplicitIMEXArray
        assert np.allclose(f.diff.impl[:], C_IMPL_NEW)
        assert np.allclose(f.diff.expl[:], C_EXPL_NEW)

    assert np.all(imex_sdc_c.u[0].diff.values == Y0)


@pytest.mark.parametrize("num_nodes", [4, 5])
@pytest.mark.parametrize("QI_type", ["IE", "LU", "MIN-SR-S"])
@pytest.mark.parametrize("QE_type", ["EE", "PIC"])
def test_update_node_values_decreases_residual_down_to_collocation_solution(
    num_nodes, QI_type, QE_type, t=0.0, dt=0.01
):
    problem = LinearStiffDAE()
    sdc_c = make_method(problem, num_nodes, QI_type, QE_type)

    sdc_c.u[0] = problem.u_exact(t)
    sdc_c.init_node_values(t, dt)

    res = []
    for _ in range(45):
        sdc_c.update_node_values(t, dt)
        res.append(float(sdc_c.compute_residual(dt)))

    assert res[-1] < 5e-10

    u_converged = sdc_c.u
    sdc_c.update_node_values(t, dt)
    for node, (diff, alg) in zip(sdc_c.u, u_converged, strict=False):
        assert np.allclose(node.diff, diff, rtol=0.0, atol=1e-14)
        assert np.allclose(node.alg, alg, rtol=0.0, atol=1e-14)


def test_compute_residual_in_imex_sdc_is_max_norm_over_nodes_and_components(
    t=0.0, dt=0.5
):
    problem = LinearStiffDAE()

    num_nodes = 3
    imex_sdc_c = IMEXConstrainedSDC(
        num_nodes=num_nodes, quad_type="RADAU-RIGHT", QI_type="IE", QE_type="EE"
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
@pytest.mark.parametrize("QI_type", ["IE", "LU", "MIN-SR-S"])
def test_results_of_both_sdc_c_schemes_match(num_nodes, QI_type, t=0.0, dt=0.01):
    imex_sdc_c = IMEXConstrainedSDC(
        num_nodes=num_nodes, quad_type="RADAU-RIGHT", QI_type=QI_type, QE_type="EE"
    )
    sdc_c = ConstrainedSDC(
        num_nodes=num_nodes, quad_type="RADAU-RIGHT", QD_type=QI_type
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
