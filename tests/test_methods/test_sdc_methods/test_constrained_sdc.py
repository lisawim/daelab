import numpy as np
import pytest

from daelab.impl.base.datatypes.node_list import NodeList
from daelab.impl.base.datatypes.semiexplicit import SemiexplicitArray
from daelab.impl.base.methods.sdc import SDCMethod
from daelab.impl.methods.sdc_methods.constrained_sdc import ConstrainedSDC
from daelab.impl.problems.linear_manufactured_dae import LinearManufacturedDAE
from daelab.impl.problems.linear_ascher_petzold_dae import LinearAscherPetzoldDAE

from qmat import QDELTA_GENERATORS


class DummyQDeltaGenerator:
    def __init__(self, qGen):
        self.gGen = qGen

    def getQDelta(self, k: int = None):
        return np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 4.0], [0.0, 0.0, 0.0]])


class ConstantRhsProblem:
    """
    Stub: f is constant, solve_system returns rhs and records its arguments.
    """

    dtype_u = dtype_f = SemiexplicitArray

    def __init__(self, c_new):
        self.nvars_diff, self.nvars_alg = (1,), (1,)
        self.init = (self.nvars_diff, self.nvars_alg, float)
        self.c_new = c_new
        self.calls = []

    def f(self, u, t):
        r = self.dtype_f(self.init)
        r[:] = ((self.c_new,), (0.0,))
        return r

    def solve_system(self, factor, u0, t, rhs):
        self.calls.append((factor, t, u0.diff.values.copy(), rhs.diff.values.copy()))
        return rhs.copy()


def make_method(problem, num_nodes, QD_type):
    sdc_c = ConstrainedSDC(
        num_nodes=num_nodes, quad_type="RADAU-RIGHT", QD_type=QD_type
    )

    sdc_c.setup(problem=problem)

    return sdc_c


def assert_unchanged(node_list, snap):
    for node, (diff, alg) in zip(node_list, snap, strict=False):
        assert np.array_equal(node.diff.values, diff)
        assert np.array_equal(node.alg.values, alg)


def test_init_passes_parameters_to_method():
    kwargs = {"num_nodes": 4, "quad_type": "RADAU-RIGHT"}
    sdc_c, sdc = ConstrainedSDC(QD_type="IE", **kwargs), SDCMethod(**kwargs)

    assert isinstance(sdc_c, SDCMethod)
    assert sdc_c.num_nodes == 4
    assert np.array_equal(sdc_c.nodes, sdc.nodes)
    assert np.array_equal(sdc_c.Q, sdc.Q)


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

    u_before, f_before = sdc_c.u, sdc_c.f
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


def prepare_stub_run(QI_type, c_old=3.0, c_new=5.0, y0=2.0):
    problem = ConstantRhsProblem(c_new)
    sdc_c = make_method(problem, 3, QI_type)
    sdc_c.u[0][:] = ((y0,), (0.0,))

    for j in range(1, 4):
        sdc_c.u[j][:] = ((7.0 * j,), (0.0,))
        sdc_c.f[j][:] = ((c_old,), (0.0,))

    return problem, sdc_c


def expected_rhs(sdc_c, m, dt, y0=2.0, c_old=3.0, c_new=5.0):
    """
    u0 + dt * ((Q - QD) f_old + QD[:m] f_new) for constant f, using row sums
    only.
    """
    Q, QD = sdc_c.Q, sdc_c.QD
    return y0 + dt * ((Q[m].sum() - QD[m].sum()) * c_old + QD[m, :m].sum() * c_new)


def test_update_node_values_solves_each_node_with_expected_arguments(t=0.0, dt=0.5):
    problem, sdc_c = prepare_stub_run("IE")
    tau = [t + dt * node for node in sdc_c.nodes]

    sdc_c.update_node_values(t, dt)

    assert len(problem.calls) == sdc_c.num_nodes
    for m, (factor, time, guess, rhs) in enumerate(problem.calls):
        assert np.isclose(factor, dt * sdc_c.QD[m, m])
        assert np.isclose(time, tau[m])
        assert np.all(guess == 7.0 * (m + 1)), (
            "Initial guess is not the old value at the node."
        )
        assert np.allclose(rhs, expected_rhs(sdc_c, m, dt), rtol=0.0, atol=1e-14)
        assert np.allclose(
            sdc_c.u[m + 1].diff, expected_rhs(sdc_c, m, dt), rtol=0.0, atol=1e-14
        )
        assert np.allclose(sdc_c.f[m + 1].diff, 5.0), (
            "f is not evaluated at the updated value."
        )
    assert np.all(sdc_c.u[0].diff.values == 2.0), "Initial value has been changed."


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

    for _ in range(2 * num_nodes):
        sdc_c.update_node_values(t, dt)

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

    for _ in range(12):
        sdc_c.update_node_values(t, dt)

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
    for _ in range(12):
        sdc_c.update_node_values(t, dt)
        res.append(float(sdc_c.compute_residual(dt)))

    assert all(r1 <= r0 or r1 < 1e-13 for r0, r1 in zip(res, res[1:], strict=False))
    assert res[-1] < 1e-13

    u_converged = sdc_c.u
    sdc_c.update_node_values(t, dt)
    for node, (diff, alg) in zip(sdc_c.u, u_converged, strict=False):
        assert np.allclose(node.diff, diff, rtol=0.0, atol=1e-14)
        assert np.allclose(node.alg, alg, rtol=0.0, atol=1e-14)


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
