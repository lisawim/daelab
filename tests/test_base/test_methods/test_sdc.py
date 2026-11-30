import numpy as np
import pytest

from daelab.impl.base.problems.semi_explicit_dae_problem import SemiexplicitDAEProblem
from daelab.impl.base.datatypes.node_list import NodeList
from tests.test_base.test_problems.test_full_implicit_dae_problem import (
    DummyImplicitDAE,
)
from daelab.impl.base.methods.sdc import SDCMethod

from qmat import QDELTA_GENERATORS
from qmat.qcoeff.collocation import Collocation


class DummyQDeltaGenerator:
    def __init__(self, qGen):
        self.gGen = qGen

    def getQDelta(self, k: int = None):
        return np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 4.0], [0.0, 0.0, 0.0]])


class MockMethod:
    def __init__(self, num_nodes, quad_type, QD_type):
        self.num_nodes = num_nodes
        self.QD_type = QD_type
        self.quad_type = quad_type
        self.right_is_node = True


class DummyDAE(SemiexplicitDAEProblem):
    def __init__(
        self,
        nvars_diff=(2,),
        nvars_alg=(1,),
        dtype=float,
        diff_index=2,
        t_span=(0.0, 1.0),
        name="Dummy DAE",
    ):
        """Initialization routine."""
        super().__init__(
            nvars_diff=nvars_diff,
            nvars_alg=nvars_alg,
            dtype=dtype,
            diff_index=diff_index,
            t_span=t_span,
            name=name,
        )

        self.a = 10

    def f_diff(self, u, t):
        """Evaluate the differential equation `f(u, t)`."""
        f1 = (
            (self.a - 1 / (2 - t)) * u.diff[0]
            + (2 - t) * self.a * u.alg[0]
            + (3 - t) / (2 - t)
        )
        f2 = (
            (1 - self.a) / (t - 2) * u.diff[0]
            - u.diff[1]
            + (self.a - 1) * u.alg[0]
            + 2 * np.exp(t)
        )
        return (f1, f2)

    def f_alg(self, u, t):
        """Evaluate the algebraic equation `g(u, t)`."""
        g = (t + 2) * u.diff[0] + (t**2 - 4) * u.diff[1] - (t**2 + t - 2) * np.exp(t)
        return g

    def u_exact(self, t):
        """Computes the exact solution of `u` at time `t`."""
        u = self.dtype_u(self.init)
        u.diff[:] = (np.exp(t), np.exp(t))
        u.alg[:] = -np.exp(t) / (2 - t)
        return u


def test_attributes_are_initialized_correctly():
    num_nodes = 3
    quad_type = "RADAU-RIGHT"
    QD_type = "IE"
    node_type = "CHEBY-1"
    sdc = SDCMethod(
        num_nodes=num_nodes,
        quad_type=quad_type,
        QD_type=QD_type,
        node_type=node_type,
    )

    assert sdc.num_nodes == num_nodes
    assert sdc.quad_type == quad_type
    assert sdc.QD_type == QD_type
    assert sdc.node_type == node_type
    assert sdc.right_is_node
    assert sdc.u is None
    assert sdc.f is None


def test_init_raises_value_error_if_quad_type_is_not_radau_right():
    match = "Use 'RADAU-RIGHT'. Other quadrature types cannot be used yet."
    with pytest.raises(ValueError, match=match):
        SDCMethod(num_nodes=3, quad_type="LOBATTO", QD_type="LU")


def test_setup_creates_problem_attribute_solution_and_rhs_with_correct_shapes():
    nvars = (3, 64)
    problem = DummyImplicitDAE(nvars=nvars)

    num_nodes = 3
    sdc = SDCMethod(num_nodes=num_nodes, quad_type="RADAU-RIGHT", QD_type="IE")

    sdc.setup(problem=problem)

    assert isinstance(sdc.u, NodeList)
    assert isinstance(sdc.f, NodeList)
    assert isinstance(sdc.problem, DummyImplicitDAE)
    assert len(sdc.u) == len(sdc.f) == num_nodes + 1
    for u_node in sdc.u:
        assert u_node.shape == nvars
    for f_node in sdc.f:
        assert f_node.shape == nvars


def test_should_raise_value_error_if_num_nodes_is_less_than_two():
    err_msg_match = "num_nodes must be greater than or equal to two!"
    with pytest.raises(ValueError, match=err_msg_match):
        SDCMethod(num_nodes=1, quad_type="RADAU-RIGHT", QD_type="IE")


def test_generate_coefficients_should_return_arrays_of_size_num_nodes():
    num_nodes = 2
    sdc = SDCMethod(num_nodes=num_nodes, quad_type="RADAU-RIGHT", QD_type="IE")
    nodes, weights, Q, coll = sdc._generate_coefficients()
    print(type(coll))
    assert isinstance(nodes, np.ndarray)
    assert isinstance(weights, np.ndarray)
    assert isinstance(Q, np.ndarray)
    assert isinstance(coll, Collocation)

    assert nodes.shape == (num_nodes,)
    assert weights.shape == (num_nodes,)
    assert Q.shape == (num_nodes, num_nodes)


def test_get_QDelta_should_raise_value_error_if_matrix_is_upper_triangular(
    monkeypatch,
):
    monkeypatch.setitem(QDELTA_GENERATORS, "TRIU", DummyQDeltaGenerator)

    err_msg_match = "QDelta matrix must be of lower-triangular form!"
    with pytest.raises(ValueError, match=err_msg_match):
        SDCMethod(num_nodes=3, quad_type="RADAU-RIGHT", QD_type="TRIU")


def test_get_QDelta_returns_lower_triangular_matrix():
    num_nodes = 3
    quad_type = "RADAU-RIGHT"
    QD_type = "IE"
    sdc = SDCMethod(num_nodes=num_nodes, quad_type=quad_type, QD_type=QD_type)

    QD = sdc.get_QDelta(QD_type=QD_type)
    assert isinstance(QD, np.ndarray)
    assert QD.shape == (num_nodes, num_nodes)


@pytest.mark.parametrize("t", [0.0, 0.5, 1.0])
def test_method_initializes_first_node_with_initial_condition(t):
    problem = DummyDAE()
    sdc = SDCMethod(num_nodes=3, quad_type="RADAU-RIGHT", QD_type="IE")

    sdc.setup(problem=problem)

    u0 = problem.u_exact(t)
    sdc.u[0] = u0

    np.testing.assert_allclose(sdc.u[0].diff, u0.diff)
    np.testing.assert_allclose(sdc.u[0].alg, u0.alg)


@pytest.mark.parametrize("t", [0.0, 0.5, 1.0])
def test_init_node_values_spreads_initial_condition_to_all_entries_in_node_lists(t):
    problem = DummyDAE()
    sdc = SDCMethod(num_nodes=3, quad_type="RADAU-RIGHT", QD_type="IE")

    sdc.setup(problem=problem)

    u0 = problem.u_exact(t)
    sdc.u[0] = u0

    dt = 0.2
    tau = [t + dt * node for node in sdc.nodes]

    sdc.init_node_values(t, dt)

    assert np.allclose(sdc.f[0].diff, problem.f(u0, t).diff)
    for m in range(sdc.num_nodes):
        u_diff, u_alg = sdc.u[m + 1]
        f_diff, f_alg = sdc.f[m + 1]

        assert np.allclose(u_diff, u0.diff)
        assert np.allclose(u_alg, u0.alg)
        assert np.allclose(f_diff, problem.f(sdc.u[m + 1], tau[m]).diff)
        assert np.allclose(f_alg, problem.f(sdc.u[m + 1], tau[m]).alg)


def test_compute_defect_should_raise_not_implemented_error():
    sdc = SDCMethod(num_nodes=3, quad_type="RADAU-RIGHT", QD_type="IE")
    err_msg_match = r"Subclasses must implement compute_defect\(\)."
    with pytest.raises(NotImplementedError, match=err_msg_match):
        sdc.compute_defect()


def test_update_node_values_should_raise_not_implemented_error():
    sdc = SDCMethod(num_nodes=3, quad_type="RADAU-RIGHT", QD_type="IE")
    err_msg_match = r"Subclasses must implement update_node_values\(\)."
    with pytest.raises(NotImplementedError, match=err_msg_match):
        sdc.update_node_values()


def test_step_update_returns_a_copy_of_value_at_last_node():
    problem = DummyDAE()
    sdc = SDCMethod(num_nodes=3, quad_type="RADAU-RIGHT", QD_type="IE")

    assert sdc.right_is_node

    sdc = sdc.bind(problem)

    rng = np.random.default_rng(seed=0)
    for m in range(sdc.num_nodes + 1):
        val_diff, val_alg = (
            rng.random(problem.nvars_diff),
            rng.random(problem.nvars_alg),
        )
        sdc.u[m] = (val_diff, val_alg)

        if m == sdc.num_nodes:
            snapshot = problem.dtype_u(problem.init)
            snapshot[:] = (val_diff, val_alg)

    u_step = sdc.step_update()

    assert u_step is not sdc.u[-1]
    assert not np.shares_memory(u_step, sdc.u[-1])
    assert np.allclose(u_step.diff, sdc.u[-1].diff, rtol=0.0, atol=1e-14)
    assert np.allclose(u_step.alg, sdc.u[-1].alg, rtol=0.0, atol=1e-14)
    assert np.allclose(u_step.diff, snapshot.diff, rtol=0.0, atol=1e-14)
    assert np.allclose(u_step.alg, snapshot.alg, rtol=0.0, atol=1e-14)


def test_step_update_raises_value_error_if_quad_type_is_not_radau_right(monkeypatch):
    problem = DummyDAE()
    sdc = SDCMethod(num_nodes=3, quad_type="RADAU-RIGHT", QD_type="IE")

    assert sdc.right_is_node

    sdc = sdc.bind(problem)

    monkeypatch.setattr(sdc, "right_is_node", False)
    match = "Use 'RADAU-RIGHT'. Collocation updates cannot be performed yet."
    with pytest.raises(ValueError, match=match):
        sdc.step_update()


@pytest.mark.parametrize("QD_type", ["BE", "LU", "VDHS", "MIN3", "MIN-SR-FLEX"])
def test_QDelta_generator_works_for_a_collection_of_QD_matrices(QD_type):
    SDCMethod(num_nodes=3, quad_type="RADAU-RIGHT", QD_type=QD_type)
