import numpy as np
import pytest

from daelab.impl.base.datatypes.node_list import NodeList
from daelab.impl.problems.linear_ascher_petzold_dae import LinearAscherPetzoldDAE
from daelab.impl.base.methods.sdc import SDCMethod

from qmat.qcoeff.collocation import Collocation


class MockMethod:
    def __init__(self, num_nodes, quad_type):
        self.num_nodes = num_nodes
        self.quad_type = quad_type
        self.right_is_node = True


def make_method(
    num_nodes=3,
    quad_type="RADAU-RIGHT",
    QD_type="LU",
    node_type="LEGENDRE",
    initial_guess="spread",
    **kwargs,
):
    return SDCMethod(
        num_nodes=num_nodes,
        quad_type=quad_type,
        QD_type=QD_type,
        node_type=node_type,
        initial_guess=initial_guess,
        **kwargs,
    )


def test_attributes_are_initialized_correctly():
    num_nodes = 3
    quad_type = "RADAU-RIGHT"
    node_type = "CHEBY-1"
    sdc = make_method(
        num_nodes=num_nodes,
        quad_type=quad_type,
        node_type=node_type,
    )

    assert sdc.num_nodes == num_nodes
    assert sdc.quad_type == quad_type
    assert sdc.node_type == node_type
    assert sdc.initial_guess == "spread"
    assert sdc.right_is_node
    assert sdc.u is None
    assert sdc.f is None


def test_init_raises_value_error_if_initial_guess_is_not_known():
    with pytest.raises(ValueError, match="Unknown initial guess"):
        make_method(initial_guess="spreading")


def test_init_raises_value_error_if_quad_type_is_not_radau_right():
    match = "Use 'RADAU-RIGHT'. Other quadrature types cannot be used yet."
    with pytest.raises(ValueError, match=match):
        make_method(num_nodes=3, quad_type="LOBATTO")


def test_setup_creates_problem_attribute_solution_and_rhs_with_correct_shapes():
    problem = LinearAscherPetzoldDAE()

    num_nodes = 3
    sdc = make_method(num_nodes=num_nodes)

    sdc.setup(problem=problem)

    assert isinstance(sdc.u, NodeList)
    assert isinstance(sdc.f, NodeList)
    assert isinstance(sdc.problem, LinearAscherPetzoldDAE)
    assert len(sdc.u) == len(sdc.f) == num_nodes + 1
    for u_node in sdc.u:
        assert u_node.diff.shape == (2,) and u_node.alg.shape == (1,)
    for f_node in sdc.f:
        assert f_node.diff.shape == (2,) and f_node.alg.shape == (1,)


def test_should_raise_value_error_if_num_nodes_is_less_than_two():
    err_msg_match = "num_nodes must be greater than or equal to two!"
    with pytest.raises(ValueError, match=err_msg_match):
        make_method(num_nodes=1)


def test_generate_coefficients_should_return_arrays_of_size_num_nodes():
    num_nodes = 2
    sdc = make_method(num_nodes=num_nodes)
    nodes, weights, Q, coll = sdc._generate_coefficients()

    assert isinstance(nodes, np.ndarray)
    assert isinstance(weights, np.ndarray)
    assert isinstance(Q, np.ndarray)
    assert isinstance(coll, Collocation)

    assert nodes.shape == (num_nodes,)
    assert weights.shape == (num_nodes,)
    assert Q.shape == (num_nodes, num_nodes)


@pytest.mark.parametrize("t", [0.0, 0.5, 1.0])
def test_method_initializes_first_node_with_initial_condition(t):
    problem = LinearAscherPetzoldDAE()
    sdc = make_method()

    sdc.setup(problem=problem)

    u0 = problem.u_exact(t)
    sdc.u[0] = u0

    np.testing.assert_allclose(sdc.u[0].diff, u0.diff)
    np.testing.assert_allclose(sdc.u[0].alg, u0.alg)


@pytest.mark.parametrize("t", [0.0, 0.5, 1.0])
def test_init_node_values_spreads_initial_condition_to_all_entries_in_node_lists(t):
    problem = LinearAscherPetzoldDAE()
    sdc = make_method()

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
    sdc = make_method()
    err_msg_match = r"Subclasses must implement compute_defect\(\)."
    with pytest.raises(NotImplementedError, match=err_msg_match):
        sdc.compute_defect()


def test_update_node_values_should_raise_not_implemented_error():
    sdc = make_method()
    err_msg_match = r"Subclasses must implement update_node_values\(\)."
    with pytest.raises(NotImplementedError, match=err_msg_match):
        sdc.update_node_values(0.0, 0.5, 1)


def test_step_update_returns_a_copy_of_value_at_last_node():
    problem = LinearAscherPetzoldDAE()
    sdc = make_method()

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
    problem = LinearAscherPetzoldDAE()
    sdc = make_method()

    assert sdc.right_is_node

    sdc = sdc.bind(problem)

    monkeypatch.setattr(sdc, "right_is_node", False)
    match = "Use 'RADAU-RIGHT'. Collocation updates cannot be performed yet."
    with pytest.raises(ValueError, match=match):
        sdc.step_update()


def test_dtype_f_is_semiexplicit_type_of_problem():
    method = make_method()
    prob = LinearAscherPetzoldDAE()

    sdc = method.bind(problem=prob)

    assert sdc.dtype_f is prob.dtype_f


def test_eval_f_returns_rhs():
    method = make_method()
    prob = LinearAscherPetzoldDAE()

    sdc = method.bind(problem=prob)

    t = 0.3
    u = prob.u_exact(t)

    f = sdc.eval_f(u, t)

    assert np.allclose(f.diff[:], prob.f_diff(u, t), rtol=0.0, atol=1e-14)
    assert np.allclose(f.alg[:], prob.f_alg(u, t), rtol=0.0, atol=1e-14)


def test_variable_QDelta_coefficients_sets_QD_of_sweep_k(
    k_dependent_QD_type,
):
    method = SDCMethod(3, "RADAU-RIGHT", k_dependent_QD_type)
    generator = method.QD_generator

    np.testing.assert_array_equal(method.QD, generator.getQDelta(k=1))

    method.update_variable_QDelta_coefficients(3)
    np.testing.assert_array_equal(method.QD, generator.getQDelta(k=3))


def test_init_node_values_stores_rhs():
    method = make_method()
    prob = LinearAscherPetzoldDAE()

    sdc = method.bind(problem=prob)

    t, dt = 0.3, 0.05
    u0 = prob.u_exact(t)

    sdc.u[0] = u0.copy()
    sdc.init_node_values(t, dt)

    assert all(type(f) is prob.dtype_f for f in sdc.f)


def test_predict_node_value_returns_initial_condition_if_spread():
    method = make_method()
    prob = LinearAscherPetzoldDAE()

    sdc = method.bind(problem=prob)

    t, dt = 0.3, 0.05
    u0 = prob.u_exact(t)

    sdc.u[0] = u0.copy()
    sdc.init_node_values(t, dt)
    guess = sdc.predict_node_value(sdc._tau, 1)
    assert np.allclose(guess.diff, u0.diff, rtol=0.0, atol=1e-14)
    assert np.allclose(guess.alg, u0.alg, rtol=0.0, atol=1e-14)


def test_predict_node_values_raises_value_error_if_initial_guess_is_not_spread(
    monkeypatch,
):
    problem = LinearAscherPetzoldDAE()
    sdc = make_method()

    assert sdc.initial_guess == "spread"

    sdc = sdc.bind(problem)

    t, dt = 0.3, 0.05
    u0 = problem.u_exact(t)

    sdc.u[0] = u0.copy()
    sdc.init_node_values(t, dt)

    monkeypatch.setattr(sdc, "initial_guess", "impl_euler")
    match = "SDCMethod does not implement initial guess 'impl_euler'."
    with pytest.raises(ValueError, match=match):
        sdc.predict_node_value(sdc._tau, 1)


def test_problem_access_before_setup_raises_runtime_error():
    method = make_method()

    with pytest.raises(RuntimeError, match="has no problem yet"):
        _ = method.problem


def test_error_message_names_class_and_remedy():
    method = make_method()

    with pytest.raises(RuntimeError) as excinfo:
        _ = method.problem

    msg = str(excinfo.value)
    assert "SDCMethod" in msg
    assert "setup(problem)" in msg and "bind(problem)" in msg


def test_node_solver_access_before_setup_raises_runtime_error():
    """The default node solver needs the problem, too."""
    method = make_method()

    with pytest.raises(RuntimeError, match="has no problem yet"):
        method.node_solver()


def test_problem_is_available_after_setup():
    from daelab.impl.problems.linear_stiff_dae import LinearStiffDAE

    problem = LinearStiffDAE()
    method = make_method()
    method.setup(problem)

    assert method.problem is problem
