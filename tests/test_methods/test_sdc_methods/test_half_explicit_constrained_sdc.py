import numpy as np
import pytest

from daelab.impl.base.node_solvers.node_solvers import (
    LinearDirectSolve,
    NodeSolver,
)
from daelab.impl.base.nodesystems.half_explicit_node_systems import (
    HalfExplicitNodeSystem,
    HiddenConstraintNodeSystem,
)
from daelab.impl.methods.sdc_methods.constrained_sdc import ConstrainedSDC
from daelab.impl.methods.sdc_methods.half_explicit_constrained_sdc import (
    HalfExplicitConstrainedSDC,
)
from daelab.impl.problems.linear_ascher_petzold_dae import (
    LinearAscherPetzoldDAE,
)
from daelab.impl.problems.linear_manufactured_dae import LinearManufacturedDAE

T = 0.3


@pytest.fixture
def problem():
    return LinearAscherPetzoldDAE()


def make_method(problem, num_nodes=3, **kwargs):
    method = HalfExplicitConstrainedSDC(
        num_nodes=num_nodes, quad_type="RADAU-RIGHT", **kwargs
    )
    method.setup(problem)
    return method


def start(method, problem, t, dt):
    method.u[0] = problem.u_exact(t)
    method.init_node_values(t, dt)
    return [t] + [t + dt * node for node in method.nodes]


def converge(method, problem, t, dt, tol=1e-13, maxiter=400):
    start(method, problem, t, dt)
    for k in range(1, maxiter + 1):
        before = method.u.as_flat().copy()
        method.update_node_values(t, dt, k)
        if np.max(np.abs(method.u.as_flat() - before)) < tol:
            return method
    pytest.fail(f"{type(method).__name__} did not converge.")


class CountingSolver(NodeSolver):
    """Delegates to LinearDirectSolve and records the system types."""

    def __init__(self):
        self.inner = LinearDirectSolve()
        self.systems = []

    def solve(self, system, x0):
        self.systems.append(type(system))
        return self.inner.solve(system, x0)


def test_setup_rejects_index_one_problem():
    with pytest.raises(ValueError, match="index-2 problem"):
        make_method(LinearManufacturedDAE())


@pytest.mark.parametrize("include_t0", [False, True])
def test_QE_is_explicit_euler_over_the_nodes(problem, include_t0):
    method = make_method(problem, 4, include_t0=include_t0)
    tau = np.concatenate([[0.0], method.nodes])

    QE = method.QE

    assert QE.shape == (4, 5)
    assert np.all(np.triu(QE, k=1) == 0.0), "QE must be strictly explicit."
    first = 0 if include_t0 else 1
    assert np.all(QE[:, :first] == 0.0)
    for m in range(4):
        np.testing.assert_allclose(QE[m].sum(), tau[m + 1] - tau[first])


def test_Q_ext_has_zero_column_for_t0(problem):
    method = make_method(problem, 3)

    assert np.all(method.Q_ext[:, 0] == 0.0)
    np.testing.assert_array_equal(method.Q_ext[:, 1:], method.Q)


@pytest.mark.parametrize("include_t0", [False, True])
def test_sweep_solves_expected_number_of_systems(problem, include_t0):
    solver = CountingSolver()
    method = make_method(problem, 3, include_t0=include_t0, node_solver=solver)
    start(method, problem, 0.0, 0.01)

    method.update_node_values(0.0, 0.01, 1)

    n_half = 3 if include_t0 else 2
    assert solver.systems == (
        [HalfExplicitNodeSystem] * n_half + [HiddenConstraintNodeSystem]
    )


@pytest.mark.parametrize("include_t0", [False, True])
def test_constraints_hold_after_one_sweep(problem, include_t0, dt=0.01):
    method = make_method(problem, 3, include_t0=include_t0)
    tau = start(method, problem, 0.0, dt)

    method.update_node_values(0.0, dt, 1)

    first = 1 if include_t0 else 2
    for m in range(first, 4):
        np.testing.assert_allclose(
            problem.f_alg(method.u[m], tau[m]).flat(), 0.0, atol=1e-12
        )
    hidden = HiddenConstraintNodeSystem(problem, tau[3], method.u[3].diff)
    np.testing.assert_allclose(hidden.residual(method.u[3].alg), 0.0, atol=1e-10)


@pytest.mark.parametrize("include_t0", [False, True])
def test_f_is_evaluated_at_new_values(problem, include_t0, dt=0.01):
    method = make_method(problem, 3, include_t0=include_t0)
    tau = start(method, problem, 0.0, dt)

    method.update_node_values(0.0, dt, 1)

    for m in range(1, 4):
        expected = problem.f(method.u[m], tau[m])
        np.testing.assert_allclose(method.f[m].flat(), expected.flat())


@pytest.mark.parametrize("include_t0", [False, True])
def test_initial_value_is_not_changed(problem, include_t0, dt=0.01):
    method = make_method(problem, 3, include_t0=include_t0)
    start(method, problem, 0.0, dt)

    for k in range(1, 4):
        method.update_node_values(0.0, dt, k)

    np.testing.assert_array_equal(method.u[0].flat(), problem.u_exact(0.0).flat())


def test_auxiliary_z0_is_updated_only_with_t0(problem, dt=0.01):
    z0 = problem.u_exact(0.0).alg[...].copy()
    for include_t0 in (False, True):
        method = make_method(problem, 3, include_t0=include_t0)
        start(method, problem, 0.0, dt)
        method.update_node_values(0.0, dt, 1)
        changed = not np.allclose(method.z0_aux[...], z0)
        assert changed is include_t0


@pytest.mark.parametrize("num_nodes", [3, 4])
def test_fixed_point_without_t0_has_zero_collocation_residual(
    problem, num_nodes, dt=0.01
):
    method = converge(make_method(problem, num_nodes), problem, 0.0, dt)

    assert method.compute_residual(dt) < 1e-13


@pytest.mark.parametrize("include_t0", [False, True])
@pytest.mark.parametrize("num_nodes", [3, 4])
def test_converged_solution_is_accurate(problem, include_t0, num_nodes, t=0.0, dt=0.01):
    method = make_method(problem, num_nodes, include_t0=include_t0)
    method = converge(method, problem, t, dt, tol=1e-12)

    np.testing.assert_allclose(
        method.u[-1].flat(), problem.u_exact(t + dt).flat(), atol=1e-10
    )


@pytest.mark.parametrize("num_nodes", [3, 4])
def test_differential_part_agrees_with_sdc_c(problem, num_nodes, dt=0.01):
    """The fixed points share the collocation equations for y."""
    he = converge(make_method(problem, num_nodes), problem, 0.0, dt)
    sdc_c = ConstrainedSDC(num_nodes=num_nodes, quad_type="RADAU-RIGHT", QD_type="LU")
    sdc_c.setup(problem)
    sdc_c = converge(sdc_c, problem, 0.0, dt)

    for m in range(1, num_nodes + 1):
        np.testing.assert_allclose(he.u[m].diff[...], sdc_c.u[m].diff[...], atol=1e-10)
