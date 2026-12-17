import numpy as np
import pytest

from daelab.impl.base.methods.sdc import SDCMethod
from daelab.impl.base.problems.full_implicit_dae_problem import FullimplicitDAEProblem
from daelab.impl.methods.sdc_methods.constrained_sdc import ConstrainedSDC
from daelab.impl.problems.linear_manufactured_dae import LinearManufacturedDAE
from daelab.impl.problems.linear_ascher_petzold_dae import LinearAscherPetzoldDAE
from daelab.impl.simulation.time_stepper import TimeStepper
from tests.test_base.test_problems.test_full_implicit_dae_problem import (
    DummyImplicitDAE,
)


class AnotherDummyImplicitDAE(FullimplicitDAEProblem):
    """Another dummy DAE problem with an implementation of F."""

    def F(self, u_dot, u, t):
        return u_dot - u + t


class StubMethod(ConstrainedSDC):
    def __init__(self, num_nodes, quad_type, QD_type):
        super().__init__(num_nodes, quad_type, QD_type)

        self.calls_init_node_values = []
        self.calls_update_node_values = []
        self.calls_compute_residual = []
        self.calls_step_update = []

    def init_node_values(self, t, dt):
        super().init_node_values(t, dt)
        self.calls_init_node_values.append((self.u.copy(), self.f.copy(), t, dt))

    def update_node_values(self, t, dt, k):
        super().update_node_values(t, dt, k)
        self.calls_update_node_values.append((self.u.copy(), self.f.copy(), t, dt, k))

    def compute_residual(self, dt):
        residual = super().compute_residual(dt)
        self.calls_compute_residual.append(residual)
        return residual

    def step_update(self):
        u_step = super().step_update()
        self.calls_step_update.append(u_step.copy())
        return u_step


class RecordingMethod:
    """Stub method that records the sweep numbers."""

    def bind(self, problem):
        self.problem, self.u, self.sweeps = problem, {}, []
        return self

    def init_node_values(self, t, dt):
        pass

    def update_node_values(self, t, dt, k):
        self.sweeps.append(k)

    def compute_residual(self, dt):
        return 1.0

    def step_update(self):
        return self.u[0]


def test_init_should_raise_value_error_if_maxiter_is_negative():
    sdc = SDCMethod(num_nodes=3, quad_type="RADAU-RIGHT", QD_type="IE")

    match = "maxiter cannot be negative! Set a positive value."
    with pytest.raises(ValueError, match=match):
        TimeStepper(
            problem=DummyImplicitDAE(nvars=(3, 64)), method=sdc, maxiter=-5, restol=-1
        )


def test_method_should_independent_node_lists_for_different_problems():
    sdc = SDCMethod(num_nodes=3, quad_type="RADAU-RIGHT", QD_type="LU")

    a = TimeStepper(
        problem=DummyImplicitDAE(nvars=(3, 64)), method=sdc, maxiter=1, restol=1e-12
    )
    b = TimeStepper(
        problem=AnotherDummyImplicitDAE(nvars=(3, 64)),
        method=sdc,
        maxiter=1,
        restol=1e-12,
    )

    assert a.method is not b.method

    assert a.method.u is not b.method.u
    assert a.method.f is not b.method.f


def test_method_property():
    sdc = SDCMethod(num_nodes=3, quad_type="RADAU-RIGHT", QD_type="LU")
    problem = AnotherDummyImplicitDAE(nvars=(3, 64))

    stepper = TimeStepper(problem=problem, method=sdc, maxiter=1, restol=1e-12)
    assert stepper.method is not sdc
    assert isinstance(stepper.method, SDCMethod)


def test_problem_property():
    sdc = SDCMethod(num_nodes=3, quad_type="RADAU-RIGHT", QD_type="IE")
    problem = AnotherDummyImplicitDAE(nvars=(3, 64))

    stepper = TimeStepper(problem=problem, method=sdc, maxiter=1, restol=1e-12)
    assert stepper.method.problem is stepper.problem
    assert stepper.problem is problem
    assert isinstance(stepper.problem, AnotherDummyImplicitDAE)


def test_step_passes_sweep_numbers():
    """k = 1, ..., maxiter, starting again in every step."""
    stepper = TimeStepper(object(), RecordingMethod(), 3, -1.0)

    u = stepper.step(np.zeros(2), 0.0, 0.1)
    stepper.step(u, 0.1, 0.1)

    assert stepper.method.sweeps == [1, 2, 3, 1, 2, 3]


def test_step_updates_solution_of_index_two_problem_to_desired_accuracy():
    stub = StubMethod(num_nodes=3, quad_type="RADAU-RIGHT", QD_type="LU")
    problem = LinearAscherPetzoldDAE()

    maxiter = 10
    stepper = TimeStepper(problem=problem, method=stub, maxiter=maxiter, restol=-1)
    prob, method = stepper.problem, stepper.method

    t0, dt = 0.0, 0.01
    u_init = prob.u_exact(t0)
    stepper.step(u_init, t0, dt)

    tau = [t0 + dt * node for node in stub.nodes]

    assert np.allclose(u_init.diff, method.u[0].diff, rtol=0.0, atol=1e-14)
    assert np.allclose(u_init.alg, method.u[0].alg, rtol=0.0, atol=1e-14)

    assert len(stub.calls_init_node_values) == 1
    u_list, f_list, t, dt = stub.calls_init_node_values[0]

    assert np.allclose(prob.f_diff(u_init, t0), f_list[0].diff, rtol=0.0, atol=1e-14)
    assert np.allclose(prob.f_alg(u_init, t0), f_list[0].alg, rtol=0.0, atol=1e-14)
    for m in range(1, method.num_nodes + 1):
        assert np.allclose(u_init.diff, u_list[m].diff, rtol=0.0, atol=1e-14)
        assert np.allclose(u_init.alg, u_list[m].alg, rtol=0.0, atol=1e-14)

        assert np.allclose(
            prob.f_diff(u_init, tau[m - 1]), f_list[m].diff, rtol=0.0, atol=1e-14
        )
        assert np.allclose(
            prob.f_alg(u_init, tau[m - 1]), f_list[m].alg, rtol=0.0, atol=1e-14
        )

    assert len(stub.calls_update_node_values) == maxiter
    u_list, f_list, t, dt, k = stub.calls_update_node_values[-1]
    u_ex = prob.u_exact(t0 + dt)
    assert np.allclose(u_ex.diff, u_list[-1].diff, rtol=0.0, atol=5e-13)
    assert np.allclose(u_ex.alg, u_list[-1].alg, rtol=0.0, atol=1e-8)

    assert len(stub.calls_compute_residual) == maxiter
    res = stub.calls_compute_residual.copy()
    assert all(r1 <= r0 or r1 < 1e-13 for r0, r1 in zip(res, res[1:], strict=False))

    assert len(stub.calls_step_update) == maxiter + 1
    u_step = stub.calls_step_update[-1]
    assert np.allclose(u_step.diff, u_list[-1].diff, rtol=0.0, atol=1e-14)
    assert np.allclose(u_step.alg, u_list[-1].alg, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("num_nodes", [3, 4, 5])
def test_step_updates_solution_of_index_one_problem_to_desired_accuracy(num_nodes):
    stub = StubMethod(num_nodes=num_nodes, quad_type="RADAU-RIGHT", QD_type="LU")
    problem = LinearManufacturedDAE()

    maxiter = 2 * num_nodes
    stepper = TimeStepper(problem=problem, method=stub, maxiter=maxiter, restol=-1)
    prob, method = stepper.problem, stepper.method

    t0, dt = 0.0, 0.01
    u_init = prob.u_exact(t0)
    stepper.step(u_init, t0, dt)

    tau = [t0 + dt * node for node in stub.nodes]

    assert np.allclose(u_init.diff, method.u[0].diff, rtol=0.0, atol=1e-14)
    assert np.allclose(u_init.alg, method.u[0].alg, rtol=0.0, atol=1e-14)

    assert len(stub.calls_init_node_values) == 1
    u_list, f_list, t, dt = stub.calls_init_node_values[0]

    assert np.allclose(prob.f_diff(u_init, t0), f_list[0].diff, rtol=0.0, atol=1e-14)
    assert np.allclose(prob.f_alg(u_init, t0), f_list[0].alg, rtol=0.0, atol=1e-14)
    for m in range(1, method.num_nodes + 1):
        assert np.allclose(u_init.diff, u_list[m].diff, rtol=0.0, atol=1e-14)
        assert np.allclose(u_init.alg, u_list[m].alg, rtol=0.0, atol=1e-14)

        assert np.allclose(
            prob.f_diff(u_init, tau[m - 1]), f_list[m].diff, rtol=0.0, atol=1e-14
        )
        assert np.allclose(
            prob.f_alg(u_init, tau[m - 1]), f_list[m].alg, rtol=0.0, atol=1e-14
        )

    assert len(stub.calls_update_node_values) == maxiter
    u_list, f_list, t, dt, k = stub.calls_update_node_values[-1]
    u_ex = prob.u_exact(t0 + dt)
    assert np.allclose(u_ex.diff, u_list[-1].diff, rtol=0.0, atol=1e-12)
    assert np.allclose(u_ex.alg, u_list[-1].alg, rtol=0.0, atol=5e-12)

    assert len(stub.calls_compute_residual) == maxiter
    res = stub.calls_compute_residual.copy()
    assert all(r1 <= r0 or r1 < 1e-13 for r0, r1 in zip(res, res[1:], strict=False))

    assert len(stub.calls_step_update) == maxiter + 1
    u_step = stub.calls_step_update[-1]
    assert np.allclose(u_step.diff, u_list[-1].diff, rtol=0.0, atol=1e-14)
    assert np.allclose(u_step.alg, u_list[-1].alg, rtol=0.0, atol=1e-14)


def test_step_while_loop_accounts_set_restol():
    stub = StubMethod(num_nodes=3, quad_type="RADAU-RIGHT", QD_type="LU")
    problem = LinearAscherPetzoldDAE()

    maxiter, restol = 15, 1e-7
    stepper = TimeStepper(problem=problem, method=stub, maxiter=maxiter, restol=restol)
    prob, _method = stepper.problem, stepper.method

    t0, dt = 0.0, 0.01
    u_init = prob.u_exact(t0)
    stepper.step(u_init, t0, dt)

    assert len(stub.calls_compute_residual) < maxiter
    res = stub.calls_compute_residual.copy()
    assert all(r1 <= r0 or r1 < restol for r0, r1 in zip(res, res[1:], strict=False))
