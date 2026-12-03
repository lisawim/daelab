import numpy as np
import pytest

from daelab.impl.base.datatypes.array import Array
from daelab.impl.base.datatypes.semiexplicit import SemiexplicitArray
from daelab.impl.base.problems.full_implicit_dae_problem import FullimplicitDAEProblem
from daelab.impl.methods.sdc_methods.constrained_sdc import ConstrainedSDC
from daelab.impl.problems.linear_manufactured_dae import LinearManufacturedDAE
from daelab.impl.problems.linear_ascher_petzold_dae import LinearAscherPetzoldDAE
from daelab.impl.simulation.time_stepper import TimeStepper
from daelab.impl.simulation.simulation import Simulation


class FakeProblem(FullimplicitDAEProblem):
    """FakeProblem that does absolutely nothing."""

    def F(self, u_dot, u, t):
        return None


class FakeStepper:
    def __init__(self, problem, method=None):
        self.problem = problem
        self.method = method
        self.calls = []

    def step(self, u0, t, dt, collector=None, state=None):
        u0[...] = u0 + 1
        self.calls.append((u0, t, dt))
        return u0.copy()


def make_fake_stepper():
    problem = FakeProblem((1,))
    stepper = FakeStepper(problem=problem)
    return stepper


def make_stepper_for_index_one_problem():
    problem = LinearManufacturedDAE()
    method = ConstrainedSDC(num_nodes=3, quad_type="RADAU-RIGHT", QD_type="LU")
    stepper = TimeStepper(problem, method, maxiter=6, restol=-1)
    return stepper


def make_stepper_for_index_two_problem():
    problem = LinearAscherPetzoldDAE()
    method = ConstrainedSDC(num_nodes=3, quad_type="RADAU-RIGHT", QD_type="LU")
    stepper = TimeStepper(problem, method, maxiter=10, restol=-1)
    return stepper


def test_init_attributes_are_assigned_correctly():
    t0, dt, t_end = 0.0, 0.25, 2.0

    stepper = make_stepper_for_index_two_problem()
    u0 = stepper.problem.u_exact(t0)
    sim = Simulation(stepper, t0=t0, dt=dt, t_end=t_end, u0=u0)

    assert sim.stepper is stepper
    assert sim.t0 == t0
    assert sim.dt == dt
    assert sim.t_end == t_end

    assert sim.u0 is not u0
    assert np.allclose(sim.u0.diff, u0.diff, rtol=0.0, atol=1e-14)
    assert np.allclose(sim.u0.alg, u0.alg, rtol=0.0, atol=1e-14)

    u0.diff[...] = 99.0

    assert not np.allclose(sim.u0.diff, 99.0, rtol=0.0, atol=1e-14)


def test_simulation_should_raise_value_error_if_dt_is_negative():
    t0 = 0.0
    stepper = make_stepper_for_index_two_problem()
    u0 = stepper.problem.u_exact(t0)

    match = "dt must be a positive value."
    with pytest.raises(ValueError, match=match):
        Simulation(stepper, t0=t0, dt=-0.25, t_end=2.0, u0=u0)

    with pytest.raises(ValueError, match=match):
        Simulation(stepper, t0=t0, dt=0.0, t_end=2.0, u0=u0)


def test_simulation_should_raise_value_error_if_t0_is_equal_to_or_larger_than_t_end():
    t0 = 0.0
    stepper = make_stepper_for_index_two_problem()
    u0 = stepper.problem.u_exact(t0)

    match = "Nothing to do. Please provide t0, t_end with t0 < t_end."
    with pytest.raises(ValueError, match=match):
        Simulation(stepper, t0=t0, dt=0.25, t_end=0.0, u0=u0)

    with pytest.raises(ValueError, match=match):
        Simulation(stepper, t0=t0, dt=0.25, t_end=-0.1, u0=u0)


def test_simulation_should_raise_type_error_if_u0_has_another_type_than_dtype_u():
    stepper = make_stepper_for_index_two_problem()
    u0 = Array(((3,), float))

    match = "u0 must be of type SemiexplicitArray, got Array."
    with pytest.raises(TypeError, match=match):
        Simulation(stepper, t0=0.0, dt=0.25, t_end=2.0, u0=u0)


def test_arguments_must_be_passed_by_keywords():
    stepper = make_stepper_for_index_two_problem()
    u0 = stepper.problem.u_exact(0.0)

    with pytest.raises(TypeError, match="positional"):
        Simulation(stepper, 0.0, 0.25, 2.0, u0)


@pytest.mark.parametrize(
    "t0, dt, t_end, n_steps",
    [
        (0.0, 0.25, 2.0, 8),
        (1.0, 0.01, 2.5, 150),
        (0.01, 1e-5, 0.2, 19000),
    ],
)
def test_simulation_calls_stepper_with_expected_times(t0, dt, t_end, n_steps):
    stepper = make_fake_stepper()

    prob = stepper.problem
    u0 = prob.dtype_u(prob.init)
    u0[...] = 1

    sim = Simulation(stepper, t0=t0, dt=dt, t_end=t_end, u0=u0)
    sim.run()

    assert len(sim.stepper.calls) == n_steps
    last_call = sim.stepper.calls[-1]
    assert last_call[1] == pytest.approx(t_end - dt)


@pytest.mark.parametrize(
    "t0, dt, t_end, n_steps",
    [(0.0, 0.25, 2.0, 8), (1.0, 0.01, 2.5, 150), (0.01, 1e-5, 0.2, 19000)],
)
def test_simulation_updates_the_u_value(t0, dt, t_end, n_steps):
    stepper = make_fake_stepper()

    prob = stepper.problem
    u0 = prob.dtype_u(prob.init)
    u0[...] = 1

    sim = Simulation(stepper, t0=t0, dt=dt, t_end=t_end, u0=u0)
    u_end, _ = sim.run()

    for n, call in enumerate(sim.stepper.calls):
        assert np.allclose(call[0], u0 + n + 1, rtol=0.0, atol=1e-14)

    assert np.allclose(u_end, u0 + n_steps, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize(
    "t0, dt, t_end, last_dt, n_steps",
    [
        (0.0, 0.25, 0.7, 0.2, 3),
        (1.0, 0.04, 2.5, 0.02, 38),
        (0.01, 7e-5, 0.03, 5e-5, 286),
    ],
)
def test_simulation_computes_dt_correctly_if_dt_is_not_a_multiple(
    t0, dt, t_end, last_dt, n_steps
):
    stepper = make_fake_stepper()

    prob = stepper.problem
    u0 = prob.dtype_u(prob.init)
    u0[...] = 1

    sim = Simulation(stepper, t0=t0, dt=dt, t_end=t_end, u0=u0)
    sim.run()

    calls = sim.stepper.calls
    assert len(calls) == n_steps
    assert [c[2] for c in calls[:-1]] == pytest.approx([dt] * (n_steps - 1))
    assert calls[-1][2] == pytest.approx(last_dt)
    assert calls[-1][1] + calls[-1][2] == pytest.approx(t_end)


@pytest.mark.parametrize(
    "t0, dt, t_end, n_steps",
    [
        (0.0, 0.1, 0.6, 6),
        (0.0, 0.1, 0.7, 7),
        (0.0, 0.1, 1.1, 11),
        (1.0, 0.1, 2.1, 11),
    ],
)
def test_simulation_does_not_add_a_step_due_to_rounding_errors(t0, dt, t_end, n_steps):
    stepper = make_fake_stepper()

    prob = stepper.problem
    u0 = prob.dtype_u(prob.init)
    u0[...] = 1

    sim = Simulation(stepper, t0=t0, dt=dt, t_end=t_end, u0=u0)
    sim.run()

    calls = sim.stepper.calls
    times = [call[1] for call in calls]
    dts = [call[2] for call in calls]

    assert len(calls) == n_steps
    assert dts == pytest.approx([dt] * n_steps)
    assert times == pytest.approx([t0 + i * dt for i in range(n_steps)])
    assert sum(dts) == pytest.approx(t_end - t0)
    assert times[-1] + dts[-1] == pytest.approx(t_end)


def test_simulation_run_does_not_change_the_initial_value():
    stepper = make_fake_stepper()

    prob = stepper.problem
    u0 = prob.dtype_u(prob.init)
    u0[...] = 1
    u0_before = u0.copy()

    sim = Simulation(stepper, t0=0.0, dt=0.1, t_end=1.1, u0=u0)
    sim.run()

    assert len(sim.stepper.calls) == 11

    assert np.allclose(sim.u0, u0_before, rtol=0.0, atol=1e-14)
    assert np.allclose(u0, u0_before, rtol=0.0, atol=1e-14)


def test_simulation_run_twice_gives_the_same_result():
    stepper = make_fake_stepper()

    prob = stepper.problem
    u0 = prob.dtype_u(prob.init)
    u0[...] = 1

    sim = Simulation(stepper, t0=0.0, dt=0.1, t_end=1.1, u0=u0)
    u_first, _ = sim.run()
    u_second, _ = sim.run()

    np.allclose(u_first, u0 + 11, rtol=0.0, atol=1e-14)
    np.allclose(u_first, u_second, rtol=0.0, atol=1e-14)


def test_simulation_run_reaches_exact_solution_at_t_end_for_index_two_problem():
    t0, dt, t_end = 0.0, 0.01, 1.0

    stepper = make_stepper_for_index_two_problem()

    u0 = stepper.problem.u_exact(t0)
    sim = Simulation(stepper, t0=t0, dt=dt, t_end=t_end, u0=u0)

    u_end, _ = sim.run()
    assert isinstance(u_end, SemiexplicitArray)

    prob = sim.stepper.problem
    u_ex = prob.u_exact(t_end)
    assert np.allclose(u_ex.diff, u_end.diff, rtol=0.0, atol=5e-13)
    assert np.allclose(u_ex.alg, u_end.alg, rtol=0.0, atol=3e-10)


def test_simulation_run_reaches_exact_solution_at_t_end_for_index_one_problem():
    t0, dt, t_end = 0.0, 0.01, 1.0

    stepper = make_stepper_for_index_one_problem()

    u0 = stepper.problem.u_exact(t0)
    sim = Simulation(stepper, t0=t0, dt=dt, t_end=t_end, u0=u0)

    u_end, _ = sim.run()
    assert isinstance(u_end, SemiexplicitArray)

    prob = sim.stepper.problem
    u_ex = prob.u_exact(t_end)
    assert np.allclose(u_ex.diff, u_end.diff, rtol=0.0, atol=5e-12)
    assert np.allclose(u_ex.alg, u_end.alg, rtol=0.0, atol=3e-12)
