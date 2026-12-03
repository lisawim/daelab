from collections import namedtuple
import numpy as np
import pytest

from daelab.impl.base.datatypes.semiexplicit import SemiexplicitArray
from daelab.impl.base.problems.full_implicit_dae_problem import FullimplicitDAEProblem
from daelab.impl.base.problems.semi_explicit_dae_problem import SemiexplicitDAEProblem
from daelab.impl.base.statistics.run_stats import RunStats
from daelab.impl.base.statistics.statistic import Statistic
from daelab.impl.methods.sdc_methods.constrained_sdc import ConstrainedSDC
from daelab.impl.problems.linear_ascher_petzold_dae import LinearAscherPetzoldDAE
from daelab.impl.simulation.time_stepper import TimeStepper
from daelab.impl.simulation.simulation import Simulation


Call = namedtuple("Call", "u t dt step collector state")


class FakeProblem(FullimplicitDAEProblem):
    """FakeProblem that does absolutely nothing."""

    def F(self, u_dot, u, t):
        return None


class ProblemWithDefault(LinearAscherPetzoldDAE):
    default_statistics = (Statistic("tag", "post_step", lambda state: 7),)


class FakeStepper:
    "Records its calls; does not log anything itself."

    def __init__(self, problem, method=None):
        self.problem = problem
        self.method = method
        self.calls = []

    def step(self, u0, t, dt, collector=None, state=None):
        self.calls.append(Call(u0.copy(), t, dt, state.step, collector, state))
        u0[...] = u0 + 1
        return u0.copy()


def make_fake_stepper(problem=None):
    problem = FakeProblem((1,)) if problem is None else problem
    stepper = FakeStepper(problem=problem)
    return stepper


def make_stepper_for_index_two_problem(problem=None):
    problem = LinearAscherPetzoldDAE() if problem is None else problem
    method = ConstrainedSDC(num_nodes=3, quad_type="RADAU-RIGHT", QD_type="LU")
    stepper = TimeStepper(problem, method, maxiter=10, restol=-1)
    return stepper


def test_simulation_run_returns_final_value_and_run_stats():
    stepper = make_fake_stepper()

    prob = stepper.problem
    u0 = prob.dtype_u(prob.init)
    u0[...] = 1

    sim = Simulation(stepper, t0=0.0, dt=0.25, t_end=1.0, u0=u0)
    u_end, stats = sim.run()

    assert isinstance(stats, RunStats)
    assert np.allclose(u_end, u0 + 4, rtol=0.0, atol=1e-14)
    assert [call.step for call in stepper.calls] == [0, 1, 2, 3]
    for n, call in enumerate(stepper.calls):
        assert np.allclose(call.u, u0 + n, rtol=0.0, atol=1e-14)


def test_simulation_logs_pre_run_and_post_run_once_with_start_and_end_time():
    stepper = make_fake_stepper()
    spy = Statistic("spy", ("pre_run", "post_run"), lambda state: state.step)

    prob = stepper.problem
    u0 = prob.dtype_u(prob.init)
    u0[...] = 1

    sim = Simulation(stepper, t0=1.0, dt=0.25, t_end=2.0, u0=u0, statistics=[spy])
    _, stats = sim.run()

    s = stats.get("spy")
    assert list(s.event) == ["pre_run", "post_run"]
    assert s.time == pytest.approx([1.0, 2.0])
    assert list(s.value) == [0, 3]


def test_simulation_logs_default_statistics_for_every_step():
    stepper = make_stepper_for_index_two_problem()
    u0 = stepper.problem.u_exact(0.0)

    sim = Simulation(stepper, t0=0.0, dt=0.01, t_end=0.04, u0=u0)
    _, stats = sim.run()

    niter, converged = stats.get("niter"), stats.get("converged")
    assert list(niter.step) == [0, 1, 2, 3]
    assert niter.time == pytest.approx([0.01, 0.02, 0.03, 0.04])
    assert converged.value.all()

    residual = stats.get("residual")
    for n in range(4):
        assert (residual.step == n).sum() == niter.value[n]


def test_simulation_loop_selected_statistics_by_name_and_as_object():
    stepper = make_stepper_for_index_two_problem()
    u0 = stepper.problem.u_exact(0.0)
    end_time = Statistic("end_time", "post_step", lambda state: state.time)

    sim = Simulation(
        stepper, t0=0.0, dt=0.01, t_end=0.04, u0=u0, statistics=["u", end_time]
    )
    u_end, stats = sim.run()

    assert len(stats.get("u")) == 4
    assert stats.get("end_time").value == pytest.approx([0.01, 0.02, 0.03, 0.04])

    u_logged = stats.get("u").value
    assert isinstance(u_logged[-1], SemiexplicitArray)
    assert np.allclose(u_logged[-1].diff, u_end.diff, rtol=0.0, atol=1e-14)
    assert np.allclose(u_logged[-1].alg, u_end.alg, rtol=0.0, atol=1e-14)


def test_simulation_logs_default_statistics_of_the_problem():
    class ProblemWithDefault(LinearAscherPetzoldDAE):
        default_statistics = (Statistic("tag", "post_step", lambda state: 7),)

    stepper = make_stepper_for_index_two_problem(problem=ProblemWithDefault())
    u0 = stepper.problem.u_exact(0.0)

    sim = Simulation(stepper, t0=0.0, dt=0.01, t_end=0.04, u0=u0)
    _, stats = sim.run()

    assert list(stats.get("tag").value) == [7, 7, 7, 7]


def test_simulation_run_reaches_exact_solution_at_t_end_for_index_two_problem():
    stepper = make_stepper_for_index_two_problem()
    prob = stepper.problem
    u0 = prob.u_exact(0.0)

    sim = Simulation(stepper, t0=0.0, dt=0.01, t_end=0.1, u0=u0)
    u_end, stats = sim.run()

    u_ex = prob.u_exact(0.1)
    assert isinstance(u_end, SemiexplicitArray)
    assert np.allclose(u_end.diff, u_ex.diff, rtol=0.0, atol=1e-8)
    assert np.allclose(u_end.alg, u_ex.alg, rtol=0.0, atol=1e-8)

    assert len(stats.get("niter")) == 10
    assert stats.get("niter").time == pytest.approx(0.01 * np.arange(1, 11))


NAMES = ("algebraic_constraint", "e_global_diff", "e_global_alg")


def test_iteration_values_match_niter_and_end_with_the_step_value():
    stepper = make_stepper_for_index_two_problem()
    u0 = stepper.problem.u_exact(0.0)

    _, stats = Simulation(stepper, t0=0.0, dt=0.01, t_end=0.02, u0=u0).run()

    for name in NAMES:
        for step in (0, 1):
            its = stats.get(name, step=step, event="post_iteration")
            fin = stats.get(name, step=step, event="post_step")

            assert len(fin) == 1
            assert len(its) == stats.get("niter", step=step).value[0]
            assert its.value[-1] == pytest.approx(fin.value[0])


def test_global_error_decreases_over_the_iterations():
    stepper = make_stepper_for_index_two_problem()
    u0 = stepper.problem.u_exact(0.0)

    _, stats = Simulation(stepper, t0=0.0, dt=0.1, t_end=0.1, u0=u0).run()
    its = stats.get("e_global_diff", step=0, event="post_iteration").value

    assert len(its) == 10
    assert its[0] > 10 * its[-1]


def test_last_global_errors_equal_the_errors_computed_from_the_result():
    stepper = make_stepper_for_index_two_problem()
    prob = stepper.problem
    u0 = prob.u_exact(0.0)

    u_end, stats = Simulation(stepper, t0=0.0, dt=0.01, t_end=0.04, u0=u0).run()
    u_ex = prob.u_exact(0.04)

    last_diff = np.max(np.abs(u_end.diff.values - u_ex.diff.values))
    last_alg = np.max(np.abs(u_end.alg.values - u_ex.alg.values))

    diff = stats.get("e_global_diff", event="post_step")
    alg = stats.get("e_global_alg", event="post_step")

    assert len(diff) == 4
    assert len(alg) == 4
    assert diff.value[-1] == pytest.approx(last_diff, abs=1e-14)
    assert alg.value[-1] == pytest.approx(last_alg, abs=1e-14)


# --- 13: Problem ohne exakte Lösung läuft durch -------------------------------

def test_simulation_runs_without_exact_solution_and_logs_nan():
    class WithoutExactSolution(LinearAscherPetzoldDAE):
        u_exact = SemiexplicitDAEProblem.u_exact

    u0 = LinearAscherPetzoldDAE().u_exact(0.0)
    stepper = make_fake_stepper(problem=WithoutExactSolution())

    _, stats = Simulation(stepper, t0=0.0, dt=0.01, t_end=0.02, u0=u0).run()

    assert np.all(np.isnan(stats.get("e_global_diff", event="post_step").value))
    assert np.all(np.isnan(stats.get("e_global_alg", event="post_step").value))
    assert not np.any(np.isnan(stats.get("algebraic_constraint", event="post_step").value))
