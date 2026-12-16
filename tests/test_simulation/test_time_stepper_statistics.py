import numpy as np

from daelab.impl.base.problems.full_implicit_dae_problem import FullimplicitDAEProblem
from daelab.impl.base.statistics.run_state import RunState
from daelab.impl.simulation.time_stepper import TimeStepper


U0, U_END = np.array([1.0]), np.array([2.0])


class DummyImplicitDAE(FullimplicitDAEProblem):
    """Minimal DAE problem; the stepper only passes it on to the method."""

    def F(self, u_dot, u, t):
        return u_dot - u


class FakeMethod:
    """Method that returns prescribed residuals and records its calls."""

    def __init__(self, residuals):
        self.residuals = list(residuals)
        self.calls = []
        self.u = [None]

    def bind(self, problem):
        self.problem = problem
        return self

    def init_node_values(self, t, dt):
        self.calls.append("init")

    def update_node_values(self, t, dt, k):
        self.calls.append("update")

    def compute_residual(self, dt):
        self.calls.append("residual")
        return self.residuals.pop(0)

    def step_update(self):
        self.calls.append("step_update")
        return U_END


class SpyCollector:
    """Remembers what the state looked like at each call."""

    def __init__(self):
        self.calls = []

    def collect(self, event, state):
        self.calls.append(
            {
                "event": event,
                "iteration": state.iteration,
                "residual": state.residual,
                "converged": state.converged,
                "t": state.t,
                "dt": state.dt,
                "u": state.u,
                "state": state,
            }
        )

    def events(self):
        return [c["event"] for c in self.calls]


def make_stepper(residuals, maxiter=10, restol=1e-12):
    problem, method = DummyImplicitDAE(nvars=(3, 64)), FakeMethod(residuals)
    return TimeStepper(problem, method, maxiter, restol), method


def test_events_are_triggered_in_order():
    stepper, _ = make_stepper([1e-1, 1e-5, 1e-13])
    spy = SpyCollector()

    stepper.step(U0, 0.0, 0.1, collector=spy)

    assert spy.events() == (
        ["pre_step"] + ["pre_iteration", "post_iteration"] * 3 + ["post_step"]
    )


def test_iteration_counts_finished_sweeps():
    stepper, _ = make_stepper([1e-1, 1e-5, 1e-13])
    spy = SpyCollector()

    stepper.step(U0, 0.0, 0.1, collector=spy)

    pre = [c["iteration"] for c in spy.calls if c["event"] == "pre_iteration"]
    post = [c["iteration"] for c in spy.calls if c["event"] == "post_iteration"]
    assert pre == [0, 1, 2]
    assert post == [1, 2, 3]
    assert spy.calls[-1]["iteration"] == 3


def test_residual_is_nan_before_first_sweep_and_then_the_latest_one():
    stepper, _ = make_stepper([1e-1, 1e-5, 1e-13])
    spy = SpyCollector()

    stepper.step(U0, 0.0, 0.1, collector=spy)

    pre = [c["residual"] for c in spy.calls if c["event"] == "pre_iteration"]
    post = [c["residual"] for c in spy.calls if c["event"] == "post_iteration"]
    assert np.isnan(pre[0])
    assert pre[1:] == [1e-1, 1e-5]
    assert post == [1e-1, 1e-5, 1e-13]


def test_u_is_a_copy_of_the_start_value_before_and_of_the_end_value_after():
    stepper, _ = make_stepper([1e-13])
    spy = SpyCollector()

    stepper.step(U0, 0.0, 0.1, collector=spy)

    np.testing.assert_allclose(spy.calls[0]["u"], U0)
    assert spy.calls[0]["u"] is not U0
    np.testing.assert_allclose(spy.calls[-1]["u"], U_END)
    assert spy.calls[-1]["u"] is not U_END


def test_t_and_dt_are_set_in_the_state():
    stepper, _ = make_stepper([1e-13])
    spy = SpyCollector()

    stepper.step(U0, 0.4, 0.1, collector=spy)

    assert all(c["t"] == 0.4 and c["dt"] == 0.1 for c in spy.calls)


def test_converged_is_true_after_reaching_the_tolerance():
    stepper, _ = make_stepper([1e-1, 1e-13])
    spy = SpyCollector()

    stepper.step(U0, 0.0, 0.1, collector=spy)

    assert spy.calls[0]["converged"] is False
    assert spy.calls[-1]["converged"] is True


def test_converged_is_true_if_maxiter_is_reached_first():
    stepper, _ = make_stepper([1e-1, 1e-2], maxiter=2)
    spy = SpyCollector()

    stepper.step(U0, 0.0, 0.1, collector=spy)

    assert spy.events().count("post_iteration") == 2
    assert spy.calls[-1]["converged"] is True


def test_negative_restol_runs_exactly_maxiter_sweeps_and_counts_as_converged():
    stepper, _ = make_stepper([1e-1, 1e-5, 1e-13], maxiter=3, restol=-1.0)
    spy = SpyCollector()

    stepper.step(U0, 0.0, 0.1, collector=spy)

    assert spy.events().count("post_iteration") == 3
    assert spy.calls[-1]["converged"] is True


def test_maxiter_zero_triggers_only_step_events():
    stepper, _ = make_stepper([], maxiter=0)
    spy = SpyCollector()

    stepper.step(U0, 0.0, 0.1, collector=spy)

    assert spy.events() == ["pre_step", "post_step"]
    assert spy.calls[-1]["iteration"] == 0
    assert spy.calls[-1]["converged"] is True


def test_step_returns_the_value_of_step_update_with_and_without_collector():
    stepper, _ = make_stepper([1e-13])
    assert stepper.step(U0, 0.0, 0.1) is U_END

    stepper, _ = make_stepper([1e-13])
    assert stepper.step(U0, 0.0, 0.1, collector=SpyCollector()) is U_END


def test_method_calls_are_the_same_with_and_without_collector():
    plain, m_plain = make_stepper([1e-1, 1e-13])
    logged, m_logged = make_stepper([1e-1, 1e-13])

    plain.step(U0, 0.0, 0.1)
    logged.step(U0, 0.0, 0.1, collector=SpyCollector())

    assert m_plain.calls == m_logged.calls
    assert m_plain.calls == [
        "init",
        "update",
        "residual",
        "step_update",
        "update",
        "residual",
        "step_update",
        "step_update",
    ]


def test_given_state_is_updated_in_place_and_keeps_its_other_fields():
    stepper, _ = make_stepper([1e-13])
    state = RunState(step=7)
    spy = SpyCollector()

    stepper.step(U0, 0.0, 0.1, collector=spy, state=state)

    assert all(c["state"] is state for c in spy.calls)
    assert state.step == 7
    np.testing.assert_allclose(state.u, U_END)


def test_state_is_created_with_problem_and_method_if_not_given():
    stepper, method = make_stepper([1e-13])
    spy = SpyCollector()

    stepper.step(U0, 0.0, 0.1, collector=spy)

    state = spy.calls[0]["state"]
    assert isinstance(state.problem, DummyImplicitDAE)
    assert state.method is method
