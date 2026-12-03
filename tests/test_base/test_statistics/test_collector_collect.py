import numpy as np
import pytest

from daelab.impl.base.statistics.collector import StatsCollector
from daelab.impl.base.statistics.run_state import RunState
from daelab.impl.base.statistics.run_stats import RunStats
from daelab.impl.base.statistics.statistic import Statistic, statistic


@statistic("both", when=("pre_step", "post_step"))
def both(state):
    return state.step * 10


@statistic("only_pre_run", when="pre_run")
def only_pre_run(state):
    return -1


def make_state(**kwargs):
    defaults = {
        "step": 2,
        "t": 0.4,
        "dt": 0.1,
        "iteration": 3,
        "residual": 1e-8,
        "u": np.ones(2),
    }
    return RunState(**{**defaults, **kwargs})


def test_only_statistics_registered_for_the_event_are_logged():
    c = StatsCollector(None, [both])

    c.collect("post_iteration", make_state())
    stats = c.result()

    assert len(stats.get("residual")) == 1
    assert len(stats.get("both")) == 0
    assert len(stats.get("niter")) == 0


def test_record_contains_step_iteration_value_and_event():
    c = StatsCollector(None)

    c.collect("post_iteration", make_state(step=2, iteration=3, residual=1e-8))
    s = c.result().get("residual")

    np.testing.assert_array_equal(s.step, [2])
    np.testing.assert_array_equal(s.iteration, [3])
    np.testing.assert_allclose(s.value, [1e-8])
    assert list(s.event) == ["post_iteration"]


@pytest.mark.parametrize(
    "event, expected_time",
    [("pre_step", 0.4), ("post_step", 0.5)],
)
def test_time_is_start_of_step_for_pre_and_end_of_step_for_post(event, expected_time):
    c = StatsCollector(None, [both])

    c.collect(event, make_state(t=0.4, dt=0.1))

    np.testing.assert_allclose(c.result().get("both").time, [expected_time])


def test_statistic_with_several_events_is_logged_at_each_of_them():
    c = StatsCollector(None, [both])

    c.collect("pre_step", make_state(step=1))
    c.collect("post_step", make_state(step=1))
    s = c.result().get("both")

    assert list(s.event) == ["pre_step", "post_step"]
    np.testing.assert_allclose(s.value, [10, 10])


def test_values_of_several_calls_are_appended_in_order():
    c = StatsCollector(None)

    for k in range(3):
        c.collect("post_step", make_state(step=k, iteration=k + 5))
    s = c.result().get("niter")

    np.testing.assert_array_equal(s.step, [0, 1, 2])
    np.testing.assert_array_equal(s.value, [5, 6, 7])


def test_statistic_function_receives_the_state_object():
    seen = []
    spy = Statistic("spy", "post_step", lambda state: seen.append(state) or 0)
    state = make_state()

    StatsCollector(None, [spy]).collect("post_step", state)

    assert seen == [state] and seen[0] is state


def test_defaults_of_the_problem_are_logged():
    class Problem:
        default_statistics = (both,)

    c = StatsCollector(Problem())
    c.collect("post_step", make_state(step=4))

    np.testing.assert_allclose(c.result().get("both").value, [40])


def test_unknown_event_raises_value_error():
    with pytest.raises(ValueError, match="Unknown event 'post_foo'"):
        StatsCollector(None).collect("post_foo", make_state())


def test_failing_statistic_raises_runtime_error_with_context_and_cause():
    boom = Statistic("boom", "post_step", lambda state: 1 / 0)
    c = StatsCollector(None, [boom])

    with pytest.raises(RuntimeError) as info:
        c.collect("post_step", make_state(step=2, iteration=3))

    message = str(info.value)
    assert "'boom'" in message and "'post_step'" in message
    assert "step 2" in message and "iteration 3" in message
    assert isinstance(info.value.__cause__, ZeroDivisionError)


def test_result_contains_every_statistic_even_if_never_logged():
    stats = StatsCollector(None, [only_pre_run]).result()

    assert isinstance(stats, RunStats)
    assert "only_pre_run" in stats
    assert len(stats.get("only_pre_run")) == 0
    assert stats.names() == [
        "residual",
        "niter",
        "converged",
        "runtime",
        "only_pre_run",
    ]


def test_result_is_not_changed_by_later_collect_calls():
    c = StatsCollector(None)
    c.collect("post_step", make_state(step=0))
    stats = c.result()

    c.collect("post_step", make_state(step=1))

    assert len(stats.get("niter")) == 1
