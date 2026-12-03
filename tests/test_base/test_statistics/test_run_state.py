import numpy as np
import pytest

from daelab.impl.base.statistics.run_state import RunState


def test_defaults():
    state = RunState()

    assert state.problem is None
    assert state.method is None
    assert state.step == 0
    assert state.t == 0.0
    assert state.dt == 0.0
    assert state.iteration == 0
    assert state.residual is np.nan
    assert state.u is None
    assert not state.converged
    assert state.elapsed == 0.0


def test_time_is_end_of_step():
    state = RunState(t=0.4, dt=0.1)

    assert state.time == pytest.approx(0.5)


def test_time_follows_updates_of_t_and_dt():
    state = RunState(t=1.0, dt=0.5)
    state.t, state.dt = 2.0, 0.25

    assert state.time == pytest.approx(2.25)


def test_fields_can_be_updated_in_place():
    state = RunState()
    state.step, state.iteration, state.converged = 3, 7, True

    assert (state.step, state.iteration, state.converged) == (3, 7, True)


def test_instances_are_independent():
    state_a, state_b = RunState(), RunState()
    state_a.step = 5

    assert state_b.step == 0


def test_arguments_must_be_passed_by_keyword():
    with pytest.raises(TypeError):
        RunState(None, None, 1)


def test_time_is_read_only():
    state = RunState()

    with pytest.raises(AttributeError):
        state.time = 1.0
