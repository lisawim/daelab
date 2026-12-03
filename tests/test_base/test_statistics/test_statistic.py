import dataclasses
import pytest

from daelab.impl.base.statistics.statistic import EVENTS, Statistic, statistic


def test_events_contains_pre_and_post_for_each_scope():
    assert set(EVENTS) == {
        "pre_iteration",
        "post_iteration",
        "pre_step",
        "post_step",
        "pre_run",
        "post_run",
    }


def test_single_event_is_normalized_to_tuple():
    s = Statistic("a", "post_step", lambda state: 1)
    assert s.events == ("post_step",)


def test_multiple_events_are_kept_in_order():
    s = Statistic("a", ("pre_iteration", "post_iteration"), lambda state: 1)
    assert s.events == ("pre_iteration", "post_iteration")


@pytest.mark.parametrize("when", ["step", "post_foo", ("post_step", "oops")])
def test_statistic_should_raise_value_error_for_unknown_event(when):
    with pytest.raises(ValueError, match="Unknown event"):
        Statistic("a", when, lambda state: 1)


def test_statistic_should_raise_value_error_for_empty_when():
    match = "'when' must contain at least one event."
    with pytest.raises(ValueError, match=match):
        Statistic("a", (), lambda state: 1)


def test_statistic_is_frozen():
    s = Statistic("a", "post_step", lambda state: 1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.name = "b"


def test_decorator_returns_statistic_with_defaults():
    @statistic("energy")
    def energy(state):
        return 2 * state

    assert isinstance(energy, Statistic)
    assert energy.name == "energy"
    assert energy.events == ("post_step",)
    assert energy.func(21) == 42


def test_decorator_accepts_event_tuple():
    @statistic("x", when=("pre_run", "post_run"))
    def x(state):
        return 0

    assert isinstance(x, Statistic)
    assert x.name == "x"
    assert x.events == ("pre_run", "post_run")
    assert x.func(42) == 0
