import numpy as np
import pytest

from daelab.impl.base.statistics.run_state import RunState
from daelab.impl.base.statistics.statistic import (
    Statistic,
    GENERAL_DEFAULT,
    OPTIONAL,
)


def by_name(statistics):
    return {s.name: s for s in statistics}


class Copyable:
    """Stand-in for daelab's Array types: has copy(), is not an ndarray."""

    def __init__(self, value):
        self.value = value

    def copy(self):
        return Copyable(self.value)


def test_general_default_is_an_immutable_tuple_of_statistics():
    assert isinstance(GENERAL_DEFAULT, tuple)
    assert all(isinstance(s, Statistic) for s in GENERAL_DEFAULT)


def test_general_default_names_are_unique_and_complete():
    names = [s.name for s in GENERAL_DEFAULT]

    assert sorted(names) == ["converged", "niter", "residual", "runtime"]
    assert len(set(names)) == len(names)


@pytest.mark.parametrize(
    "name, events",
    [
        ("residual", ("post_iteration",)),
        ("niter", ("post_step",)),
        ("converged", ("post_step",)),
        ("runtime", ("post_run",)),
    ],
)
def test_general_default_is_logged_at_expected_events(name, events):
    assert by_name(GENERAL_DEFAULT)[name].events == events


@pytest.mark.parametrize(
    "name, expected",
    [("residual", 1e-9), ("niter", 7), ("converged", True), ("runtime", 2.5)],
)
def test_general_default_reads_the_matching_field(name, expected):
    state = RunState(residual=1e-9, iteration=7, converged=True, elapsed=2.5)

    assert by_name(GENERAL_DEFAULT)[name].func(state) == expected


def test_optional_keys_match_statistic_names():
    assert all(key == s.name for key, s in OPTIONAL.items())


def test_optional_does_not_clash_with_general_defaults():
    state = RunState(u=np.array([1.0, 2.0]))

    stored = OPTIONAL["u"].func(state)
    state.u[0] = 99.0

    assert stored is not state.u
    np.testing.assert_allclose(stored, [1.0, 2.0])


def test_optional_u_uses_copy_method_of_daelab_types():
    state = RunState(u=Copyable(3.0))

    stored = OPTIONAL["u"].func(state)

    assert isinstance(stored, Copyable)
    assert state.u is not stored
