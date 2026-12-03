import dataclasses

import numpy as np
import pytest

from daelab.impl.base.statistics.run_stats import Record, RunStats, Series


@pytest.fixture
def stats():
    return RunStats(
        {
            "residual": [
                Record(0, 1, 0.1, 1e-2, "post_iteration"),
                Record(0, 2, 0.1, 1e-4, "post_iteration"),
                Record(1, 1, 0.2, 1e-3, "post_iteration"),
            ],
            "energy": [
                Record(0, 0, 0.0, -0.5, "pre_step"),
                Record(0, 3, 0.1, -0.5, "post_step"),
                Record(1, 0, 0.1, -0.5, "pre_step"),
                Record(1, 3, 0.2, -0.5, "post_step"),
            ],
            "u": [
                Record(0, 3, 0.1, np.array([1.0, 2.0]), "post_step"),
                Record(1, 3, 0.2, np.array([3.0, 4.0]), "post_step"),
            ],
        }
    )


def test_record_has_named_fields():
    r = Record(2, 3, 0.5, 7.0, "post_step")

    assert (r.step, r.iteration, r.time, r.value, r.event) == (
        2,
        3,
        0.5,
        7.0,
        "post_step",
    )


def test_names_returns_statistics_in_insertion_order(stats):
    assert stats.names() == ["residual", "energy", "u"]


def test_contains(stats):
    assert "residual" in stats
    assert "missing" not in stats


def test_get_returns_series_with_all_entries(stats):
    s = stats.get("residual")

    assert isinstance(s, Series)
    assert len(s) == 3
    np.testing.assert_array_equal(s.step, [0, 0, 1])
    np.testing.assert_array_equal(s.iteration, [1, 2, 1])
    np.testing.assert_allclose(s.time, [0.1, 0.1, 0.2])
    np.testing.assert_allclose(s.value, [1e-2, 1e-4, 1e-3])
    assert list(s.event) == ["post_iteration"] * 3


def test_get_returns_numeric_dtypes(stats):
    s = stats.get("residual")

    assert np.issubdtype(s.step.dtype, np.integer)
    assert np.issubdtype(s.iteration.dtype, np.integer)
    assert np.issubdtype(s.time.dtype, np.floating)


def test_get_stacks_array_values_along_first_axis(stats):
    s = stats.get("u")

    assert s.value.shape == (2, 2)
    np.testing.assert_allclose(s.value, [[1.0, 2.0], [3.0, 4.0]])


def test_get_returns_object_array_for_values_of_different_shapes():
    ragged = RunStats(
        {
            "x": [
                Record(0, 0, 0.0, np.zeros(2), "post_step"),
                Record(1, 0, 0.1, np.zeros(3), "post_step"),
            ]
        }
    )

    s = ragged.get("x")

    assert s.value.dtype == object
    assert len(s) == 2
    assert s.value[1].shape == (3,)


def test_get_filters_by_step(stats):
    s = stats.get("residual", step=1)

    np.testing.assert_array_equal(s.step, [1])
    np.testing.assert_allclose(s.value, [1e-3])


def test_get_filters_by_event(stats):
    s = stats.get("energy", event="pre_step")

    assert list(s.event) == ["pre_step", "pre_step"]
    np.testing.assert_allclose(s.time, [0.0, 0.1])


def test_get_combines_step_and_event_filter(stats):
    s = stats.get("energy", step=1, event="post_step")

    assert len(s) == 1
    np.testing.assert_allclose(s.time, [0.2])


def test_get_with_step_zero_is_not_treated_as_no_filter(stats):
    assert len(stats.get("residual", step=0)) == 2


def test_get_with_no_match_returns_empty_series(stats):
    s = stats.get("residual", step=99)

    assert len(s) == 0
    assert s.step.shape == (0,)


def test_get_unknown_name_raises_key_error_listing_available_names(stats):
    with pytest.raises(KeyError, match="Unknown statistic 'missing'"):
        stats.get("missing")

    with pytest.raises(KeyError, match="residual"):
        stats.get("missing")


def test_stats_do_not_change_when_input_records_change():
    records = {"a": [Record(0, 0, 0.0, 1.0, "post_step")]}
    stats = RunStats(records)

    records["a"].append(Record(1, 0, 0.1, 2.0, "post_step"))

    assert len(stats.get("a")) == 1


def test_series_is_frozen(stats):
    s = stats.get("residual")

    with pytest.raises(dataclasses.FrozenInstanceError):
        s.value = None
