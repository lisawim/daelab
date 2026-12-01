import pytest

from daelab.impl.base.statistics.collector import StatsCollector
from daelab.impl.base.statistics.statistic import (
    GENERAL_DEFAULT,
    OPTIONAL,
    Statistic,
    statistic,
)


def names(collector):
    return [s.name for s in collector.statistics]


def general_names():
    return [s.name for s in GENERAL_DEFAULT]


@statistic("constraint", when="post_step")
def constraint(state):
    return 0.0


@statistic("extra", when="post_step")
def extra(state):
    return 1.0


class PlainProblem:
    pass


class DAEProblem:
    default_statistics = (constraint,)


def test_without_selection_only_general_defaults_are_logged():
    assert names(StatsCollector(PlainProblem())) == general_names()


def test_problem_may_be_none():
    assert names(StatsCollector(None)) == general_names()


def test_defaults_of_the_problem_follow_the_general_defaults():
    assert names(StatsCollector(DAEProblem())) == general_names() + ["constraint"]


def test_optional_statistic_is_selected_by_name():
    c = StatsCollector(PlainProblem(), ["u"])

    assert c.statistics[-1] is OPTIONAL["u"]


def test_statistic_object_is_selected_as_it_is():
    c = StatsCollector(PlainProblem(), [extra])

    assert c.statistics[-1] is extra


def test_order_is_general_then_problem_then_selection():
    c = StatsCollector(DAEProblem(), ["u", extra])

    assert names(c) == general_names() + ["constraint", "u", "extra"]


def test_statistics_are_immutable_tuple():
    assert isinstance(StatsCollector(None).statistics, tuple)


def test_unknown_name_raises_value_error_and_lists_optional_names():
    with pytest.raises(ValueError, match="Unknown statistic 'nope'.*u"):
        StatsCollector(None, ["nope"])


def test_name_of_a_default_statistic_says_it_is_already_logged():
    with pytest.raises(ValueError, match="already logged by default"):
        StatsCollector(None, ["residual"])


def test_name_of_a_problem_default_says_it_is_already_logged():
    with pytest.raises(ValueError, match="already logged by default"):
        StatsCollector(DAEProblem(), ["constraint"])


def test_statistic_object_clashing_with_a_default_raises_value_error():
    clash = Statistic("residual", "post_step", lambda state: 0)

    with pytest.raises(ValueError, match="'residual' is registered more than once"):
        StatsCollector(None, [clash])


def test_statistic_object_clashing_with_problem_default_raises_value_error():
    clash = Statistic("constraint", "post_step", lambda state: 0)

    with pytest.raises(ValueError, match="'constraint' is registered more than once"):
        StatsCollector(DAEProblem(), [clash])


def test_same_statistic_selected_twice_raises_value_error():
    with pytest.raises(ValueError, match="'u' is registered more than once"):
        StatsCollector(None, ["u", "u"])


def test_problem_default_clashing_with_general_default_raises_value_error():
    class BadProblem:
        default_statistics = (Statistic("niter", "post_step", lambda state: 0),)

    with pytest.raises(ValueError, match="'niter' is registered more than once"):
        StatsCollector(BadProblem())


def test_single_string_instead_of_a_sequence_raises_type_error():
    with pytest.raises(TypeError, match="single string"):
        StatsCollector(None, "u")


def test_item_of_wrong_type_raises_type_error():
    with pytest.raises(TypeError, match="int"):
        StatsCollector(None, [42])
