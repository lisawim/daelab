import pytest

from daelab.impl.base.problems.semi_explicit_dae_problem import (
    SemiexplicitDAEProblem,
    IMEXSplitting,
)
from daelab.impl.problems.linear_manufactured_dae import LinearManufacturedDAE
from daelab.impl.problems.linear_stiff_dae import LinearStiffDAE


class ProblemOnlyImpl(IMEXSplitting, SemiexplicitDAEProblem):
    def __init__(self, nvars_diff=(1,), nvars_alg=(1,)):
        super().__init__(nvars_diff=nvars_diff, nvars_alg=nvars_alg)

    def f_diff_impl(self, u, t):
        return u

    def f_alg(self, u, t):
        return 2 * u


class ProblemOnlyExpl(IMEXSplitting, SemiexplicitDAEProblem):
    def __init__(self, nvars_diff=(1,), nvars_alg=(1,)):
        super().__init__(nvars_diff=nvars_diff, nvars_alg=nvars_alg)

    def f_diff_expl(self, u, t):
        return u + 1.0

    def f_alg(self, u, t):
        return 2.5 * u


def test_base_class_does_not_support_imex():
    assert not SemiexplicitDAEProblem.supports_imex


def test_linear_manufactured_dae_does_not_support_imex():
    assert not LinearManufacturedDAE.supports_imex
    assert not LinearManufacturedDAE().supports_imex


def test_mixin_sets_supports_imex_on_class_and_instance():
    assert IMEXSplitting.supports_imex
    assert LinearStiffDAE.supports_imex
    assert LinearStiffDAE().supports_imex


def test_imex_splitting_should_raise_type_error_without_f_diff_expl():
    with pytest.raises(TypeError):
        ProblemOnlyImpl()


def test_imex_splitting_should_raise_type_error_without_f_diff_impl():
    with pytest.raises(TypeError):
        ProblemOnlyExpl()


def test_abstract_f_diff_impl_f_diff_expl_raises_not_implemented_error_when_called():
    problem = LinearStiffDAE()

    with pytest.raises(
        NotImplementedError, match=r"Subclasses must implement f_diff_impl\(u, t\)\."
    ):
        super(LinearStiffDAE, problem).f_diff_impl(None, 0.0)

    with pytest.raises(
        NotImplementedError, match=r"Subclasses must implement f_diff_expl\(u, t\)\."
    ):
        super(LinearStiffDAE, problem).f_diff_expl(None, 0.0)
