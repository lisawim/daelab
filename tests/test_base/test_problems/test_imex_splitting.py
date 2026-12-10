import numpy as np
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


class SplitProblem(IMEXSplitting, SemiexplicitDAEProblem):
    def __init__(self, nvars_diff=(2,), nvars_alg=(1,), **kwargs):
        super().__init__(nvars_diff=nvars_diff, nvars_alg=nvars_alg, **kwargs)

    def f_diff_impl(self, u, t):
        f = self.dtype_diff(self.init_diff)
        f[:] = (2.0 * u.diff[0], u.alg[0])
        return f

    def f_diff_expl(self, u, t):
        f = self.dtype_diff(self.init_diff)
        f[:] = (1.0, -u.diff[1])
        return f

    def f_alg(self, u, t):
        g = self.dtype_alg(self.init_alg)
        g[:] = u.diff[0] + u.alg[0]
        return g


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


def test_raises_not_implemented_error_if_methods_not_implemented(nvars=(1,)):
    problem = SplitProblem()

    u0 = problem.dtype_u(problem.init)
    u0[:] = (1.5, 2.0)

    with pytest.raises(
        NotImplementedError,
        match=r"Subclasses must implement jac_f_diff_impl\(u, t\)\.",
    ):
        problem.jac_f_diff_impl(u0, 0.0)

    with pytest.raises(
        NotImplementedError,
        match=r"Subclasses must implement jac_f_diff_expl\(u, t\)\.",
    ):
        problem.jac_f_diff_expl(u0, 0.0)


def test_f_diff_is_sum_of_impl_and_expl():
    prob = SplitProblem()

    u = prob.dtype_u(prob.init)
    u.diff[:] = (0.5, -1.5)
    u.alg[:] = 3.0

    t = 0.0
    expected = prob.f_diff_impl(u, t) + prob.f_diff_expl(u, t)

    assert np.allclose(prob.f_diff(u, t), expected, rtol=0.0, atol=1e-14)
    assert np.allclose(prob.f_diff(u, t), [2.0, 4.5], rtol=0.0, atol=1e-14)


def test_f_diff_contains_summed_f_diff_and_f_alg():
    prob = SplitProblem()

    u = prob.dtype_u(prob.init)
    u.diff[:] = (0.5, -1.5)
    u.alg[:] = 3.0

    t = 0.0
    assert np.allclose(prob.f_diff(u, t), [2.0, 4.5], rtol=0.0, atol=1e-14)
    assert np.allclose(prob.f_alg(u, t), [3.5], rtol=0.0, atol=1e-14)
