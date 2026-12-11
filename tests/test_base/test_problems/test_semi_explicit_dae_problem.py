import numpy as np
import pytest

from daelab.impl.base.datatypes.array import Array
from daelab.impl.base.datatypes.partitioned import IMEXArray
from daelab.impl.base.datatypes.semiexplicit import (
    SemiexplicitArray,
    SemiexplicitIMEXArray,
)
from daelab.impl.base.node_solvers.node_solvers import add_flat
from daelab.impl.base.problems.semi_explicit_dae_problem import (
    SemiexplicitDAEProblem,
    algebraic_constraint,
    e_global_diff,
    e_global_alg,
)
from daelab.impl.base.statistics.collector import StatsCollector
from daelab.impl.base.statistics.run_state import RunState
from daelab.impl.problems.linear_ascher_petzold_dae import LinearAscherPetzoldDAE
from daelab.impl.problems.linear_manufactured_dae import LinearManufacturedDAE
from daelab.impl.problems.linear_stiff_dae import LinearStiffDAE


class OtherArray(Array):
    pass


class CustomPartsArray(SemiexplicitArray):
    dtype_diff = OtherArray
    dtype_alg = OtherArray


class IncompleteSemiexplicitDAE(SemiexplicitDAEProblem):
    """Dummy DAE problem without implementations of f_diff and f_alg."""


class DummySemiexplicitDAE(SemiexplicitDAEProblem):
    """Dummy DAE problem with implementations of f_diff and f_alg."""

    def f_diff(self, u, t):
        return -u.diff[:] + u.alg[:]

    def f_alg(self, u, t):
        return u.diff[:] + u.alg[:] - 1


class ProblemWithCustomParts(DummySemiexplicitDAE):
    dtype_u = CustomPartsArray


class ProblemWithImexRhs(DummySemiexplicitDAE):
    dtype_f = SemiexplicitIMEXArray


class DummySemiexplicitDAEWithExactSolution(DummySemiexplicitDAE):
    """Dummy DAE problem with an exact solution."""

    def u_exact(self, t):
        return 1.0


class DummyMissingFDiff(SemiexplicitDAEProblem):
    """Dummy DAE problem without implementation of f_diff."""

    def f_alg(self, u, t):
        return u.diff[:] + u.alg[:] - 1


class DummyMissingFAlg(SemiexplicitDAEProblem):
    """Dummy DAE problem without implementation of f_alg."""

    def f_diff(self, u, t):
        return -u.diff[:] + u.alg[:]


def random_u(problem, seed):
    rng = np.random.default_rng(seed)
    u = problem.dtype_u(problem.init)
    u.diff[...] = rng.standard_normal(problem.nvars_diff)
    u.alg[...] = rng.standard_normal(problem.nvars_alg)
    return u


@pytest.fixture(
    params=[LinearAscherPetzoldDAE, LinearManufacturedDAE, LinearStiffDAE]
)
def problem(request):
    return request.param()


def test_attribute_init_should_be_tuple_of_dtype_and_nvars(
    nvars_diff=(1,), nvars_alg=(3,)
):
    problem = DummySemiexplicitDAE(
        nvars_diff=nvars_diff, nvars_alg=nvars_alg, dtype=complex
    )

    assert problem.init == (nvars_diff, nvars_alg, complex), (
        "init is not set to (nvars_diff, nvars_alg, dtype)."
    )
    assert problem.init_diff == (nvars_diff, complex), (
        "init_diff is not set to (nvars_diff, dtype)."
    )
    assert problem.init_alg == (nvars_alg, complex), (
        "init_alg is not set to (nvars_alg, dtype)."
    )


def test_dtype_diff_and_dtype_alg_are_array_by_default():
    problem = DummySemiexplicitDAE((2,), (1,))

    assert problem.dtype_diff is Array
    assert problem.dtype_alg is Array


def test_dtype_diff_and_dtype_alg_follow_dtype_u():
    problem = ProblemWithCustomParts((2,), (1,))

    assert problem.dtype_diff is OtherArray
    assert problem.dtype_alg is OtherArray


def test_dtype_diff_and_dtype_alg_do_not_depend_on_dtype_f():
    problem = ProblemWithImexRhs((2,), (1,))

    assert problem.dtype_diff is Array
    assert type(problem.dtype_f(problem.init).diff) is IMEXArray


def test_dtype_diff_and_dtype_alg_create_zero_arrays_with_shape_of_the_parts():
    problem = DummySemiexplicitDAE((2, 3), (1, 3), dtype=float)

    d, a = problem.dtype_diff(problem.init_diff), problem.dtype_alg(problem.init_alg)

    assert d.shape == (2, 3) and a.shape == (1, 3)
    assert d.dtype == np.dtype(float) and a.dtype == np.dtype(float)

    assert not np.any(d.values) and not np.any(a.values)


def test_attribute_is_semiexplicit_dae_should_set_to_True(nvars=(1,)):
    problem = DummySemiexplicitDAE(nvars_diff=nvars, nvars_alg=nvars)

    assert problem.is_semiexplicit_dae, "is_semiexplicit_dae is not set to True!"


def test_nvars_attributes_as_integer_is_transformed_into_correct_shape():
    nvars = 1
    dae_problem = DummySemiexplicitDAE(nvars_diff=nvars, nvars_alg=nvars)

    assert dae_problem.nvars_diff == (nvars,), (
        "nvars_diff is not transformed into the correct shape!"
    )
    assert dae_problem.nvars_alg == (nvars,), (
        "nvars_alg is not transformed into the correct shape!"
    )


def test_should_raise_value_error_if_diff_alg_vars_have_different_spatial_dimensions():
    nvars_diff = (2, 128, 256)
    nvars_alg = (1, 128, 128)

    err_msg = (
        "Differential and algebraic variables must have the same spatial dimensions"
    )
    with pytest.raises(ValueError, match=err_msg):
        DummySemiexplicitDAE(nvars_diff=nvars_diff, nvars_alg=nvars_alg)


def test_raises_type_error_without_f_diff_and_f_alg(nvars=(1,)):
    with pytest.raises(TypeError):
        IncompleteSemiexplicitDAE(nvars_diff=nvars, nvars_alg=nvars)


def test_abstract_f_diff_raises_not_implemented_error_when_called(nvars=(1,)):
    problem = DummySemiexplicitDAE(nvars_diff=nvars, nvars_alg=nvars)

    with pytest.raises(
        NotImplementedError, match=r"Subclasses must implement f_diff\(u, t\)\."
    ):
        super(DummySemiexplicitDAE, problem).f_diff(None, 0.0)


def test_abstract_f_alg_raises_not_implemented_error_when_called(nvars=(1,)):
    problem = DummySemiexplicitDAE(nvars_diff=nvars, nvars_alg=nvars)

    with pytest.raises(
        NotImplementedError, match=r"Subclasses must implement f_alg\(u, t\)\."
    ):
        super(DummySemiexplicitDAE, problem).f_alg(None, 0.0)


def test_instantiation_is_successful(nvars=(1,)):
    problem = DummySemiexplicitDAE(nvars_diff=nvars, nvars_alg=nvars)

    assert isinstance(problem, SemiexplicitDAEProblem), (
        "Problem was not an instance of SemiexplicitDAEProblem!"
    )


def test_raises_type_error_without_f_diff(nvars=(1,)):
    with pytest.raises(TypeError):
        DummyMissingFDiff(nvars_diff=nvars, nvars_alg=nvars)


def test_raises_type_error_without_f_alg(nvars=(1,)):
    with pytest.raises(TypeError):
        DummyMissingFAlg(nvars_diff=nvars, nvars_alg=nvars)


def test_raises_not_implemented_error_if_methods_not_implemented(nvars=(1,)):
    problem = DummySemiexplicitDAE(nvars_diff=nvars, nvars_alg=nvars)

    u0 = problem.dtype_u(problem.init)
    u0[:] = (1.5, 2.0)

    with pytest.raises(
        NotImplementedError,
        match=r"Subclasses must implement jac_f_diff\(u, t\)\.",
    ):
        problem.jac_f_diff(u0, 0.0)

    with pytest.raises(
        NotImplementedError,
        match=r"Subclasses must implement jac_f_alg\(u, t\)\.",
    ):
        problem.jac_f_alg(u0, 0.0)

    with pytest.raises(
        NotImplementedError,
        match="This problem does not provide an exact solution for u.",
    ):
        problem.u_exact(0.0)


def test_u_exact_can_be_overridden_in_subclass(nvars=(1,)):
    problem = DummySemiexplicitDAEWithExactSolution(nvars_diff=nvars, nvars_alg=nvars)

    assert problem.u_exact(0.0) == 1.0, (
        "u_exact was not successfully overriden in subclass!"
    )


T, DT = 0.5, 0.1


class StubProblem(LinearAscherPetzoldDAE):
    def f_alg(self, u, t):
        return np.array([t, -3.0 * t])


class ProblemWithoutExactSolution(LinearAscherPetzoldDAE):
    u_exact = SemiexplicitDAEProblem.u_exact


def make_state(u, problem=None):
    return RunState(u=u, problem=problem or LinearAscherPetzoldDAE(), t=T, dt=DT)


def test_algebraic_constraint_is_max_norm_evaluated_at_end_of_step():
    prob = StubProblem()
    state = make_state(prob.u_exact(T + DT), problem=prob)

    assert algebraic_constraint.func(state) == pytest.approx(1.8)


def test_algebraic_constraints_is_close_to_zero_for_exact_solution():
    prob = LinearAscherPetzoldDAE()
    state = make_state(prob.u_exact(T + DT), problem=prob)

    assert algebraic_constraint.func(state) == pytest.approx(0.0, abs=1e-14)


def test_global_errors_are_zero_for_exact_solution():
    prob = LinearAscherPetzoldDAE()
    state = make_state(prob.u_exact(T + DT), problem=prob)

    assert e_global_diff.func(state) == pytest.approx(0.0, abs=1e-14)
    assert e_global_alg.func(state) == pytest.approx(0.0, abs=1e-14)


def test_global_errors_are_measured_separately_for_diff_and_alg_part():
    prob = LinearAscherPetzoldDAE()
    u = prob.u_exact(T + DT)
    u.diff.values[...] += 2e-3
    u.alg.values[...] += 5e-6

    state = make_state(u, prob)

    assert e_global_diff.func(state) == pytest.approx(2e-3, abs=1e-14)
    assert e_global_alg.func(state) == pytest.approx(5e-6, abs=1e-14)


def test_global_errors_are_evaluated_at_end_of_step():
    prob = LinearAscherPetzoldDAE()
    u_init = prob.u_exact(T)
    state = make_state(u_init, prob)

    u_end = prob.u_exact(T + DT)
    expected_diff = max(abs(u_end.diff.values - u_init.diff.values))
    expected_alg = max(abs(u_end.alg.values - u_init.alg.values))

    assert expected_diff > 1e-3 and expected_alg > 1e-3
    assert e_global_diff.func(state) == pytest.approx(expected_diff, abs=1e-14)
    assert e_global_alg.func(state) == pytest.approx(expected_alg, abs=1e-14)


def test_global_errors_are_nan_if_the_problem_has_no_exact_solution():
    u = LinearAscherPetzoldDAE().u_exact(T + DT)
    state = make_state(u, ProblemWithoutExactSolution())

    assert np.isnan(e_global_diff.func(state))
    assert np.isnan(e_global_alg.func(state))


def test_semiexplicit_dae_problem_has_the_statistics_as_default():
    defaults = SemiexplicitDAEProblem.default_statistics

    assert algebraic_constraint in defaults
    assert e_global_diff in defaults
    assert e_global_alg in defaults


def test_collector_registers_the_statistics_of_a_semiexplicit_problem():
    collector = StatsCollector(LinearAscherPetzoldDAE())

    names = [s.name for s in collector.statistics]
    for name in ("algebraic_constraint", "e_global_diff", "e_global_alg"):
        assert name in names
    assert len(set(names)) == len(names)


def test_statistics_are_logged_after_iteration_and_after_step():
    prob = LinearAscherPetzoldDAE()
    collector = StatsCollector(prob)
    u = prob.u_exact(T + DT)
    u.diff.values.flat[0] += 2e-3

    collector.collect("post_iteration", make_state(u, prob))
    collector.collect("post_step", make_state(u, prob))
    stats = collector.result()

    for name in ("algebraic_constraint", "e_global_diff", "e_global_alg"):
        assert len(stats.get(name, event="post_iteration")) == 1
        assert len(stats.get(name, event="post_step")) == 1
    assert stats.get("e_global_diff", event="post_iteration").time == pytest.approx(
        [T + DT]
    )
    assert stats.get("e_global_diff", event="post_step").value == pytest.approx([2e-3])


def test_F_is_fully_implicit_form(problem):
    u_dot, u, t = random_u(problem, 0), random_u(problem, 1), 0.3

    F = problem.F(u_dot, u, t)

    np.testing.assert_allclose(
        F.diff[...], u_dot.diff[...] - problem.f_diff(u, t)[...]
    )
    np.testing.assert_allclose(F.alg[...], problem.f_alg(u, t)[...])


def test_jac_F_matches_finite_differences(problem, eps=1e-7):
    u_dot, u, t = random_u(problem, 0), random_u(problem, 1), 0.3
    F_u_dot, F_u = problem.jac_F(u_dot, u, t)
    n = u.flat().size

    for J, wrt in ((F_u_dot, "u_dot"), (F_u, "u")):
        assert J.shape == (n, n)
        J_fd = np.empty((n, n))
        for k in range(n):
            e = np.zeros(n)
            e[k] = eps
            args_p = [u_dot.copy(), u.copy()]
            args_m = [u_dot.copy(), u.copy()]
            i = 0 if wrt == "u_dot" else 1
            add_flat(args_p[i], e)
            add_flat(args_m[i], -e)
            J_fd[:, k] = (
                problem.F(*args_p, t).flat() - problem.F(*args_m, t).flat()
            ) / (2 * eps)
        np.testing.assert_allclose(J, J_fd, rtol=1e-6, atol=1e-5)
