import numpy as np
import pytest

from daelab.impl.base.methods.imex_sdc import IMEXSDCMethod
from daelab.impl.base.problems.semi_explicit_dae_problem import (
    IMEXSplitting,
    SemiexplicitDAEProblem,
)
from daelab.impl.problems.linear_manufactured_dae import LinearManufacturedDAE
from daelab.impl.problems.linear_stiff_dae import LinearStiffDAE


class SplitProblem(IMEXSplitting, SemiexplicitDAEProblem):
    def __init__(self, nvars_diff=(2,), nvars_alg=(1,)):
        super().__init__(nvars_diff=nvars_diff, nvars_alg=nvars_alg)

    def f_diff_impl(self, u, t):
        f_impl = self.dtype_f_imex(self.init_diff)
        f_impl[:] = (2 * u.diff[0], 1 + u.diff[1])
        return f_impl

    def f_diff_expl(self, u, t):
        f_expl = self.dtype_f_imex(self.init_diff)
        f_expl[:] = (u.diff[0] - 4 * u.alg[0], u.diff[1])
        return f_expl

    def f_alg(self, u, t):
        g = self.dtype_alg(self.init_alg)
        g[:] = u.diff[1] + u.alg[0]
        return g


def imex(
    num_nodes=3,
    quad_type="RADAU-RIGHT",
    QD_type="IE",
    QE_type="EE",
    node_type="LEGENDRE",
    **kwargs,
):
    return IMEXSDCMethod(
        num_nodes=num_nodes,
        quad_type=quad_type,
        QD_type=QD_type,
        QE_type=QE_type,
        node_type=node_type,
        **kwargs,
    )


def test_attributes_are_initialized_correctly():
    num_nodes = 3
    quad_type = "RADAU-RIGHT"
    node_type = "CHEBY-1"
    imex_sdc = imex(num_nodes=num_nodes, quad_type=quad_type, node_type=node_type)

    assert imex_sdc.num_nodes == num_nodes
    assert imex_sdc.quad_type == quad_type
    assert imex_sdc.node_type == node_type
    assert imex_sdc.u is None
    assert imex_sdc.f is None


def test_bind_should_return_independent_copies_if_supports_imex_is_True():
    method = imex()
    prob_a = LinearStiffDAE()
    prob_b = SplitProblem()

    assert prob_a.supports_imex and prob_b.supports_imex

    bound_a = method.bind(problem=prob_a)
    bound_b = method.bind(problem=prob_b)

    assert bound_a is not bound_b


def test_bind_should_raise_type_error_if_problem_does_not_support_imex():
    method = imex()
    prob = LinearManufacturedDAE()

    assert not prob.supports_imex

    match = "requires an IMEX splitting"
    with pytest.raises(TypeError, match=match):
        method.bind(problem=prob)


def test_dtype_f_is_imex_type_of_problem():
    method = imex()
    prob = LinearStiffDAE()

    imex_sdc = method.bind(problem=prob)

    assert imex_sdc.dtype_f is prob.dtype_f_imex


def test_eval_f_returns_split_rhs():
    method = imex()
    prob = LinearStiffDAE()

    imex_sdc = method.bind(problem=prob)

    t = 0.3
    u = prob.u_exact(t)

    f = imex_sdc.eval_f(u, t)

    assert np.allclose(f.diff.impl[:], prob.f_diff_impl(u, t), rtol=0.0, atol=1e-14)
    assert np.allclose(f.diff.expl[:], prob.f_diff_expl(u, t), rtol=0.0, atol=1e-14)
    assert np.allclose(f.alg[:], prob.f_alg(u, t), rtol=0.0, atol=1e-14)


def test_init_node_values_stores_imex_rhs():
    method = imex()
    prob = LinearStiffDAE()

    imex_sdc = method.bind(problem=prob)

    t, dt = 0.3, 0.05
    u0 = prob.u_exact(t)

    imex_sdc.u[0] = u0.copy()
    imex_sdc.init_node_values(t, dt)

    assert all(type(f) is prob.dtype_f_imex for f in imex_sdc.f)
