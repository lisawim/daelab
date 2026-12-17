import numpy as np
import pytest

from daelab.impl.base.datatypes.array import Array
from daelab.impl.base.datatypes.node_list import NodeList
from daelab.impl.base.methods.sdc import SDCMethod
from daelab.impl.base.node_solvers.node_solvers import (
    LinearDirectSolve,
    Newton,
    NodeSolver,
)
from daelab.impl.base.nodesystems.fullimplicit_node_system import (
    FullimplicitNodeSystem,
)
from daelab.impl.methods.sdc_methods.constrained_sdc import ConstrainedSDC
from daelab.impl.methods.sdc_methods.full_integrating_sdc import (
    FullIntegratingSDC,
)
from daelab.impl.problems.linear_ascher_petzold_dae import (
    LinearAscherPetzoldDAE,
)
from daelab.impl.problems.linear_manufactured_dae import LinearManufacturedDAE
from daelab.impl.problems.linear_stiff_dae import LinearStiffDAE


PROBLEMS = [LinearManufacturedDAE, LinearStiffDAE, LinearAscherPetzoldDAE]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class RecordingSolver(NodeSolver):
    """
    Records every node system it gets. Delegates to ``inner`` if given,
    otherwise returns ``U' = value`` in all components (stub).
    """

    def __init__(self, inner=None, value=5.0):
        self.inner = inner
        self.value = value
        self.calls = []

    def solve(self, system, x0):
        guess = x0.copy()
        if self.inner is not None:
            x = self.inner.solve(system, x0)
        else:
            x = x0.copy()
            x[:] = self.value
        self.calls.append(
            {
                "system": system,
                "base": system.base.copy(),
                "guess": guess,
                "result": x.copy(),
            }
        )
        return x


class LinearArrayDAE:
    r"""
    ``LinearManufacturedDAE`` in fully implicit form with ``dtype_u = Array``,

    .. math::
        F(\dot u, u, t)
        = \begin{pmatrix} \dot y + 2 y - z \\ -2 y - z \end{pmatrix}.
    """

    dtype_u = dtype_f = Array
    M = np.array([[1.0, 0.0], [0.0, 0.0]])
    A = np.array([[-2.0, 1.0], [-2.0, -1.0]])

    def __init__(self):
        self.init = ((2,), float)

    def F(self, u_dot, u, t):
        r = self.dtype_u(self.init)
        r[...] = self.M @ u_dot[...] - self.A @ u[...]
        return r

    def jac_F(self, u_dot, u, t):
        return self.M, -self.A

    def default_node_solver(self):
        return LinearDirectSolve()

    def u_exact(self, t):
        u = self.dtype_u(self.init)
        u[...] = (np.exp(-4 * t), -2 * np.exp(-4 * t))
        return u


def make_method(problem, num_nodes=3, QD_type="IE", **kwargs):
    method = FullIntegratingSDC(
        num_nodes=num_nodes, quad_type="RADAU-RIGHT", QD_type=QD_type, **kwargs
    )
    method.setup(problem=problem)
    return method


def start(method, problem, t, dt):
    method.u[0] = problem.u_exact(t)
    method.init_node_values(t, dt)
    return method, [t] + [t + dt * node for node in method.nodes]


def snapshot(node_list):
    return [node.flat().copy() for node in node_list]


def converge(method, problem, t, dt, tol, maxiter=300):
    start(method, problem, t, dt)
    for k in range(maxiter):
        before = method.u.as_flat().copy()
        method.update_node_values(t, dt, k + 1)
        if np.max(np.abs(method.u.as_flat() - before)) < tol:
            return method
    pytest.fail(f"{type(method).__name__} did not converge.")


# Index-2 problems reach a higher round-off level.
TOL = {
    LinearManufacturedDAE: 1e-14,
    LinearStiffDAE: 1e-13,
    LinearAscherPetzoldDAE: 1e-10,
}


def test_is_sdc_method_with_QD():
    method = FullIntegratingSDC(num_nodes=4, quad_type="RADAU-RIGHT", QD_type="IE")

    assert isinstance(method, SDCMethod)
    assert method.QD_type == "IE"
    assert method.QD.shape == (4, 4)


def test_fi_sdc_initial_guesses():
    assert FullIntegratingSDC.INITIAL_GUESSES == ("spread",)


def test_si_sdc_derivative_guesses():
    assert FullIntegratingSDC.DERIVATIVE_GUESSES == ("zero",)
    fi_sdc = FullIntegratingSDC(3, "RADAU-RIGHT", "IE")
    assert fi_sdc.derivative_guess == "zero"


def test_fi_sdc_default_initial_guess_is_spread():
    fi_sdc = FullIntegratingSDC(3, "RADAU-RIGHT", "IE")
    assert fi_sdc.initial_guess == "spread"


def test_fi_sdc_unknown_initial_guess_raises_value_error():
    match = "Unknown initial guess"
    with pytest.raises(ValueError, match=match):
        FullIntegratingSDC(3, "RADAU-RIGHT", "IE", initial_guess="runge_kutta")


@pytest.mark.parametrize("guess", ["impl_euler", "expl_euler"])
def test_fi_sdc_has_no_euler_guess(guess):
    with pytest.raises(ValueError, match="Unknown initial guess"):
        FullIntegratingSDC(3, "RADAU-RIGHT", "IE", initial_guess=guess)


def test_unknown_derivative_guess_raises_value_error():
    match = "Unknown derivative guess"
    with pytest.raises(ValueError, match=match):
        FullIntegratingSDC(3, "RADAU-RIGHT", "IE", derivative_guess="one")


def test_fi_sdc_initializes_derivatives_with_zero():
    t, dt = 0.0, 0.5
    problem = LinearArrayDAE()
    method = make_method(problem, 3, "IE", derivative_guess="zero")

    method, _ = start(method, problem, t, dt)

    for m in range(1, method.num_nodes + 1):
        assert np.all(method.f[m].flat() == 0.0)


def test_fi_sdc_zero_derivatives_keep_the_states():
    t, dt = 0.0, 0.5
    problem = LinearArrayDAE()
    method = make_method(problem, 3, "IE", derivative_guess="zero")

    method, _ = start(method, problem, t, dt)

    for m in range(1, method.num_nodes + 1):
        assert np.array_equal(method.u[m].flat(), method.u[0].flat())


@pytest.mark.parametrize("make", PROBLEMS + [LinearArrayDAE])
def test_setup_creates_derivative_list_of_state_type(make):
    problem = make()
    method = make_method(problem, num_nodes=3)

    assert isinstance(method.u_dot, NodeList)
    assert len(method.u_dot) == 4
    assert all(type(node) is problem.dtype_u for node in method.u_dot)


def test_init_node_values_spreads_u0_and_zeroes_derivatives(t=0.1, dt=0.5):
    problem = LinearStiffDAE()
    method = make_method(problem)

    start(method, problem, t, dt)

    for m in range(method.num_nodes + 1):
        np.testing.assert_array_equal(method.u[m].flat(), method.u[0].flat())
        assert np.all(method.u_dot[m].flat() == 0.0)


def test_node_system_has_expected_parameters():
    problem = LinearStiffDAE()
    method = make_method(problem)
    u_base = problem.u_exact(0.2)

    system = method.node_system(0.3, 0.05, u_base)

    assert isinstance(system, FullimplicitNodeSystem)
    assert system.problem is problem
    assert system.t == 0.3
    assert system.alpha == 0.05
    assert system.base is u_base


def test_sweep_uses_QD_of_sweep_k(check_sweeps_use_QD_of_sweep_k):
    check_sweeps_use_QD_of_sweep_k(
        lambda QD_type: FullIntegratingSDC(3, "RADAU-RIGHT", QD_type),
        LinearArrayDAE(),
    )


@pytest.mark.parametrize("QD_type", ["IE", "LU"])
def test_compute_defect_is_u0_plus_dt_Q_minus_QD_times_u_dot(QD_type, dt=0.5):
    problem = LinearStiffDAE()
    method = make_method(problem, num_nodes=3, QD_type=QD_type)
    start(method, problem, 0.0, dt)
    rng = np.random.default_rng(0)
    for j in range(1, 4):
        method.u_dot[j][:] = (rng.standard_normal(3), rng.standard_normal(1))
    u_dot_before = snapshot(method.u_dot)

    defect = method.compute_defect(dt)

    U = np.stack([method.u_dot[j + 1].flat() for j in range(3)])
    expected = method.u[0].flat() + dt * (method.Q - method.QD) @ U
    assert isinstance(defect, NodeList) and len(defect) == 3
    for m in range(3):
        np.testing.assert_allclose(defect[m].flat(), expected[m], atol=1e-14)
    for node, values in zip(method.u_dot, u_dot_before, strict=True):
        np.testing.assert_array_equal(node.flat(), values)


U0 = (2.0, -1.0)
U_DOT_NEW = 5.0


@pytest.mark.parametrize("QD_type", ["IE", "LU"])
def test_update_passes_expected_system_per_node(QD_type, t=0.0, dt=0.5):
    solver = RecordingSolver(value=U_DOT_NEW)
    problem = LinearManufacturedDAE()
    method = make_method(problem, 3, QD_type, node_solver=solver)
    method.u[0][:] = ((U0[0],), (U0[1],))
    for j in range(1, 4):
        method.u[j][:] = ((7.0 * j,), (0.5 * j,))
        method.u_dot[j][:] = ((3.0 * j,), (-1.0 * j,))
    u_dot_old = snapshot(method.u_dot)
    tau = [t + dt * node for node in method.nodes]

    method.update_node_values(t, dt, 1)

    Q, QD, M = method.Q, method.QD, method.num_nodes
    u0 = np.array(U0)
    assert len(solver.calls) == M, "Solver must be called once per node."
    for m, call in enumerate(solver.calls):
        system = call["system"]
        expected_base = (
            u0
            + dt * sum((Q[m, j] - QD[m, j]) * u_dot_old[j + 1] for j in range(M))
            + dt * sum(QD[m, j] * U_DOT_NEW for j in range(m))
        )
        expected_u = u0 + dt * sum(Q[m, j] * U_DOT_NEW for j in range(M))

        assert isinstance(system, FullimplicitNodeSystem)
        assert np.isclose(system.t, tau[m])
        assert np.isclose(system.alpha, dt * QD[m, m])
        np.testing.assert_allclose(
            call["base"].flat(), expected_base, rtol=0.0, atol=1e-14
        )
        np.testing.assert_array_equal(
            call["guess"].flat(),
            u_dot_old[m + 1],
            err_msg="Guess is not the old derivative at the node.",
        )

        np.testing.assert_allclose(method.u_dot[m + 1].flat(), U_DOT_NEW)
        np.testing.assert_allclose(
            method.u[m + 1].flat(), expected_u, rtol=0.0, atol=1e-14
        )
    np.testing.assert_array_equal(method.u[0].flat(), u0)


@pytest.mark.parametrize("make", PROBLEMS)
@pytest.mark.parametrize("QD_type", ["IE", "LU"])
def test_each_derivative_solves_its_node_system(make, QD_type, dt=0.01):
    problem = make()
    solver = RecordingSolver(inner=LinearDirectSolve())
    method = make_method(problem, 3, QD_type, node_solver=solver)
    start(method, problem, 0.0, dt)

    method.update_node_values(0.0, dt, 1)

    for m, call in enumerate(solver.calls):
        u_dot = method.u_dot[m + 1]
        np.testing.assert_allclose(u_dot.flat(), call["result"].flat())
        scale = max(1.0, np.max(np.abs(call["system"].jacobian(u_dot))))
        np.testing.assert_allclose(
            call["system"].residual(u_dot), 0.0, atol=1e-12 * scale
        )


@pytest.mark.parametrize("QD_type", ["IE", "LU"])
def test_solver_choice_does_not_change_the_sweep(QD_type, dt=0.01):
    problem = LinearStiffDAE()
    direct = make_method(problem, 3, QD_type, node_solver=LinearDirectSolve())
    newton = make_method(problem, 3, QD_type, node_solver=Newton(tol=1e-11))
    for method in (direct, newton):
        start(method, problem, 0.0, dt)

    for k in range(3):
        direct.update_node_values(0.0, dt, k + 1)
        newton.update_node_values(0.0, dt, k + 1)
        np.testing.assert_allclose(
            newton.u.as_flat(), direct.u.as_flat(), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            newton.u_dot.as_flat(), direct.u_dot.as_flat(), rtol=1e-9
        )


@pytest.mark.parametrize("make", PROBLEMS)
@pytest.mark.parametrize("QD_type", ["IE", "LU"])
@pytest.mark.parametrize("num_nodes", [3, 4])
def test_converges_to_same_collocation_solution_as_sdc_c(
    make, QD_type, num_nodes, t=0.0, dt=0.01
):
    problem = make()
    tol = TOL[make]
    fi = make_method(problem, num_nodes, QD_type)
    fi = converge(fi, problem, t, dt, tol)
    sdc_c = ConstrainedSDC(
        num_nodes=num_nodes, quad_type="RADAU-RIGHT", QD_type=QD_type
    )
    sdc_c.setup(problem=problem)
    sdc_c = converge(sdc_c, problem, t, dt, tol)

    np.testing.assert_allclose(
        fi.u.as_flat(), sdc_c.u.as_flat(), rtol=0.0, atol=100 * tol
    )


@pytest.mark.parametrize("QD_type", ["IE", "LU"])
def test_residual_is_large_before_and_small_after_convergence(QD_type, t=0.0, dt=0.01):
    problem = LinearManufacturedDAE()
    method = make_method(problem, 3, QD_type)
    start(method, problem, t, dt)

    method.update_node_values(t, dt, 1)
    first = method.compute_residual(dt)

    converge(method, problem, t, dt, TOL[LinearManufacturedDAE])
    last = method.compute_residual(dt)

    assert first > 1e-6, "Residual must not vanish after the first sweep."
    assert last < 1e-12


def test_compute_residual_is_max_norm_of_F_over_nodes(t=0.0, dt=0.5):
    problem = LinearStiffDAE()
    method = make_method(problem, 3, "IE")
    start(method, problem, t, dt)
    method.update_node_values(t, dt, 1)

    tau = [t + dt * node for node in method.nodes]
    norms = []
    for m in range(method.num_nodes):
        F = problem.F(method.u_dot[m + 1], method.u[m + 1], tau[m])
        norms.append(np.max(np.abs(F.flat())))

    assert np.isclose(method.compute_residual(dt), max(norms), rtol=0.0)


@pytest.mark.parametrize("QD_type", ["IE", "LU"])
def test_array_and_semiexplicit_form_give_identical_sweeps(QD_type, t=0.0, dt=0.01):
    """Same DAE, once with Array, once with SemiexplicitArray."""
    array_problem, semi_problem = LinearArrayDAE(), LinearManufacturedDAE()
    a = make_method(array_problem, 3, QD_type)
    s = make_method(semi_problem, 3, QD_type)
    start(a, array_problem, t, dt)
    start(s, semi_problem, t, dt)

    for k in range(4):
        a.update_node_values(t, dt, k + 1)
        s.update_node_values(t, dt, k + 1)
        np.testing.assert_allclose(a.u.as_flat(), s.u.as_flat(), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(
            a.u_dot.as_flat(), s.u_dot.as_flat(), rtol=1e-14, atol=1e-14
        )
