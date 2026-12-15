from daelab.impl.base.datatypes.node_list import NodeList
from daelab.impl.base.methods.sdc import SDCMethod
from daelab.impl.base.nodesystems.semiexplicit_node_system import (
    SemiexplicitNodeSystem,
)


class ConstrainedSDCBase(SDCMethod):
    INITIAL_GUESSES = ("spread", "impl_euler", "expl_euler")

    def f_implicit(self, u, t):
        """Part of the differential right-hand side treated implicitly."""
        return self.problem.f_diff(u, t)

    def f_explicit(self, u, t):
        """Part of ``f`` treated explicitly, or `None` (no splitting)."""
        return None

    def jac_f_implicit(self, u, t):
        """Jacobian blocks ``(dy, dz)`` of ``f_implicit``."""
        return self.problem.jac_f_diff(u, t)

    def f_diff_at(self, j):
        return self.f[j].diff

    def f_impl_at(self, j):
        return self.f_diff_at(j)
    
    def f_expl_at(self, j):
        return None

    def node_system(self, t, alpha, rhs):
        """
        System ``Y - alpha f(Y, Z, t) = rhs.diff``, ``g(Y, Z, t) = 0``.

        Parameters
        ----------
        t : float
            Time at the node.
        alpha : float
            ``dt * QD[m, m]``.
        rhs : SemiexplicitArray
            Known part ``y_base`` in ``rhs.diff``.

        Returns
        -------
        SemiexplicitNodeSystem
            The system in the unknowns ``(Y, Z)``.
        """

        return SemiexplicitNodeSystem(
            self.problem,
            t,
            self.f_implicit,
            self.jac_f_implicit,
            rhs=rhs,
            c=alpha,
        )

    def euler_system(self, t, h, rhs):
        return ConstrainedSDCBase.node_system(t, h, rhs)

    def predict_node_value(self, tau, m):
        if self.initial_guess == "spread":
            return super().predict_node_value(tau, m)

        h = tau[m] - tau[m - 1]
        rhs = self.u[m - 1].copy()
        if self.initial_guess == "impl_euler":
            f_expl = self.f_explicit(self.u[m - 1], tau[m - 1])
            if f_expl is not None:
                rhs.diff[:] += h * f_expl[:]    
            system = self.euler_system(tau[m], h, rhs)
        else:
            rhs.diff[:] += h * self.f_diff_at(m - 1)[:]
            system = self.euler_system(tau[m], 0.0, rhs)

        return self.node_solver.solve(system, self.u[m - 1])

    def compute_integral(self, dt: float):
        """Computes the defect term using `Q-Q_delta`."""

        prob = self.problem

        integral = NodeList(prob.dtype_u, prob.init, self.num_nodes - 1)
        for m in range(self.num_nodes):
            for j in range(self.num_nodes):
                integral[m].diff[:] += dt * self.Q[m, j] * self.f_diff_at(j + 1)[:]

        return integral

    def compute_residual(self, dt):
        """Computes the residual."""
        prob = self.problem

        res_norm = []
        res = NodeList(prob.dtype_u, prob.init, self.num_nodes - 1)
        for m in range(self.num_nodes):
            res[m].diff[:] += self.u[0].diff[:] - self.u[m + 1].diff[:]
            for j in range(self.num_nodes):
                res[m].diff[:] += dt * self.Q[m, j] * self.f_diff_at(j + 1)[:]

            res_norm.append(max(abs(res[m].diff[:])))

        return max(res_norm)


class ConstrainedSDC(ConstrainedSDCBase):
    r"""
    Constrained SDC for semi-explicit DAEs. At each node the system

    .. math::
        Y - \alpha f(Y, Z, \tau_m) = y_\mathrm{base}, \qquad
        0 = g(Y, Z, \tau_m)

    is solved for :math:`(Y, Z)` with :math:`\alpha = \Delta t\, Q^\Delta_{mm}`.

    Parameters
    ----------
    num_nodes : int
        Number of collocation nodes.
    quad_type : str
        Type of quadrature.
    QD_type : str
        Type of the preconditioner :math:`Q^\Delta`.
    node_type : str, optional
        Type of the collocation nodes. Default is ``"LEGENDRE"``.
    node_solver : NodeSolver or None, optional
        Solver for the node systems. If `None`, the problem's
        ``default_node_solver()`` is used.
    initial_guess : str, optional
        Type of how the provisional solution is computed to start the iterative
        SDC method. Default is ``"spread"``, i.e., the initial condition
        :math:`u0` is spread to each collocation node.
    """

    def __init__(
        self,
        num_nodes: int,
        quad_type: str,
        QD_type: str,
        node_type: str = "LEGENDRE",
        node_solver=None,
        initial_guess: str = "spread",
    ):
        """Initialization routine."""
        super().__init__(
            num_nodes=num_nodes,
            quad_type=quad_type,
            node_type=node_type,
            node_solver=node_solver,
            initial_guess=initial_guess,
        )

        self.QD_type = QD_type
        self.QD = self.get_QDelta(QD_type=self.QD_type)

    def compute_defect(self, dt: float):
        """Computes ``dt * [(Q - QI) f_impl + (Q - QE) f_expl]``."""

        prob = self.problem

        integral = self.compute_integral(dt)

        defect = NodeList(prob.dtype_u, prob.init, self.num_nodes - 1)
        for m in range(self.num_nodes):
            defect[m].diff[:] += integral[m].diff[:]
            for j in range(self.num_nodes):
                defect[m].diff[:] -= dt * self.QD[m, j] * self.f[j + 1].diff[:]

        return defect

    def update_node_values(self, t: float, dt: float):
        """Updates the node values."""

        prob = self.problem

        tau = [t + dt * node for node in self.nodes]

        defect = self.compute_defect(dt)
        for m in range(self.num_nodes):
            defect[m].diff[:] += self.u[0].diff[:]

        for m in range(self.num_nodes):
            rhs = defect[m].copy()
            for j in range(m):
                rhs.diff[:] += dt * self.QD[m, j] * self.f[j + 1].diff[:]

            system = self.node_system(tau[m], dt * self.QD[m, m], rhs)
            self.u[m + 1] = self.node_solver.solve(system, self.u[m + 1])

            self.f[m + 1] = prob.f(self.u[m + 1], tau[m])
