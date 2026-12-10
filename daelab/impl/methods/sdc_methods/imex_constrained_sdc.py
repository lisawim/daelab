import numpy as np

from daelab.impl.base.datatypes.node_list import NodeList
from daelab.impl.base.methods.imex_sdc import IMEXSDCMethod
from daelab.impl.base.nodesystems.semiexplicit_node_system import (
    SemiexplicitNodeSystem,
)


class IMEXConstrainedSDC(IMEXSDCMethod):
    r"""
    Constrained SDC with IMEX splitting :math:`f = f_I + f_E` for semi-explicit
    DAEs.

    One sweep computes

    .. math::
            \begin{aligned}
                Y_m^{k+1} = y_0
                &+ \Delta t \sum_j \bigl( Q^I_{\Delta,mj} f_I(u_j^{k+1})
                    + Q^E_{\Delta,mj} f_E(u_j^{k+1}) \bigr) \\
                &+ \Delta t \sum_j \bigl( Q_{mj} f(u_j^k)
                    - Q^I_{\Delta,mj} f_I(u_j^k)
                    - Q^E_{\Delta,mj} f_E(u_j^k) \bigr)
            \end{aligned}

    together with :math:`g(Y_m^{k+1}, Z_m^{k+1}, \tau_m) = 0`. At each node,

    .. math::
        Y_m - \alpha\, f_I(Y_m, Z_m, \tau_m) = y_\mathrm{base}, \qquad
        0 = g(Y_m, Z_m, \tau_m)

    is solved with :math:`\alpha = \Delta t\, Q^I_{\Delta,mm}`.

    Parameters
    ----------
    num_nodes : int
        Number of collocation nodes.
    quad_type : str
        Quadrature type.
    QI_type : str
        Type of the :math:`Q^I_\Delta` matrix (implicit part).
    QE_type : str
        Type of the :math:`Q^E_\Delta` matrix (explicit part).
    node_type : str, optional
        Type of nodes. Default is ``"LEGENDRE"``.
    node_solver : NodeSolver or None, optional
        Solver for the node systems. If `None`, the problem's
        ``default_node_solver()`` is used.
    """

    def __init__(
        self,
        num_nodes: int,
        quad_type: str,
        QI_type: str,
        QE_type: str,
        node_type: str = "LEGENDRE",
        node_solver=None,
    ):
        super().__init__(
            num_nodes=num_nodes,
            quad_type=quad_type,
            node_type=node_type,
            node_solver=node_solver,
        )

        self.QI_type = QI_type
        self.QE_type = QE_type

        self.QI = self.get_QDelta_implicit(QI_type=self.QI_type)
        self.QE = self.get_QDelta_explicit(QE_type=self.QE_type)

    def f_implicit(self, u, t):
        """Part of ``f`` treated implicitly: the stiff part ``f_I``."""
        return self.problem.f_diff_impl(u, t)

    def jac_f_implicit(self, u, t):
        """Jacobian blocks of ``f_implicit``."""
        return self.problem.jac_f_diff_impl(u, t)

    def node_system(self, t, alpha, rhs):
        """
        System ``Y - alpha f_I(Y, Z, t) = rhs.diff``, ``g(Y, Z, t) = 0``.

        Parameters
        ----------
        t : float
            Time at the node.
        alpha : float
            ``dt * QI[m, m]``.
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

    def compute_defect(self, dt: float):
        """Computes the defect term using `Q-Q_delta`."""

        prob = self.problem

        defect = NodeList(prob.dtype_u, prob.init, self.num_nodes - 1)
        for m in range(self.num_nodes):
            for j in range(self.num_nodes):
                fj = self.f[j + 1].diff
                defect[m].diff[:] += (
                    dt * (self.Q[m, j] - self.QI[m, j]) * fj.impl[:]
                    + dt * (self.Q[m, j] - self.QE[m, j]) * fj.expl[:]
                )

        return defect

    def update_node_values(self, t: float, dt: float):
        """Updates the node values."""

        tau = [t + dt * node for node in self.nodes]

        defect = self.compute_defect(dt)
        for m in range(self.num_nodes):
            defect[m].diff[:] += self.u[0].diff[:]

        for m in range(self.num_nodes):
            rhs = defect[m].copy()
            for j in range(m):
                fj = self.f[j + 1].diff
                rhs.diff[:] += dt * (
                    self.QI[m, j] * fj.impl[:] + self.QE[m, j] * fj.expl[:]
                )

            system = self.node_system(tau[m], dt * self.QI[m, m], rhs)
            self.u[m + 1] = self.node_solver.solve(system, self.u[m + 1])

            self.f[m + 1] = self.eval_f(self.u[m + 1], tau[m])

    def compute_residual(self, dt):
        """Computes the residual."""
        prob = self.problem

        res_norm = []
        res = NodeList(prob.dtype_u, prob.init, self.num_nodes - 1)
        for m in range(self.num_nodes):
            res[m].diff[:] += self.u[0].diff[:] - self.u[m + 1].diff[:]
            for j in range(self.num_nodes):
                res[m].diff[:] += dt * self.Q[m, j] * self.f[j + 1].diff.full_rhs[:]

            res_norm.append(np.max(np.abs(res[m].diff[:])))

        residual = max(res_norm)
        return residual
