from daelab.impl.base.datatypes.node_list import NodeList
from daelab.impl.base.methods.imex_sdc import IMEXSDCMethod
from daelab.impl.methods.sdc_methods.constrained_sdc import ConstrainedSDCBase


class IMEXConstrainedSDC(ConstrainedSDCBase, IMEXSDCMethod):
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

    Attributes
    ----------
    QI_type : str
        Type of the preconditioner :math:`Q^I_\Delta` for the implicit part.
    QE_type : str
        Type of the preconditioner :math:`Q^E_\Delta` for the explicit part.
    QI : np.ndarray
        Lower-triangular matrix for implicit part indicated by ``QI_type``.
    QE : np.ndarray
        Lower-triangular matrix for explicit part indicated by ``QE_type``.
    """

    def __init__(
        self,
        num_nodes: int,
        quad_type: str,
        QI_type: str,
        QE_type: str,
        node_type: str = "LEGENDRE",
        node_solver=None,
        initial_guess: str = "spread",
    ):
        super().__init__(
            num_nodes=num_nodes,
            quad_type=quad_type,
            node_type=node_type,
            node_solver=node_solver,
            initial_guess=initial_guess,
        )

        self.QI_type = QI_type
        self.QE_type = QE_type

        self.QI = self.get_QDelta_implicit(QI_type=self.QI_type)
        self.QE = self.get_QDelta_explicit(QE_type=self.QE_type)

    def f_implicit(self, u, t):
        """
        Part of the differential right-hand side treated implicitly, that
        is, the stiff part ``f_diff_impl``.

        Parameters
        ----------
        u : Array or PartitionedArray
            Current numerical solution ``u``.
        t : float
            Current time.

        Returns
        -------
        Array
            Evaluated implicit part of differential right-hand side.
        """
        return self.problem.f_diff_impl(u, t)

    def f_explicit(self, u, t):
        """
        Part of the differential right-hand side treated explicitly, that
        is, the stiff part ``f_diff_expl``.

        Parameters
        ----------
        u : Array or PartitionedArray
            Current numerical solution ``u``.
        t : float
            Current time.

        Returns
        -------
        Array
            Evaluated explicit part of differential right-hand side.
        """
        return self.problem.f_diff_expl(u, t)

    def jac_f_implicit(self, u, t):
        """
        Jacobian blocks ``(dy, dz)`` of ``f_implicit``.

        Parameters
        ----------
        u : Array or PartitionedArray
            Current numerical solution ``u``.
        t : float
            Current time.

        Returns
        -------
        np.ndarray
            Evaluated Jacobian matrix of ``f_implicit``.
        """
        return self.problem.jac_f_diff_impl(u, t)

    def f_diff_at(self, j):
        """
        Evalutes the full differential right-hand side stored at node ``j``.

        Parameters
        ----------
        j : int
            Index of the value to be returned.

        Returns
        -------
        Array
            Evaluated full differential right-hand side at chosen node.
        """
        return self.f[j].diff.full_rhs

    def f_impl_at(self, j):
        """
        Evaluates the differential right-hand side treated implicitly
        stored at node ``j``.

        Parameters
        ----------
        j : int
            Index of the value to be returned.

        Returns
        -------
        Array
            Evaluated implicitly treated differential right-hand side at
            chosen node.
        """
        return self.f[j].diff.impl

    def f_expl_at(self, j):
        """
        Evaluates the differential right-hand side treated explicitly
        stored at node ``j``.

        Parameters
        ----------
        j : int
            Index of the value to be returned.

        Returns
        -------
        Array
            Evaluated explicitly treated differential right-hand side at
            chosen node.
        """
        return self.f[j].diff.expl

    def compute_defect(self, dt: float):
        """
        Computes the defect term
        ``(Q-QI) f_diff_impl + (Q-QE) f_diff_expl``.

        Parameters
        ----------
        dt : float
            Time step size.

        Returns
        -------
        defect : NodeList
            For :math:`m=1,..,M`, it returns the defect at :math:`\tau_m`.
        """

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
        """
        Updates the node values.

        Parameters
        ----------
        t : float
            Current time.
        dt : float
            Time step size of current step.
        """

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
