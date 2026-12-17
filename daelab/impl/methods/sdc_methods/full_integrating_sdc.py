import numpy as np

from daelab.impl.base.datatypes.node_list import NodeList
from daelab.impl.base.methods.sdc import SDCMethod
from daelab.impl.base.nodesystems.fullimplicit_node_system import (
    FullimplicitNodeSystem,
)


class FullIntegratingSDC(SDCMethod):
    r"""
    Fully integrating SDC (FI-SDC) for DAEs of the form

    .. math::
        F(\dot u(t), u(t), t) = 0.

    The unknowns at the nodes are the derivatives :math:`\dot U_m` of all
    components. The states are obtained by integration,

    .. math::
        u_m = u_0 + \Delta t \sum_j q_{mj} \dot U_j .

    In one sweep, at node :math:`m` the system

    .. math::
        F(\dot U_m,\; u_\mathrm{base} + \alpha \dot U_m,\; \tau_m) = 0

    is solved with :math:`\alpha = \Delta t\, Q^\Delta_{mm}` and

    .. math::
        \begin{aligned}
            u_\mathrm{base} = u_0
            &+ \Delta t \sum_{j<m} Q^\Delta_{mj} \dot U^{k+1}_j \\
            &+ \Delta t \sum_j (Q_{mj} - Q^\Delta_{mj}) \dot U^{k}_j .
        \end{aligned}

    Semi-explicit problems are solved through their fully implicit form
    ``F(u_dot, u, t) = (y_dot - f(y, z, t), g(y, z, t))``.

    Parameters
    ----------
    num_nodes : int
        Number of collocation nodes.
    quad_type : str
        Quadrature type.
    QD_type : str
        Type of the :math:`Q_\Delta` matrix.
    node_type : str, optional
        Type of nodes. Default is ``"LEGENDRE"``.
    node_solver : NodeSolver or None, optional
        Solver for the node systems. If `None`, the problem's
        ``default_node_solver()`` is used.
    initial_guess : str, optional
        Type of how the provisional solution is computed to start the iterative
        SDC method. Default is ``"spread"``, i.e., the initial condition
        :math:`u0` is spread to each collocation node.
    derivative_guess : str, optional
        Type of how the provisional derivative is computed. Default is
        ``"zero"``, i.e., the derivative at every node is initialized as zero.

    Attributes
    ----------
    QD_type : str
        Type of the :math:`Q_\Delta` matrix.
    QD : np.ndarray
        The :math:`Q_\Delta` matrix.
    u_dot : NodeList
        Derivatives :math:`\dot U_m` at the nodes (index ``0`` unused).

    Notes
    -----
    - For semi-explicit DAEs, the node system is singular if
      :math:`Q^\Delta_{mm} = 0` (the algebraic equations are multiplied by
      :math:`\alpha`). Use :math:`Q_\Delta` matrices with nonzero diagonal,
      e.g. ``"IE"``, ``"LU"`` or ``"MIN-SR-S"``.
    - The sweep only uses arithmetic on whole node objects, so the same code
      works for `Array` and `SemiexplicitArray`.
    """

    DERIVATIVE_GUESSES = ("zero",)

    def __init__(
        self,
        num_nodes: int,
        quad_type: str,
        QD_type: str,
        node_type: str = "LEGENDRE",
        node_solver=None,
        initial_guess: str = "spread",
        derivative_guess: str = "zero",
    ):
        """Initialization routine."""
        super().__init__(
            num_nodes=num_nodes,
            quad_type=quad_type,
            QD_type=QD_type,
            node_type=node_type,
            node_solver=node_solver,
            initial_guess=initial_guess,
        )

        if derivative_guess not in self.DERIVATIVE_GUESSES:
            raise ValueError(
                f"Unknown derivative guess {derivative_guess!r}; "
                f"choose one of {self.DERIVATIVE_GUESSES}."
            )
        self.derivative_guess = derivative_guess

        self.QD_type = QD_type
        self.QD = self.get_QDelta(QD_type=self.QD_type)

        self.u_dot = None
        self._tau = None

    def setup_node_data(self):
        """Instantiates the node lists, including the derivatives."""
        super().setup_node_data()
        prob = self.problem
        self.u_dot = NodeList(prob.dtype_u, prob.init, self.num_nodes)

    def init_node_values(self, t: float, dt: float):
        """
        Spreads ``u[0]`` to all nodes and sets the derivatives to zero.

        Parameters
        ----------
        t : float
            Initial time of the step.
        dt : float
            Time step size of the step.
        """

        self._tau = [t + dt * node for node in self.nodes]

        for m in range(1, self.num_nodes + 1):
            self.u[m] = self.u[0]
        for m in range(self.num_nodes + 1):
            self.u_dot[m] = 0.0

    def node_system(self, t, alpha, u_base):
        """
        System ``F(U', u_base + alpha U', t) = 0`` in the unknown ``U'``.

        Parameters
        ----------
        t : float
            Time at the node.
        alpha : float
            ``dt * QD[m, m]``.
        u_base : dtype_u
            Known part of the state.

        Returns
        -------
        FullimplicitNodeSystem
            The system in the unknown ``U'``.
        """
        return FullimplicitNodeSystem(self.problem, t, u_base, alpha)

    def compute_defect(self, dt: float):
        """
        Computes ``u_0 + dt * (Q - QD) U'`` with the current derivatives.

        Returns
        -------
        NodeList
            Entry ``m`` holds the value for node ``m`` (``num_nodes`` entries).
        """
        prob = self.problem
        M = self.num_nodes

        defect = NodeList(prob.dtype_u, prob.init, M - 1)
        for m in range(M):
            value = self.u[0].copy()
            for j in range(M):
                c = dt * (self.Q[m, j] - self.QD[m, j])
                value = value + c * self.u_dot[j + 1]
            defect[m] = value

        return defect

    def update_node_values(self, t: float, dt: float, k: int):
        """
        Updates the derivatives and the states at all nodes.

        Parameters
        ----------
        t : float
            Current time.
        dt : float
            Time step size of current step.
        """
        M = self.num_nodes
        self._tau = [t + dt * node for node in self.nodes]

        self.update_variable_QDelta_coefficients(k=k)

        # u_0 + dt * (Q - QD) U'^k, before any derivative is updated
        u_bases = self.compute_defect(dt)

        for m in range(M):
            u_base = u_bases[m].copy()
            for j in range(m):
                u_base = u_base + dt * self.QD[m, j] * self.u_dot[j + 1]

            system = self.node_system(self._tau[m], dt * self.QD[m, m], u_base)
            self.u_dot[m + 1] = self.node_solver.solve(system, self.u_dot[m + 1])

        # u_m = u_0 + dt * sum_j Q[m, j] U'_j
        for m in range(M):
            u = self.u[0].copy()
            for j in range(M):
                u = u + dt * self.Q[m, j] * self.u_dot[j + 1]
            self.u[m + 1] = u

    def compute_residual(self, dt):
        r"""
        Computes the maximum norm of the residual of the
        collocation problem that is of the form

        ..math::
            r^k_m = F(U_m', u_m, tau_m)

        for :math:`m=1,..,M`.

        Parameters
        ----------
        dt : float
            Time step size of the step.

        Returns
        -------
        float
            The residual of the collocation problem.
        """
        prob = self.problem
        res_norm = []
        for m, tau in enumerate(self._tau):
            r = prob.F(self.u_dot[m + 1], self.u[m + 1], tau).flat()
            res_norm.append(np.max(np.abs(r)))
        return max(res_norm)
