from daelab.impl.base.datatypes.node_list import NodeList
from daelab.impl.base.methods.sdc import SDCMethod
from daelab.impl.base.nodesystems.semiexplicit_node_system import (
    SemiexplicitNodeSystem,
)


class ConstrainedSDCBase(SDCMethod):
    r"""
    Base class of all constrained SDC variants for semi-explicit DAEs

    .. math::
        y' = f(y, z, t), \qquad 0 = g(y, z, t),

    independent of the :math:`Q_\Delta` matrix.

    It provides the ``node_system``, especially the ``euler_system`` to compute
    the provisional solution via an Euler method, ``predict_node_value`` to
    set the computed value indicated by ``initial_guess``, ``compute_integral``,
    and ``compute_residual``. Subclasses decide which part of :math:`f`
    is treated implicitly and how it is stored, through four small hooks:

    - ``f_implicit``, ``jac_f_implicit``: implicitly treated part of
      :math:`f` and its Jacobian blocks (default: all of :math:`f`),
    - ``f_diff_at(j)``: full differential right-hand side stored at node
      ``j`` (default: ``f[j].diff``),
    - ``f_expl_at(j)``: explicitly treated part stored at node ``j``, or
      `None` (default: `None`).

    Initial guesses
    ---------------
    - ``"spread"``: ``u[0]`` is copied to all nodes.
    - ``"impl_euler"``: one (IMEX-)Euler step from node to node,
      :math:`Y_m - h_m f_I(Y_m, Z_m) = y_{m-1} + h_m f_E(u_{m-1})`,
      :math:`g(Y_m, Z_m) = 0`.
    - ``"expl_euler"``: :math:`Y_m = y_{m-1} + h_m f(u_{m-1})`, then
      :math:`Z_m` from :math:`g(Y_m, Z_m) = 0` (index-1 problems only).

    Here :math:`h_m = \tau_m - \tau_{m-1}` with :math:`\tau_0 = t`.
    """

    INITIAL_GUESSES = ("spread", "impl_euler", "expl_euler")

    def f_implicit(self, u, t):
        """
        Part of the differential right-hand side treated implicitly.

        Parameters
        ----------
        u : Array or PartitionedArray
            Current numerical solution ``u``.
        t : float
            Current time.

        Returns
        -------
        Array
            Evaluated differential right-hand side.
        """
        return self.problem.f_diff(u, t)

    def f_explicit(self, u, t):
        """
        Part of differential right-hand side treated explicitly.
        Returns `None` since no splitting is used for this method.

        Parameters
        ----------
        u : Array or PartitionedArray
            Current numerical solution ``u``.
        t : float
            Current time.

        Returns
        -------
        None
        """
        return None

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
        return self.problem.jac_f_diff(u, t)

    def f_diff_at(self, j):
        """
        Evalutes the differential right-hand side stored at node ``j``.

        Parameters
        ----------
        j : int
            Index of the value to be returned.

        Returns
        -------
        Array
            Evaluated differential right-hand side at chosen node.
        """
        return self.f[j].diff

    def f_impl_at(self, j):
        """
        Evaluates the differential right-hand side treated implicitly
        stored at node ``j``. Here, it returns the full differential
        right-hand side.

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
        return self.f_diff_at(j)

    def f_expl_at(self, j):
        """
        Evaluates the differential right-hand side treated explicitly
        stored at node ``j``. Here, it returns ``None``, since no
        IMEX splitting is used.

        Parameters
        ----------
        j : int
            Index of the value to be returned.

        Returns
        -------
        None
        """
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
        """
        System ``Y - h f(Y, Z, t) = rhs.diff``, ``g(Y, Z, t) = 0``
        that is solved by an Euler method.

        Parameters
        ----------
        t : float
            Time at the node.
        h : float
            Sub step size between nodes.
        rhs : SemiexplicitArray
            Current value ``u[m - 1]`` in ``rhs.diff``.

        Returns
        -------
        SemiexplicitNodeSystem
            The system in the unknowns ``(Y, Z)``.
        """
        return ConstrainedSDCBase.node_system(self, t, h, rhs)

    def predict_node_value(self, tau, m):
        """
        Computes the value of ``u[m]`` specified by ``initial_guess``.
        Possible choices are stored in ``INITIAL_GUESSES``. For
        ``initial_guess = "spread"``, the method from the parent class is
        called.

        Parameters
        ----------
        tau : list
            List of collocation nodes.
        m : int
            Index.

        Returns
        -------
        Array or PartitionedArray
            The value at the certain node.
        """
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
        r"""
        Computes the approximated integral ``Qf``.

        Parameters
        ----------
        dt : float
            Time step size.

        Returns
        -------
        integral : NodeList
            For :math:`m=1,..,M`, it returns the approximated integral over
            interval :math:`[t_0, \tau_m]`.
        """

        prob = self.problem

        integral = NodeList(prob.dtype_u, prob.init, self.num_nodes - 1)
        for m in range(self.num_nodes):
            for j in range(self.num_nodes):
                integral[m].diff[:] += dt * self.Q[m, j] * self.f_diff_at(j + 1)[:]

        return integral

    def compute_residual(self, dt):
        r"""
        Computes the maximum norm of the residual of the
        differential equation of the collocation problem that
        is of the form

        .. math::
            r^k_m = y_0 + \sum_{j=1}^M q_{m,j} f(y^k_j, z^k_j, \tau_j) - y^k_m

        for :math:`m=1,..,M`.

        Parameters
        ----------
        dt : float
            Time step size of the step.

        Returns
        -------
        float
            The maximum norm of the residual.
        """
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

    Attributes
    ----------
    QD_type : str
        Type of the preconditioner :math:`Q^\Delta`.
    QD : np.ndarray
        Lower-triangular matrix indicated by ``QD_type``.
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
            QD_type=QD_type,
            node_type=node_type,
            node_solver=node_solver,
            initial_guess=initial_guess,
        )

    def compute_defect(self, dt: float):
        r"""
        Computes the defect term ``(Q-QD)f``.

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

        integral = self.compute_integral(dt)

        defect = NodeList(prob.dtype_u, prob.init, self.num_nodes - 1)
        for m in range(self.num_nodes):
            defect[m].diff[:] += integral[m].diff[:]
            for j in range(self.num_nodes):
                defect[m].diff[:] -= dt * self.QD[m, j] * self.f[j + 1].diff[:]

        return defect

    def update_node_values(self, t: float, dt: float, k: int):
        """
        Updates the node values.

        Parameters
        ----------
        t : float
            Current time.
        dt : float
            Time step size of current step.
        """

        prob = self.problem

        tau = [t + dt * node for node in self.nodes]

        self.update_variable_QDelta_coefficients(k=k)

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
