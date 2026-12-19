import numpy as np
from daelab.impl.base.methods.sdc import SDCMethod
from daelab.impl.base.nodesystems.half_explicit_node_systems import (
    HalfExplicitNodeSystem,
    HiddenConstraintNodeSystem,
)


class HalfExplicitConstrainedSDC(SDCMethod):
    r"""
    Half-explicit constrained SDC for semi-explicit index-2 DAEs

    .. math::
        y' = f(y, z, t), \qquad 0 = g(y, t).

    Like half-explicit Runge-Kutta methods, the differential equation is
    integrated explicitly in :math:`y`, and the algebraic variable of the
    previous node is chosen such that the new :math:`y` satisfies the
    constraint. With the nodes :math:`\tau_0 = t < \tau_1 < \dots < \tau_M`,
    one sweep computes for :math:`m = 1, \dots, M`

    .. math::
        y_m = c_m + \alpha_m f(y_{m-1}, Z_{m-1}, \tau_{m-1}), \qquad
        g(y_m, \tau_m) = 0,

    with :math:`\alpha_m = \Delta t\, (\tau_m - \tau_{m-1})` and

    .. math::
        \begin{aligned}
            c_m = y_0
            &+ \Delta t \sum_{j=0}^{M} (\tilde Q_{mj} - Q^E_{mj}) f_j^{k} \\
            &+ \Delta t \sum_{j=0}^{m-2} Q^E_{mj} f_j^{k+1}.
        \end{aligned}

    Here :math:`\tilde Q = [0 \mid Q]` is the collocation matrix with a zero
    column for :math:`\tau_0`, and :math:`Q^E` is the explicit Euler matrix
    over the nodes. Afterwards, :math:`z_M` is obtained from the hidden
    constraint :math:`g_y f(y_M, z_M, \tau_M) + g_t(y_M, \tau_M) = 0`.

    Two variants are available (``include_t0``):

    - ``False`` (default): :math:`Q^E` has no column for :math:`\tau_0`, so
      :math:`y_1 = c_1` is explicit and the nodes :math:`m \geq 2`
      determine :math:`z_1, \dots, z_{M-1}`. The iteration has a proper
      fixed point: the collocation equations for :math:`y`, the constraint
      at :math:`\tau_2, \dots, \tau_M` and the hidden constraint at
      :math:`\tau_M`. The collocation residual tends to zero.
    - ``True``: as in half-explicit Runge-Kutta methods, the explicit step
      starts at :math:`\tau_0` with an auxiliary :math:`Z_0`, so the
      constraint holds at all nodes after each sweep. The system for the
      fixed point is then overdetermined; the collocation residual stalls
      at a small value instead of tending to zero.

    Parameters
    ----------
    num_nodes : int
        Number of collocation nodes.
    quad_type : str
        Quadrature type.
    node_type : str, optional
        Type of nodes. Default is ``"LEGENDRE"``.
    node_solver : NodeSolver or None, optional
        Solver for the node systems. If `None`, the problem's
        ``default_node_solver()`` is used.
    include_t0 : bool, optional
        Whether the explicit step starts at :math:`\tau_0` with an
        auxiliary algebraic value :math:`Z_0`. Default is `False`.

    Attributes
    ----------
    QE : np.ndarray
        Explicit Euler matrix of shape ``(M, M + 1)``; column ``0`` belongs
        to :math:`\tau_0` and is zero unless ``include_t0``.
    Q_ext : np.ndarray
        Collocation matrix :math:`[0 \mid Q]` of shape ``(M, M + 1)``.
    z0_aux : Array
        Auxiliary algebraic value :math:`Z_0` at :math:`\tau_0`, determined
        in each sweep if ``include_t0``. It differs from the consistent
        initial value ``u[0].alg``, which is not modified.

    Notes
    -----
    - The problem must be of index 2 with :math:`g` independent of
      :math:`z`, and it must provide ``dt_f_alg`` (:math:`g_t`) and
      ``jac_f_alg`` (:math:`g_y`) for the hidden constraint.
    - The differential part is treated explicitly; the method is not suited
      for stiff differential equations.
    - ``f[0]`` holds :math:`f(y_0, Z_0, \tau_0)` with the auxiliary
      :math:`Z_0` (equal to :math:`z_0` unless ``include_t0``).
    """

    def __init__(
        self,
        num_nodes: int,
        quad_type: str,
        node_type: str = "LEGENDRE",
        node_solver=None,
        include_t0: bool = False,
    ):
        """Initialization routine."""
        # The method has no implicit QDelta; it uses its own explicit
        # matrix QE below. "EE" only satisfies the SDCMethod interface,
        # QD is not used.
        super().__init__(
            num_nodes=num_nodes,
            quad_type=quad_type,
            QD_type="EE",
            node_type=node_type,
            node_solver=node_solver,
        )

        tau = np.concatenate([[0.0], self.nodes])
        M = self.num_nodes

        self.include_t0 = include_t0
        first = 0 if include_t0 else 1
        self.QE = np.zeros((M, M + 1))
        for m in range(M):
            for j in range(first, m + 1):
                self.QE[m, j] = tau[j + 1] - tau[j]

        self.Q_ext = np.zeros((M, M + 1))
        self.Q_ext[:, 1:] = self.Q

        self.z0_aux = None
        self._tau = None

    def setup(self, problem):
        """Sets the problem; it must be of index 2."""
        if problem.diff_index is not None and problem.diff_index != 2:
            raise ValueError(
                f"{type(self).__name__} requires an index-2 problem, but "
                f"{type(problem).__name__} has index {problem.diff_index}."
            )
        super().setup(problem)

    def init_node_values(self, t: float, dt: float):
        """Spreads ``u[0]`` to all nodes; ``Z_0`` starts with ``z_0``."""
        super().init_node_values(t, dt)
        self._tau = [t] + [t + dt * node for node in self.nodes]
        self.z0_aux = self.u[0].alg.copy()

    def _alg_at(self, m):
        """Algebraic value at node ``m`` (auxiliary ``Z_0`` for ``m = 0``)."""
        return self.z0_aux if m == 0 else self.u[m].alg

    def _set_alg_at(self, m, z):
        if m == 0:
            self.z0_aux[...] = z[...]
        else:
            self.u[m].alg[...] = z[...]

    def _eval_f_at(self, m):
        """Evaluates ``f`` at node ``m`` with its current algebraic value."""
        u = self.u[m].copy()
        u.alg[...] = self._alg_at(m)[...]
        self.f[m] = self.eval_f(u, self._tau[m])

    def update_node_values(self, t: float, dt: float, k: int):
        """
        One half-explicit sweep over all nodes. The sweep number ``k`` is
        not used, since the matrices do not change from sweep to sweep.
        """
        prob = self.problem
        M = self.num_nodes
        self._tau = [t] + [t + dt * node for node in self.nodes]
        tau = self._tau

        f_old = [self.f[j].diff.copy() for j in range(M + 1)]
        coeff = dt * (self.Q_ext - self.QE)

        for m in range(1, M + 1):
            row = m - 1

            c = self.u[0].diff.copy()
            for j in range(M + 1):
                c = c + coeff[row, j] * f_old[j]
            for j in range(m - 1):
                c = c + dt * self.QE[row, j] * self.f[j].diff

            if m == 1 and not self.include_t0:
                self.u[1].diff[...] = c[...]
                continue

            system = HalfExplicitNodeSystem(
                prob,
                tau[m],
                tau[m - 1],
                c,
                self.u[m - 1].diff,
                dt * self.QE[row, m - 1],
                z_m=self.u[m].alg,
            )
            Z = self.node_solver.solve(system, self._alg_at(m - 1).copy())

            self._set_alg_at(m - 1, Z)
            self._eval_f_at(m - 1)
            self.u[m].diff[...] = system.state(Z).diff[...]

        system = HiddenConstraintNodeSystem(prob, tau[M], self.u[M].diff)
        z_M = self.node_solver.solve(system, self.u[M].alg.copy())
        self.u[M].alg[...] = z_M[...]
        self._eval_f_at(M)

    def compute_residual(self, dt):
        """
        Maximum norm of the collocation residual of the differential part,
        ``u_0 - y_m + dt sum_j Q[m, j] f_j``, over all nodes.
        """
        res_norm = []
        for m in range(self.num_nodes):
            res = self.u[0].diff - self.u[m + 1].diff
            for j in range(self.num_nodes):
                res = res + dt * self.Q[m, j] * self.f[j + 1].diff
            res_norm.append(np.max(np.abs(res.flat())))
        return max(res_norm)
