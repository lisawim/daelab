import numpy as np

from daelab.impl.base.nodesystems.semiexplicit_node_system import (
    SemiexplicitNodeSystem,
)
from daelab.impl.methods.sdc_methods.constrained_sdc import ConstrainedSDC


class SemiIntegratingSDC(ConstrainedSDC):
    r"""
    Semi-integrating SDC for semi-explicit DAEs.

    At each node, the unknowns of the system are the derivatives of the
    differential variable :math:`Y'_m` and the algebraic variable :math:`Z_m`
    itself. The differential states are obtained by spectral integration

    .. math::
        y_m = y_0 + \Delta t \sum_j q_{mj} Y'_j .

    At node :math:`\tau_m`, the system

    .. math::
        Y'_m - f(y_\mathrm{base} + \alpha Y'_m, Z_m, \tau_m) = 0, \qquad
        g(y_\mathrm{base} + \alpha Y'_m, Z_m, \tau_m) = 0

    is solved for :math:`(Y'_m, Z_m)`, :math:`\alpha = \Delta t Q^\Delta_{mm}`.
    The vector :math:`y_\mathrm{base}` denotes the spectral deferred correction
    formula

    .. math::
        \begin{aligned}
            y_\mathrm{base} = y_0
            &+ \Delta t \sum_{j<m} Q^\Delta_{mj} Y'^{k+1}_j \\
            &+ \Delta t \sum_j (Q_{mj} - Q^\Delta_{mj}) Y'^{k}_j .
        \end{aligned}

    Notes
    -----
    - In ``self.f[m + 1].diff[:]``, the unknowns :math:`Y'm` are stored, and
      ``self.f[m + 1].alg[:]`` is not used.
    - The array ``self.u[m + 1]`` stores :math:`(y_m, Z_m)`.
    """

    DERIVATIVES_GUESSES = ("zero", "rhs")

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

        if derivative_guess not in self.DERIVATIVES_GUESSES:
            raise ValueError(
                f"Unknown derivative guess {derivative_guess!r}; "
                f"choose one of {self.DERIVATIVES_GUESSES}."
            )
        self.derivative_guess = derivative_guess

    def init_node_rhs(self, m, t):
        if m == 0 or self.derivative_guess == "rhs":
            super().init_node_rhs(m, t)
        else:
            self.f[m][...] = 0.0

    def node_system(self, t, alpha, y_base):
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
            base=y_base,
            s_diff=alpha,
        )

    def update_node_values(self, t: float, dt: float):
        """Updates the node values."""

        prob = self.problem

        tau = [t + dt * node for node in self.nodes]

        y_bases = self.compute_defect(dt)
        for m in range(self.num_nodes):
            y_bases[m].diff[:] += self.u[0].diff[:]

        for m in range(self.num_nodes):
            y_base = y_bases[m].copy()
            for j in range(m):
                y_base.diff[:] += dt * self.QD[m, j] * self.f[j + 1].diff[:]

            u0 = prob.dtype_u(prob.init)
            u0[:] = (self.f[m + 1].diff[:], self.u[m + 1].alg[:])

            system = self.node_system(tau[m], dt * self.QD[m, m], y_base)
            u_new = self.node_solver.solve(system, u0)

            # Update of Y' and z
            self.f[m + 1].diff[:] = u_new.diff.copy()
            self.u[m + 1].alg[:] = u_new.alg.copy()

        # Update solution approximation
        integral = self.compute_integral(dt)
        for m in range(self.num_nodes):
            self.u[m + 1].diff[:] = self.u[0].diff[:] + integral[m].diff[:]

    def compute_residual(self, dt):
        """Computes the residual."""
        prob = self.problem

        res_norm = []
        for m in range(self.num_nodes):
            u, t = self.u[m + 1], self._tau[m]

            r_diff = self.f[m + 1].diff[...] - prob.f_diff(u, t)[...]
            r_alg = prob.f_alg(u, t)[...]

            res_norm.append(max(np.max(np.abs(r_diff)), np.max(np.abs(r_alg))))

        residual = max(res_norm)
        return residual
