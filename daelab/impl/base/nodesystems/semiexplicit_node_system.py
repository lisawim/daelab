import numpy as np


class SemiexplicitNodeSystem:
    r"""
    Implicit system at one collocation node for semi-explicit DAEs

    .. math::
        y' = f(y, z, t), \qquad 0 = g(y, z, t).

    The system is solved for the unknowns :math:`x = (x_d, x_a)`. The state
    :math:`u = (y, z)` at which :math:`f` and :math:`g` are evaluated is
    obtained from the unknowns by the affine map

    .. math::
        u(x) = b + (s_d\, x_d,\; s_a\, x_a),

    and the system reads

    .. math::
        x_d - r - c\, f(u(x), t) = 0, \qquad g(u(x), t) = 0.

    With :math:`\alpha = \Delta t\, Q^\Delta_{mm}`, the methods use

    ==========  ========  ==========  ========  ===  ===  ===========
    Method      x         b           s_d, s_a  r    c    f
    ==========  ========  ==========  ========  ===  ===  ===========
    SDC-C       (Y, Z)    0           1, 1      y_b  a    f_diff
    IMEX-SDC-C  (Y, Z)    0           1, 1      y_b  a    f_diff_impl
    SI-SDC      (Y', Z)   (y_b, 0)    a, 1      0    1    f_diff
    FI-SDC      (Y', Z')  (y_b, z_b)  a, a      0    1    f_diff
    ==========  ========  ==========  ========  ===  ===  ===========

    with ``a = dt * QD[m, m]`` (``QI[m, m]`` for IMEX) and the known parts
    ``y_b``, ``z_b`` of the state at node ``m``.

    The system only evaluates the residual and its Jacobian; how it is solved
    is decided by a node solver (see ``daelab.impl.base.solvers``).

    Parameters
    ----------
    problem : SemiexplicitDAEProblem
        Problem providing ``f_alg`` (:math:`g`) and, optionally, ``jac_f_alg``.
    t : float
        Time at the node.
    f_diff : callable
        Implicitly treated part of ``f``, called as ``f_diff(u, t)``.
    jac_f_diff : callable or None, optional
        Jacobian blocks ``(df_diff/dy, df_diff/dz)``, called as
        ``jac_f_diff(u, t)``. May raise ``NotImplementedError``.
    rhs : SemiexplicitArray or None, optional
        Known right-hand side :math:`r`; only ``rhs.diff`` is used. ``None``
        means zero.
    c : float, optional
        Factor in front of ``f_diff``. Default is ``1``.
    base : SemiexplicitArray or None, optional
        Offset :math:`b` of the affine map. ``None`` means zero.
    s_diff, s_alg : float, optional
        Scaling of the differential and algebraic unknowns. Default is ``1``.
    """

    def __init__(
        self,
        problem,
        t,
        f_diff,
        jac_f_diff=None,
        *,
        rhs=None,
        c=1.0,
        base=None,
        s_diff=1.0,
        s_alg=1.0,
    ):
        self.problem = problem
        self.t = t
        self.f_diff = f_diff
        self.jac_f_diff = jac_f_diff
        self.rhs = rhs
        self.c = c
        self.base = base
        self.s_diff = s_diff
        self.s_alg = s_alg

    def state(self, x):
        """
        Computes the state ``u(x) = b + (s_d x_d, s_a x_a)``.

        Parameters
        ----------
        x : SemiexplicitArray
            Unknowns of the system.

        Returns
        -------
        SemiexplicitArray
            New object holding the state; ``x`` is not modified.
        """

        if self.base is None and self.s_diff == 1.0 and self.s_alg == 1.0:
            return x

        u = x.copy()
        u.diff[...] = self.s_diff * x.diff[...]
        u.alg[...] = self.s_alg * x.alg[...]

        if self.base is not None:
            u.diff[...] += self.base.diff[...]
            u.alg[...] += self.base.alg[...]

        return u

    def residual(self, x):
        """
        Evaluates the residual of the system.

        Parameters
        ----------
        x : SemiexplicitArray
            Current approximation of the unknowns.

        Returns
        -------
        np.ndarray
            Flat residual ``[x_d - r - c f(u(x), t), g(u(x), t)]``.
        """

        u = self.state(x)
        r_diff = x.diff - self.c * self.f_diff(u, self.t)
        if self.rhs is not None:
            r_diff = r_diff - self.rhs.diff

        r_alg = self.problem.f_alg(u, self.t)
        return np.concatenate([r_diff.flat(), r_alg.flat()])

    def jacobian(self, x):
        r"""
        Jacobian of the residual with respect to the flattened unknowns,

        .. math::
            J = \begin{pmatrix}
                    I - c\, s_d\, \partial_y f & -c\, s_a\, \partial_z f \\
                    s_d\, \partial_y g & s_a\, \partial_z g
                \end{pmatrix}.

        Parameters
        ----------
        x : SemiexplicitArray
            Point at which the Jacobian is evaluated.

        Returns
        -------
        np.ndarray or None
            The Jacobian, or ``None`` if the problem does not provide the
            Jacobian blocks. Solvers then fall back to finite differences.
        """

        if self.jac_f_diff is None:
            return None

        u = self.state(x)
        try:
            fy, fz = self.jac_f_diff(u, self.t)
            gy, gz = self.problem.jac_f_alg(u, self.t)
        except NotImplementedError:
            return None

        c, s_d, s_a = self.c, self.s_diff, self.s_alg
        Id = np.eye(fy.shape[0])
        return np.block(
            [
                [Id - c * s_d * fy, -c * s_a * fz],
                [s_d * gy, s_a * gz],
            ],
        )
