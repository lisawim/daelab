class HalfExplicitNodeSystem:
    r"""
    Half-explicit system at node :math:`m` for semi-explicit index-2 DAEs

    .. math::
        y' = f(y, z, t), \qquad 0 = g(y, t).

    The new differential value depends explicitly on the algebraic value of
    the previous node,

    .. math::
        y_m(Z) = c + \alpha\, f(y_{m-1}, Z, \tau_{m-1}),

    and :math:`Z = z_{m-1}` is determined such that :math:`y_m` satisfies the
    constraint,

    .. math::
        g\bigl(y_m(Z), \tau_m\bigr) = 0, \qquad
        J = \alpha\, g_y\bigl(y_m(Z)\bigr)\, f_z(y_{m-1}, Z).

    The system is regular for :math:`\alpha \neq 0` since :math:`g_y f_z` is
    invertible for index-2 problems.

    Parameters
    ----------
    problem : SemiexplicitDAEProblem
        Provides ``f_diff``, ``f_alg`` and, optionally, ``jac_f_diff`` and
        ``jac_f_alg``.
    t : float
        Time :math:`\tau_m` at node ``m``.
    t_prev : float
        Time :math:`\tau_{m-1}` at the previous node.
    c : Array
        Known part :math:`c` of the differential value.
    y_prev : Array
        Differential value :math:`y_{m-1}` at the previous node.
    alpha : float
        Factor :math:`\alpha` in front of the explicit term.
    z_m : Array, optional
        Algebraic value used to fill the state at node ``m``. It does not
        enter ``g`` for index-2 problems. Default is zero.
    """

    def __init__(self, problem, t, t_prev, c, y_prev, alpha, z_m=None):
        self.problem = problem
        self.t = t
        self.t_prev = t_prev
        self.c = c
        self.y_prev = y_prev
        self.alpha = alpha
        self.z_m = z_m

    def _state(self, y, z):
        p = self.problem
        u = p.dtype_u(p.init)
        u.diff[...] = y[...]
        if z is not None:
            u.alg[...] = z[...]
        return u

    def state_prev(self, Z):
        """State ``(y_{m-1}, Z)`` at the previous node."""
        return self._state(self.y_prev, Z)

    def state(self, Z):
        """State ``(y_m(Z), z_m)`` at node ``m``."""
        f = self.problem.f_diff(self.state_prev(Z), self.t_prev)
        return self._state(self.c + self.alpha * f, self.z_m)

    def residual(self, Z):
        """Flat residual ``g(y_m(Z), t)``."""
        return self.problem.f_alg(self.state(Z), self.t).flat()

    def jacobian(self, Z):
        """``alpha * g_y(y_m(Z)) @ f_z(y_{m-1}, Z)``, or `None`."""
        try:
            _, fz = self.problem.jac_f_diff(self.state_prev(Z), self.t_prev)
            gy, _ = self.problem.jac_f_alg(self.state(Z), self.t)
        except NotImplementedError:
            return None
        return self.alpha * gy @ fz


class HiddenConstraintNodeSystem:
    r"""
    System for the algebraic value at a node from the hidden constraint of a
    semi-explicit index-2 DAE,

    .. math::
        \frac{d}{dt} g(y(t), t)
        = g_y(y)\, f(y, z, t) + g_t(y, t) = 0,

    solved for :math:`z` with :math:`y` fixed. The Jacobian is
    :math:`g_y(y)\, f_z(y, z)`, which is invertible for index-2 problems.

    Parameters
    ----------
    problem : SemiexplicitDAEProblem
        Provides ``f_diff``, ``jac_f_alg`` and ``dt_f_alg``, and optionally
        ``jac_f_diff``.
    t : float
        Time at the node.
    y : Array
        Fixed differential value at the node.
    """

    def __init__(self, problem, t, y):
        self.problem = problem
        self.t = t
        self.y = y

    def state(self, z):
        """State ``(y, z)``."""
        p = self.problem
        u = p.dtype_u(p.init)
        u.diff[...] = self.y[...]
        u.alg[...] = z[...]
        return u

    def residual(self, z):
        """Flat residual ``g_y f(y, z, t) + g_t(y, t)``."""
        u = self.state(z)
        gy, _ = self.problem.jac_f_alg(u, self.t)
        f = self.problem.f_diff(u, self.t).flat()
        g_t = self.problem.dt_f_alg(u, self.t).flat()
        return gy @ f + g_t

    def jacobian(self, z):
        """``g_y(y) @ f_z(y, z)``, or `None`."""
        u = self.state(z)
        try:
            _, fz = self.problem.jac_f_diff(u, self.t)
        except NotImplementedError:
            return None
        gy, _ = self.problem.jac_f_alg(u, self.t)
        return gy @ fz
