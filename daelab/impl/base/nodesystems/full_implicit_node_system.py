class FullyImplicitNodeSystem:
    r"""
    Implicit system at one collocation node for DAEs
    :math:`F(u', u, t) = 0`, solved for the derivative :math:`U'`:

    .. math::
        F(U', b + \alpha U', t) = 0, \qquad
        J = \partial_{u'} F + \alpha\, \partial_u F.

    Parameters
    ----------
    problem : DAEProblem
        Provides ``F(du, u, t)`` and, optionally, ``jac_F(du, u, t)``.
    t : float
        Time at the node.
    base : dtype_u
        Known part :math:`b` of the state.
    alpha : float
        ``dt * QD[m, m]``.
    """

    def __init__(self, problem, t, base, alpha):
        self.problem = problem
        self.t = t
        self.base = base
        self.alpha = alpha

    def state(self, u_dot):
        """State ``u = b + alpha du`` (new object)."""
        return self.base + self.alpha * u_dot

    def residual(self, u_dot):
        """Flat residual ``F(du, b + alpha du, t)``."""
        return self.problem.F(u_dot, self.state(u_dot), self.t).flat()

    def jacobian(self, u_dot):
        """``dF/du' + alpha dF/du``, or `None` without Jacobians."""
        try:
            F_u_dot, F_u = self.problem.jac_F(u_dot, self.state(u_dot), self.t)
        except NotImplementedError:
            return None
        return F_u_dot + self.alpha * F_u
