import numpy as np

from daelab.impl.base.problems.semi_explicit_dae_problem import (
    IMEXSplitting,
    SemiexplicitDAEProblem,
)


class LinearStiffDAE(IMEXSplitting, SemiexplicitDAEProblem):
    r"""
    Linear stiff DAE problem of index one of the form

    .. math::
        u_1' (t) = u_1 (t) - u_3 (t) + z (t),

    .. math::
        u_2' (t) = -10^4 u_2 (t) + (1 + 10^4) e^t,

    .. math::
        u_3' (t) = u_1 (t),

    .. math::
        0 = u_1 (t) + u_2 (t) + z(t) - e^t,

    for :math:`t \in [0.0, 1.0]` with differential variable :math:`u_1`,
    :math:`u_2` and :math:`u_3`, and algebraic variable :math:`z`. The
    exact solution is given by

    .. math::
        (u_1(t), u_2(t), u_3(t), z(t)) = (\cos(t), e^t, \sin(t), -cos(t)),

    so initial conditions are obtained by evaluating the exact solution at
    initial time. The linear system at each node is solved directly. The
    problem is taken from [1]_.

    Parameters
    ----------
    nvars_diff : tuple of integers, optional
        Number of unknown differential variables. It is set to `(3,)`.
    nvars_alg : tuple of integers, optional
        Number of unknown algebraic variables. It is set to `(1,)`.
    dtype : type, optional.
        Datatype of the values. Default is `float`.
    diff_index : int, optional
        Differentiation index of the DAE. It is given by `1`.
    t_span : tuple, optional
        Time domain where the problem lives. Default is `(0.0, 1.0)`.
        The time interval can be increased, but this also results in an
        exponentially growing solution.
    name : str, optional
        Name of the problem.
    newton_tol : float, optional
        Tolerance for Newton's method.
    newton_maxiter : int, float
        Number of maximum Newton iterations.
    stop_at_maxiter : bool, optional
        Flag to decide if simulation is stopped if maximum number of Newton
        iterations is reached.

    Attributes
    ----------
    newton_tol : float, optional
        Tolerance for Newton's method.
    newton_maxiter : int, float
        Number of maximum Newton iterations.
    stop_at_maxiter : bool, optional
        Flag to decide if simulation is stopped if maximum number of Newton
        iterations is reached.

    References
    ----------
    .. [1] S. Bu, J. Huang and M. L. Minion, Semi-implicit Krylov deferred
           correction methods for differential algebraic equations, Math.
           Comput., 2012.
    """

    def __init__(
        self,
        nvars_diff=(3,),
        nvars_alg=(1,),
        dtype=float,
        diff_index=1,
        t_span=(0.0, 1.0),
        name="Linear stiff DAE",
        newton_tol=1e-13,
        newton_maxiter=10,
        stop_at_maxiter=False,
    ):
        """Initialization routine."""
        super().__init__(
            nvars_diff=nvars_diff,
            nvars_alg=nvars_alg,
            dtype=dtype,
            diff_index=diff_index,
            t_span=t_span,
            name=name,
        )

        self.newton_tol = newton_tol
        self.newton_maxiter = newton_maxiter
        self.stop_at_maxiter = stop_at_maxiter

    def f_diff_impl(self, u, t):
        """
        Evaluate implicit part of the differential equation `f(u, t)`.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variables.
        t : float
            Current time of numerical solution.

        Returns
        -------
        Array
            Evaluated right-hand side of implicit part of differential
            equation at current time.
        """

        f_impl = self.dtype_diff(self.init_diff)
        f_impl[:] = (0.0, -1e4 * (u.diff[1] - np.exp(t)), 0.0)
        return f_impl

    def f_diff_expl(self, u, t):
        """
        Evaluate explicit part of the differential equation `f(u, t)`.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variables.
        t : float
            Current time of numerical solution.

        Returns
        -------
        Array
            Evaluated right-hand side of explicit part of differential
            equation at current time.
        """

        f_expl = self.dtype_diff(self.init_diff)
        f_expl[:] = (u.diff[0] - u.diff[2] + u.alg[0], np.exp(t), u.diff[0])
        return f_expl

    def f_alg(self, u, t):
        """
        Evaluate the algebraic equation `g(u, t)`.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variables.
        t : float
            Current time of numerical solution.

        Returns
        -------
        Array
            Evaluated right-hand side of algebraic equation
            at current time.
        """

        g = self.dtype_alg(self.init_alg)
        g[:] = u.diff[0] + u.diff[1] + u.alg[0] - np.exp(t)
        return g

    def solve_system(self, factor, u0, t, rhs):
        """
        Solves the linear implicit system by a direct solve. It solves
        ``u.diff - factor * f_diff(u, t) = rhs.diff`` together with
        ``f_alg(u, t) = 0``.

        Parameters
        ----------
        factor : float
            Local stepsize or any other factor required for quadrature.
        u0 : SemiexplicitArray
            Initial guess for `u`.
        t : float
            Current time.
        rhs : SemiexplicitArray
            Right-hand side for the implicit system.

        Returns
        -------
        SemiexplicitArray
            Solution `u` of the system.
        """

        et = np.exp(t)
        C = np.array(
            [
                [1.0 - factor, 0.0, factor, -factor],
                [0.0, 1.0 + factor * 1e4, 0.0, 0.0],
                [-factor, 0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0, 1.0],
            ]
        )
        b = np.array(
            [rhs.diff[0], rhs.diff[1] + factor * (1.0 + 1e4) * et, rhs.diff[2], et]
        )
        u = np.linalg.solve(C, b)
        solution = self.dtype_u(self.init)
        solution.diff[:] = u[:3]
        solution.alg[:] = u[3:]
        return solution

    def solve_system_imex(self, factor, u0, t, rhs):
        """
        Solves the linear implicit system by a direct solve. It solves
        ``u.diff - factor * f_diff_impl(u, t) = rhs.diff`` together with
        ``f_alg(u, t) = 0``, where the explicit part
        ``factor * f_diff_expl(u, t)`` is contained in ``rhs.diff``.

        Parameters
        ----------
        factor : float
            Local stepsize or any other factor required for quadrature.
        u0 : SemiexplicitArray
            Initial guess for `u`.
        t : float
            Current time.
        rhs : SemiexplicitArray
            Right-hand side for the implicit system.

        Returns
        -------
        SemiexplicitArray
            Solution `u` of the system.
        """

        et = np.exp(t)
        C = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0 + factor * 1e4, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0, 1.0],
            ]
        )
        b = np.array([rhs.diff[0], rhs.diff[1] + factor * 1e4 * et, rhs.diff[2], et])
        u = np.linalg.solve(C, b)
        solution = self.dtype_u(self.init)
        solution.diff[:] = u[:3]
        solution.alg[:] = u[3:]
        return solution

    def solve_system_si(self, factor, u0, t, rhs):
        """
        Solves the linear implicit system by a direct solve. It solves
        ``U.diff - factor * f_diff(rhs + factor * U, t) = 0.0`` together with
        ``f_alg(rhs + factor * U, t) = 0`` with rhs.alg[:] = 0.0.

        Parameters
        ----------
        factor : float
            Local stepsize or any other factor required for quadrature.
        u0 : SemiexplicitArray
            Initial guess for `u`.
        t : float
            Current time.
        rhs : SemiexplicitArray
            Right-hand side for the implicit system.

        Returns
        -------
        SemiexplicitArray
            Solution `u` of the system.
        """

        et = np.exp(t)
        C = np.array(
            [
                [1.0 - factor, 0.0, factor, -1.0],
                [0.0, 1.0 + factor * 1e4, 0.0, 0.0],
                [-factor, 0.0, 1.0, 0.0],
                [factor, factor, 0.0, 1.0],
            ]
        )
        b = np.array(
            [
                rhs.diff[0] - rhs.diff[2],
                -1e4 * rhs.diff[1] + (1.0 + 1e4) * et,
                rhs.diff[0],
                -rhs.diff[0] - rhs.diff[1] + et,
            ]
        )
        u = np.linalg.solve(C, b)
        solution = self.dtype_u(self.init)
        solution.diff[:] = u[:3]
        solution.alg[:] = u[3:]
        return solution

    def u_exact(self, t):
        """
        Computes the exact solution of `y` and `z` at time `t`.

        Parameters
        ----------
        t : float
            Time of the exact solution.

        Returns
        -------
        SemiexplicitArray
            Exact solution of `y` and `z` at time `t`.
        """

        u = self.dtype_u(self.init)
        u.diff[:] = (np.cos(t), np.exp(t), np.sin(t))
        u.alg[:] = -np.cos(t)
        return u
