import numpy as np

from daelab.impl.base.problems.semi_explicit_dae_problem import (
    IMEXSplitting,
    SemiexplicitDAEProblem,
)
from daelab.impl.base.node_solvers.node_solvers import LinearDirectSolve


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
    initial time. Since the problem is linear, the system at each node is
    solved directly (see ``default_node_solver``). The problem is taken
    from [1]_.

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

    def default_node_solver(self):
        """
        The problem is linear, so each node system is solved directly.

        Returns
        -------
        LinearSolve
            Direct solver using the explicit linear form of the node system.
        """

        return LinearDirectSolve()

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

    def jac_f_diff_impl(self, u, t):
        """
        Jacobian blocks ``(df_impl/dy, df_impl/dz)`` of the implicit part.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variables.
        t : float
            Current time of numerical solution.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Blocks of shape ``(3, 3)`` and ``(3, 1)``.
        """

        fy = np.zeros((3, 3))
        fy[1, 1] = -1e4
        return fy, np.zeros((3, 1))

    def jac_f_diff_expl(self, u, t):
        """
        Jacobian blocks ``(df_expl/dy, df_expl/dz)`` of the explicit part.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variables.
        t : float
            Current time of numerical solution.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Blocks of shape ``(3, 3)`` and ``(3, 1)``.
        """

        fy = np.array([[1.0, 0.0, -1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        return fy, np.array([[1.0], [0.0], [0.0]])

    def jac_f_alg(self, u, t):
        """
        Jacobian blocks ``(dg/dy, dg/dz)`` of the algebraic equation.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variables.
        t : float
            Current time of numerical solution.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Blocks of shape ``(1, 3)`` and ``(1, 1)``.
        """

        return np.array([[1.0, 1.0, 0.0]]), np.array([[1.0]])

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
