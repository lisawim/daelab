import numpy as np

from daelab.impl.base.node_solvers.node_solvers import LinearDirectSolve
from daelab.impl.base.problems.semi_explicit_dae_problem import (
    IMEXSplitting,
    SemiexplicitDAEProblem,
)


class LinearAscherPetzoldDAE(IMEXSplitting, SemiexplicitDAEProblem):
    r"""
    Linear index-2 problem of the form

    .. math::
        \begin{aligned}
            x_1'(t) ={}&
                \left(a - \frac{1}{2-t}\right) x_1(t) \\
                &+ (2-t) a z(t)
                + \frac{3-t}{2-t} e^t.
        \end{aligned}

    .. math::
        x_2' (t) = \frac{1 - a}{t - 2} x_1 (t) - x_2 (t) + (a - 1) z(t) + 2 e^t,

    .. math::
        0 = (t + 2) x_1 (t) + (t^2 - 4) x_2 (t) - (t^2 + t - 2) e^t,

    for :math:`t \in [0.0, 1.0]` with differential variables :math:`x_1`,
    :math:`x_2` and algebraic variable :math:`z`. The exact solution is given by

    .. math::
        (x_1(t), x_2(t), z(t)) = (e^t, e^t, -\frac{e^t}{2 - t}),

    so initial conditions are obtained by
    :math:`(x_1(0), x_2(0), z(0)) = (x_{1,0}, x_{2,0}, z_0)`. Since the problem
    is linear, the system at each node is solved directly (see
    ``default_node_solver``). The problem is taken from [1]_.

    Parameters
    ----------
    nvars_diff : tuple of integers, optional
        Number of unknown differential variables. It is set to `(2,)`.
    nvars_alg : tuple of integers, optional
        Number of unknown algebraic variables. It is set to `(1,)`.
    dtype : type, optional.
        Datatype of the values. Default is `float`.
    diff_index : int, optional
        Differentiation index of the DAE. It is given by `2`.
    t_span : tuple, optional
        Time domain where the problem lives. Default is `(0.0, 1.0)`.
    name : str, optional
        Name of the problem.

    Attributes
    ----------
    a : float
        Problem parameter. It is set to `10.0`.

    References
    ----------
    .. [1] U. M. Ascher and L. R. Petzold, Computer Methods for Ordinary
           Differential Equations and Differential-Algebraic Equations, SIAM,
           Philadelphia, PA, 1998.
    """

    def __init__(
        self,
        nvars_diff=(2,),
        nvars_alg=(1,),
        dtype=float,
        diff_index=2,
        t_span=(0.0, 1.0),
        name="Linear Ascher-Petzold DAE",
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

        self.a = 10.0

    def default_node_solver(self):
        """
        The problem is linear, so each node system is solved directly.

        Returns
        -------
        LinearSolve
            Direct solver using the explicit linear form of the node system.
        """

        return LinearDirectSolve()

    def f_diff(self, u, t):
        """
        Evaluate the differential equation `f(u, t)`.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variable.
        t : float
            Current time of numerical solution.

        Returns
        -------
        Array
            Evaluated right-hand side of differential equation
            at current time.
        """
        f1 = (
            (self.a - 1.0 / (2.0 - t)) * u.diff[0]
            + (2.0 - t) * self.a * u.alg[0]
            + (3.0 - t) / (2.0 - t) * np.exp(t)
        )
        f2 = (
            (1.0 - self.a) / (t - 2.0) * u.diff[0]
            - u.diff[1]
            + (self.a - 1.0) * u.alg[0]
            + 2.0 * np.exp(t)
        )
        f = self.dtype_diff(self.init_diff)
        f[:] = (f1, f2)
        return f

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
        f_impl[:] = ((2.0 - t) * self.a * u.alg[0], -u.diff[1])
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
        f1_e = (
            (self.a - 1.0 / (2.0 - t)) * u.diff[0]
            + (3.0 - t) / (2.0 - t) * np.exp(t)
        )
        f2_e = (
            (1.0 - self.a) / (t - 2.0) * u.diff[0]
            + (self.a - 1.0) * u.alg[0]
            + 2.0 * np.exp(t)
        )
        f_expl[:] = (f1_e, f2_e)
        return f_expl

    def f_alg(self, u, t):
        """
        Evaluate the algebraic equation `g(u, t)`.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variable.
        t : float
            Current time of numerical solution.

        Returns
        -------
        Array
            Evaluated right-hand side of algebraic equation
            at current time.
        """
        g_val = (
            (t + 2.0) * u.diff[0]
            + (t**2 - 4.0) * u.diff[1]
            - (t**2 + t - 2.0) * np.exp(t)
        )
        g = self.dtype_alg(self.init_alg)
        g[:] = g_val
        return g

    def dt_f_alg(self, u, t):
        """
        Partial derivative ``g_t`` of the algebraic equation.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variable.
        t : float
            Current time of numerical solution.

        Returns
        -------
        Array
            Evaluated ``g_t`` at current time.
        """
        g_t = self.dtype_alg(self.init_alg)
        g_t[:] = u.diff[0] + 2.0 * t * u.diff[1] - (t**2 + 3.0 * t - 1.0) * np.exp(t)
        return g_t

    def f_alg_hidden(self, u, t):
        """
        Evaluate the hidden algebraic equation `g_y(u, t) f(u, t)`.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variable.
        t : float
            Current time of numerical solution.

        Returns
        -------
        Array
            Evaluated right-hand side of algebraic equation
            at current time.
        """
        gy, _ = self.jac_f_alg(u, t)
        f = self.f_diff(u, t)

        g_t = self.dt_f_alg(u, t)

        g_h = gy @ f.flat() + g_t
        g = self.dtype_alg(self.init_alg)
        g[:] = g_h
        return g

    def jac_f_diff(self, u, t):
        """
        Jacobian blocks ``(df/dy, df/dz)``.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variables.
        t : float
            Current time of numerical solution.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Blocks of shape ``(2, 2)`` and ``(2, 1)``.
        """

        fy = np.array(
            [[self.a - 1.0 / (2.0 - t), 0.0], [(1.0 - self.a) / (t - 2.0), -1.0]]
        )
        fz = np.array([[(2.0 - t) * self.a], [self.a - 1.0]])
        return fy, fz

    def jac_f_diff_impl(self, u, t):
        """
        Jacobian blocks ``(df_I/dy, df_I/dz)`` of the implicit part.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variables.
        t : float
            Current time of numerical solution.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Blocks of shape ``(2, 2)`` and ``(2, 1)``.
        """

        fy = np.array([[0.0, 0.0], [0.0, -1.0]])
        fz = np.array([[(2.0 - t) * self.a], [0.0]])
        return fy, fz

    def jac_f_diff_expl(self, u, t):
        """
        Jacobian blocks ``(df_E/dy, df_E/dz)`` of the explicit part.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variables.
        t : float
            Current time of numerical solution.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Blocks of shape ``(2, 2)`` and ``(2, 1)``.
        """

        fy = np.array(
            [
                [self.a - 1.0 / (2.0 - t), 0.0],
                [(1.0 - self.a) / (t - 2.0), 0.0],
            ]
        )
        fz = np.array([[0.0], [self.a - 1.0]])
        return fy, fz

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
            Blocks of shape ``(1, 2)`` and ``(1, 1)``.
        """

        gy = np.array([[t + 2.0, t**2 - 4.0]])
        gz = np.zeros((1, 1))
        return gy, gz

    def u_exact(self, t):
        """
        Computes the exact solution of `u` at time `t`.

        Parameters
        ----------
        t : float
            Time of the exact solution.

        Returns
        -------
        SemiexplicitArray
            Exact solution of `u` at time `t`.
        """
        u = self.dtype_u(self.init)
        u.diff[:] = (np.exp(t), np.exp(t))
        u.alg[:] = -np.exp(t) / (2.0 - t)
        return u
