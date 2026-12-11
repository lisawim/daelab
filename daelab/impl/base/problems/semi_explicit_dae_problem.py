from abc import ABC, abstractmethod
import numpy as np

from daelab.impl.base.datatypes.semiexplicit import (
    SemiexplicitArray,
    SemiexplicitIMEXArray,
)
from daelab.impl.base.problems.dae_problem import DAEProblem
from daelab.impl.base.node_solvers.node_solvers import Newton
from daelab.impl.base.statistics.statistic import statistic


def _max_abs(x):
    return np.max(np.abs(getattr(x, "values", x)))


@statistic("algebraic_constraint", when=("post_iteration", "post_step"))
def algebraic_constraint(state):
    g = state.problem.f_alg(state.u, state.time)
    return _max_abs(g)


def _exact_solution(state):
    try:
        return state.problem.u_exact(state.time)
    except NotImplementedError:
        return None


@statistic("e_global_diff", when=("post_iteration", "post_step"))
def e_global_diff(state):
    u_ex = _exact_solution(state)
    if u_ex is None:
        return np.nan
    return _max_abs(state.u.diff.values - u_ex.diff.values)


@statistic("e_global_alg", when=("post_iteration", "post_step"))
def e_global_alg(state):
    u_ex = _exact_solution(state)
    if u_ex is None:
        return np.nan
    return _max_abs(state.u.alg.values - u_ex.alg.values)


class SemiexplicitDAEProblem(DAEProblem, ABC):
    r"""
    Base class for semi-explicit DAE Problems of the form

    .. math::
        y'(t) = f(y(t), z(t), t),

    .. math::
        0 = g(y(t), z(t), t),

    for :math:`t` in a finite interval. The function :math:`f` is the right-hand
    side of the differential equations and :math:`g` is the right-hand side of
    the algebraic constraints. The functions :math:`y` and :math:`z` are the
    unknown differential and algebraic variables.

    Parameters
    ----------
    nvars_diff : tuple of integers
        Number of unknown differential variables and spatial dimensions.
    nvars_alg : tuple of integers
        Number of unknown algebraic variables and spatial dimensions.
    dtype : type
        Datatype of the solution. Default is `float`.
    diff_index : int or None
        Differentiation index of the DAE problem.
    t_span : tuple[float, float] or None
        Time interval `(t0, t_end)` on which the problem is defined.
        If `None`, no specific time interval is prescribed.
    name : str or None
        Name of the problem. If `None`, the class name is used.

    Attributes
    ----------
    init : tuple
        ``(nvars_diff, nvars_alg, dtype)`` with ``nvars_diff`` and ``nvars_alg``
        of the form ``(n_unknowns, *spatial)`` with coinciding spatial
        dimensions, and the data type of the entries.
    init_diff : tuple
        ``(nvars_diff, dtype)`` with ``nvars_diff`` of the form
        ``(n_unknowns, *spatial)`` with coinciding spatial dimensions, and the
        data type of the entries. It defines the ``init`` only for the ``diff``
        part.
    init_alg : tuple
        ``(nvars_alg, dtype)`` with ``nvars_alg`` of the form
        ``(n_unknowns, *spatial)`` with coinciding spatial dimensions, and the
        data type of the entries. It defines the ``init`` only for the ``alg``
        part.
    nvars_diff : tuple of integers
        Number of unknown differential variables and spatial dimensions.
    nvars_alg : tuple of integers
        Number of unknown algebraic variables and spatial dimensions.
    is_semiexplicit_dae : bool
        Indicates whether the problem is of semi-explicit form. Set to `True`.
    supports_imex : bool
        Indicates whether the problem provides ``f_diff_impl`` and
        ``f_diff_expl``. `False` by default.

    Notes
    -----
    The corresponding methods for the right-hand sides :math:`f` and :math:`g`
    are ``f_diff`` and ``f_alg``. Optionally, a problem provides

    - an IMEX splitting ``f_diff_impl`` and ``f_diff_expl``,
    - Jacobian blocks ``jac_f_diff``, ``jac_f_diff_impl`` and ``jac_f_alg``,
    - a ``default_node_solver`` that fits its structure.

    The implicit systems at the nodes are built by the methods and solved by
    a node solver; problems do not implement them by hand.

    Raises
    ------
    TypeError
        If `diff_index` is bool or not an integer.
    ValueError
        If `t_span` does not contain exactly two values or
        if `t_end` is not greater than `t0`.
    """

    dtype_u = SemiexplicitArray
    dtype_f = SemiexplicitArray
    default_statistics = (algebraic_constraint, e_global_diff, e_global_alg)
    supports_imex = False

    def __init__(
        self,
        nvars_diff: tuple[int, ...],
        nvars_alg: tuple[int, ...],
        dtype: type = float,
        diff_index: int | None = None,
        t_span: tuple[float, float] | None = None,
        name: str | None = None,
    ):
        """Initializes a semi-explicit DAE Problem."""
        super().__init__(
            dtype=dtype,
            diff_index=diff_index,
            t_span=t_span,
            name=name,
        )

        self.is_semiexplicit_dae = True

        if isinstance(nvars_diff, int):
            nvars_diff = (nvars_diff,)

        if isinstance(nvars_alg, int):
            nvars_alg = (nvars_alg,)

        if nvars_diff[1:] != nvars_alg[1:]:
            raise ValueError(
                "Differential and algebraic variables must have the same "
                "spatial dimensions"
            )

        self.init = (nvars_diff, nvars_alg, dtype)

        self.validate_nvars(nvars=nvars_diff)
        self.nvars_diff = nvars_diff

        self.validate_nvars(nvars=nvars_alg)
        self.nvars_alg = nvars_alg

        self.init_diff = (self.nvars_diff, self.dtype)
        self.init_alg = (self.nvars_alg, self.dtype)

    @property
    def dtype_diff(self):
        return self.dtype_u.dtype_diff

    @property
    def dtype_alg(self):
        return self.dtype_u.dtype_alg

    def default_node_solver(self):
        return Newton()

    @abstractmethod
    def f_diff(self, u, t):
        """
        Evaluate the differential equation `f(u, t)`.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variables.
        t : float
            Current time of numerical solution.

        Returns
        -------
        Array
            Evaluated right-hand side of differential equation
            at current time.

        Raises
        ------
        NotImplementedError
            If the subclasses did not implemented the method.
        """
        raise NotImplementedError("Subclasses must implement f_diff(u, t).")

    @abstractmethod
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

        Raises
        ------
        NotImplementedError
           If the subclasses did not implemented the method.
        """
        raise NotImplementedError("Subclasses must implement f_alg(u, t).")

    def jac_f_diff(self, u, t):
        raise NotImplementedError("Subclasses must implement jac_f_diff(u, t).")

    def jac_f_alg(self, u, t):
        raise NotImplementedError("Subclasses must implement jac_f_alg(u, t).")

    def f(self, u, t):
        """
        Evaluate the complete right-hand side of the problem, i.e., `f(u, t)`
        and `g(u, t)`.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variables.
        t : float
            Current time of numerical solution.

        Returns
        -------
        SemiexplicitArray
            Evaluated right-hand side of differential and algebraic equations
            at current time.
        """
        f = self.dtype_f(self.init)
        f[:] = (self.f_diff(u, t), self.f_alg(u, t))
        return f

    def F(self, u_dot, u, t):
        """
        Fully implicit form ``(y_dot - f(y, z, t), g(y, z, t))`` of the
        semi-explicit DAE.

        Parameters
        ----------
        u_dot : Array
            Derivative of the numerical solution.
        u : Array
            Numerical solution.
        t : float
            Current time of numerical solution.

        Returns
        -------
        r : SemiexplicitArray
            The evaluated semi-explicit DAE system in fully implicit form.
        """

        r = self.dtype_u(self.init)
        r[:] = (u_dot.diff - self.f_diff(u, t), self.f_alg(u, t))
        return r

    def jac_F(self, u_dot, u, t):
        """
        Matrices ``(dF/du_dot, dF/du)`` of the fully implicit form, assembled
        from the Jacobian blocks of ``f_diff`` and ``f_alg``.
        """
        fy, fz = self.jac_f_diff(u, t)
        gy, gz = self.jac_f_alg(u, t)
        n_d, n_a = fy.shape[0], gz.shape[0]
        F_u_dot = np.block(
            [
                [np.eye(n_d), np.zeros((n_d, n_a))],
                [np.zeros((n_a, n_d)), np.zeros((n_a, n_a))],
            ]
        )
        F_u = np.block([[-fy, -fz], [gy, gz]])
        return F_u_dot, F_u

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

        Raises
        ------
        NotImplementedError
            If the subclasses did not implemented the method.
        """
        raise NotImplementedError(
            "This problem does not provide an exact solution for u."
        )


class IMEXSplitting(ABC):
    r"""
    Mixin for semi-explicit DAEs with splitting
    :math:`f = f_\mathrm{impl} + f_\mathrm{expl}` of the right-hand side of the
    differential equation.
    """

    dtype_f_imex = SemiexplicitIMEXArray
    supports_imex = True

    @abstractmethod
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

        Raises
        ------
        NotImplementedError
            If the subclasses did not implemented the method.
        """
        raise NotImplementedError("Subclasses must implement f_diff_impl(u, t).")

    @abstractmethod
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

        Raises
        ------
        NotImplementedError
            If the subclasses did not implemented the method.
        """
        raise NotImplementedError("Subclasses must implement f_diff_expl(u, t).")

    def f_diff(self, u, t):
        """
        Evaluates the full right-hand side of the differential equation
        `f(u, t)` by `f_diff(u, t) = f_diff_impl(u, t) + f_diff_expl(u, t)`.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variables.
        t : float
            Current time of numerical solution.

        Returns
        -------
        Array
            Evaluated full right-hand side of differential equation
            at current time.
        """
        return self.f_diff_impl(u, t) + self.f_diff_expl(u, t)

    def f_imex(self, u, t):
        """
        Evaluate the complete right-hand side of the problem, i.e., `f(u, t)`
        and `g(u, t)`.

        Parameters
        ----------
        u : SemiexplicitArray
            Numerical solution of differential and algebraic variables.
        t : float
            Current time of numerical solution.

        Returns
        -------
        SemiexplicitIMEXArray
            Evaluated right-hand side of differential and algebraic equations
            at current time.
        """
        f = self.dtype_f_imex(self.init)
        f[:] = ((self.f_diff_impl(u, t), self.f_diff_expl(u, t)), self.f_alg(u, t))
        return f

    def jac_f_diff_impl(self, u, t):
        raise NotImplementedError("Subclasses must implement jac_f_diff_impl(u, t).")

    def jac_f_diff_expl(self, u, t):
        raise NotImplementedError("Subclasses must implement jac_f_diff_expl(u, t).")

    def jac_f_diff(self, u, t):
        fy_i, fz_i = self.jac_f_diff_impl(u, t)
        fy_e, fz_e = self.jac_f_diff_expl(u, t)
        return fy_i + fy_e, fz_i + fz_e
