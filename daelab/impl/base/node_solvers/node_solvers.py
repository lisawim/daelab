from abc import ABC, abstractmethod
import numpy as np

from daelab.impl.base.errors.errors import NewtonError


def add_flat(x, dx):
    """
    Adds a flat vector ``dx`` in-place to ``x``.

    ``dx`` is split in the same order in which ``x.flat()`` concatenates the
    parts, so ``add_flat`` is the counterpart of ``flat``. Works for `Array`
    and (nested) `PartitionedArray` objects.

    Parameters
    ----------
    x : Array or PartitionedArray
        Object to update in-place.
    dx : np.ndarray
        Flat vector of length ``x.flat().size``.

    Returns
    -------
    int
        Number of entries of ``dx`` that were used.
    """

    parts = getattr(x, "_parts", None)
    if parts is not None:
        offset = 0
        for part in parts:
            offset += add_flat(part, dx[offset:])
        return offset

    n = x.values.size
    x[...] = x[...] + np.reshape(dx[:n], x.shape)
    return n


def fd_jacobian(system, x, r0=None, eps=1e-7):
    """
    Jacobian of ``system.residual`` at ``x`` by central finite differences.

    Parameters
    ----------
    system : node system
        Provides ``residual(x)``.
    x : SemiexplicitArray
        Point at which the Jacobian is approximated.
    r0 : np.ndarray, optional
        ``system.residual(x)``; only its size is used.
    eps : float, optional
        Step size.

    Returns
    -------
    np.ndarray
        Approximated Jacobian.
    """

    if r0 is None:
        r0 = system.residual(x)

    n = x.flat().size
    J = np.empty((r0.size, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = eps
        x_plus, x_minus = x.copy(), x.copy()
        add_flat(x_plus, e)
        add_flat(x_minus, -e)
        J[:, j] = (system.residual(x_plus) - system.residual(x_minus)) / (2 * eps)
    return J


class NodeSolver(ABC):
    """
    Strategy for solving the implicit system at one collocation node.

    A node solver only uses ``system.residual(x)`` and ``system.jacobian(x)``
    and knows neither the method nor the problem.

    Attributes
    ----------
    niter : int
        Number of iterations of the last call to ``solve``.
    """

    niter = 0

    @abstractmethod
    def solve(self, system, x0):
        """
        Solves ``system.residual(x) = 0``.

        Parameters
        ----------
        system : node system
            Implicit system at a node.
        x0 : SemiexplicitArray
            Initial guess. It is not modified.

        Returns
        -------
        SemiexplicitArray
            Solution of the system (new object).
        """


class LinearDirectSolve(NodeSolver):
    """
    Direct solver for node systems that are linear in the unknowns.

    Performs a single Newton step, which is exact for affine residuals,
    independently of the initial guess.

    Parameters
    ----------
    linear_solver : callable, optional
        Called as ``linear_solver(J, b)``. Default is ``np.linalg.solve``.
    """

    def __init__(self, linear_solver=np.linalg.solve):
        self.linear_solver = linear_solver

    def solve(self, system, x0):
        r"""
        Solves a linear node system by one direct solve.

        For a node system whose residual is affine in the unknowns, i.e.

        .. math::
            R(x) = J x - b,

        the solution is obtained by a single Newton step from the initial
        guess,

        .. math::
            x = x_0 - J^{-1} R(x_0),

        which is exact independently of :math:`x_0`. The Jacobian :math:`J` is
        provided by ``system.jacobian``.

        Parameters
        ----------
        system : SemiexplicitNodeSystem
            Implicit system at a collocation node providing ``residual(x)`` and
            ``jacobian(x)``.
        x0 : SemiexplicitArray
            Initial guess for the unknowns. It is not modified.

        Returns
        -------
        SemiexplicitArray
            Solution of the node system as a new object of the same type as
            ``x0``.

        Raises
        ------
        NotImplementedError
            If the problem provides no Jacobian blocks, i.e.,
            ``system.jacobian`` returns `None`.
        """

        J = system.jacobian(x0)
        if J is None:
            raise NotImplementedError(
                "LinearDirectSolve requires Jacobian blocks from the problem."
            )

        x = x0.copy()
        add_flat(x, self.linear_solver(J, -system.residual(x0)))
        self.niter = 1
        return x


class Newton(NodeSolver):
    """
    Newton's method for nonlinear node systems.

    Uses ``system.jacobian`` if available and finite differences otherwise.

    Parameters
    ----------
    tol : float, optional
        Tolerance for the maximum norm of the residual.
    maxiter : int, optional
        Maximum number of iterations.
    stop_at_maxiter : bool, optional
        If `True`, raise a ``RuntimeError`` when ``maxiter`` is reached
        without convergence; otherwise only warn.
    linear_solver : callable, optional
        Called as ``linear_solver(J, b)``. Default is ``np.linalg.solve``.
    """

    def __init__(
        self,
        tol=1e-12,
        maxiter=20,
        stop_at_maxiter=False,
        linear_solver=np.linalg.solve,
    ):
        self.tol = tol
        self.maxiter = maxiter
        self.stop_at_maxiter = stop_at_maxiter
        self.linear_solver = linear_solver

    def solve(self, system, x0):
        r"""
        Solves a node system with Newton's method.

        Starting from the initial guess :math:`x^{(0)} = x_0`, the iteration

        .. math::
            J\bigl(x^{(k)}\bigr)\, \Delta x^{(k)} = -R\bigl(x^{(k)}\bigr), \quad
            x^{(k+1)} = x^{(k)} + \Delta x^{(k)}

        is performed until :math:`\lVert R(x^{(k)}) \rVert_\infty <` ``tol`` or
        ``maxiter`` iterations are reached. The Jacobian is taken from
        ``system.jacobian``; if the problem provides no Jacobian blocks, it is
        approximated by central finite differences.

        Parameters
        ----------
        system : SemiexplicitNodeSystem
            Implicit system at a collocation node providing ``residual(x)`` and
            ``jacobian(x)``.
        x0 : SemiexplicitArray
            Initial guess for the unknowns. It is not modified.

        Returns
        -------
        SemiexplicitArray
            Approximate solution of the node system as a new object of the
            same type as ``x0``. If Newton does not converge and
            ``stop_at_maxiter`` is `False`, the last iterate is returned.

        Raises
        ------
        NewtonError
            If the residual does not fall below ``tol`` within ``maxiter``
            iterations and ``stop_at_maxiter`` is `True`.
        """

        x = x0.copy()
        for k in range(self.maxiter):
            r = system.residual(x)
            if np.max(np.abs(r)) < self.tol:
                self.niter = k
                return x

            J = system.jacobian(x)
            if J is None:
                J = fd_jacobian(system, x, r0=r)
            add_flat(x, self.linear_solver(J, -r))

        self.niter = self.maxiter
        r = system.residual(x)
        if np.max(np.abs(r)) < self.tol:
            return x

        msg = (
            f"Newton did not converge in {self.maxiter} iterations "
            f"(residual {np.max(np.abs(r)):.2e} > tol {self.tol:.2e})."
        )
        if self.stop_at_maxiter:
            raise NewtonError(msg)

        return x
