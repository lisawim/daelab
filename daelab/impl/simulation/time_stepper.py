import numpy as np

from daelab.impl.base.datatypes.array import Array
from daelab.impl.base.datatypes.semiexplicit import SemiexplicitArray
from daelab.impl.base.problems.dae_problem import DAEProblem
from daelab.impl.base.methods.method import Method


class TimeStepper:
    """
    Time-stepping class to perform a single time step of a method.

    Using the passed parameters, the ``step``method performs a single time step
    of an (iterative) method using ``maxiter`` and ``restol`` for the iterations
    to stop, i.e. the iteration process terminates if the maximum number of
    iterations ``maxiter``is reached or the residual drops below the residual
    tolerance ``restol``.

    Parameters
    ----------
    problem : DAEProblem
        Instance of the problem to be simulated.
    method : Method
        Instance of the method for time-stepping.
    maxiter : int
        Number of maximum iterations.
    restol : float
        Set residual tolerance to stop iterating. It can also be set to
        a negative value. Then, the stepper only performs the fixed number
        of maximum iterations.

    Attributes
    ----------
    problem : DAEProblem
        The problem instance.
    method : Method
        The method instance.
    maxiter : int
        Maximum number of iterations.
    restol : float
        Residual tolerance.
    """

    def __init__(
        self, problem: DAEProblem, method: Method, maxiter: int, restol: float
    ):
        if maxiter < 0:
            raise ValueError("maxiter cannot be negative! Set a positive value.")

        self.__method = method.bind(problem)
        self.maxiter, self.restol = maxiter, restol

    @property
    def method(self):
        """Getter for the method."""
        return self.__method

    @property
    def problem(self):
        """Getter for the problem."""
        return self.method.problem

    def step(self, u0: Array | SemiexplicitArray, t: float, dt: float):
        """Executes a single time step of size dt."""

        self.method.u[0] = u0.copy()
        self.method.init_node_values(t, dt)

        k, residual = 0, np.inf
        while k < self.maxiter and not residual < self.restol:
            self.method.update_node_values(t, dt)

            residual = self.method.compute_residual(dt)

            k += 1

        u_step = self.method.step_update()
        return u_step
