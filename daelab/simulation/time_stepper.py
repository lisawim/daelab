import numpy as np

from daelab.base.datatypes.array import Array
from daelab.base.datatypes.semiexplicit import SemiexplicitArray
from daelab.base.problems.dae_problem import DAEProblem
from daelab.base.methods.sdc import SDCMethod


class TimeStepper:
    def __init__(
        self, problem: DAEProblem, method: SDCMethod, maxiter: int, restol: float
    ):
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
