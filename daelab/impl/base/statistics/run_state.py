from dataclasses import dataclass
import numpy as np

from daelab.impl.base.datatypes.array import Array
from daelab.impl.base.datatypes.semiexplicit import SemiexplicitArray
from daelab.impl.base.problems.dae_problem import DAEProblem
from daelab.impl.base.methods.method import Method


@dataclass(kw_only=True)
class RunState:
    """
    Current state of a run, handed to every statistic function.

    The time stepper updates one instance in place while it runs.
    Statistic functions should only read from it.

    Parameters
    ----------
    problem : object, optional
        The problem that is solved.
    method : object, optional
        The (bound) method that is used.
    step : int
        Index of the current time step, starting at 0.
    t : float
        Start time of the current step.
    dt : float
        Step size of the current step.
    iteration : int
        Number of sweeps that have been done in the current step.
    residual : float
        Latest residual, ``nan`` until it has been computed.
    u : object
        Current solution (start value before, end value after the step).
    converged : bool
        Whether the iteration of the current step has converged.
    elapsed : float
        Wall-clock time of the run in seconds, set at the end of the run.
    """

    problem: DAEProblem = None
    method: Method = None
    step: int = 0
    t: float = 0.0
    dt: float = 0.0
    iteration: int = 0
    residual: float = np.nan
    u: Array | SemiexplicitArray = None
    converged: bool = False
    elapsed: float = 0.0

    @property
    def time(self):
        """
        Property: Returns end time of the step.

        Returns
        -------
        float
            End time of step.
        """
        return self.t + self.dt
