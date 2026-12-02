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
        return self.t + self.dt
