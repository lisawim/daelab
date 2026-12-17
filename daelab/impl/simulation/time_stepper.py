import numpy as np

from daelab.impl.base.datatypes.array import Array
from daelab.impl.base.datatypes.semiexplicit import SemiexplicitArray
from daelab.impl.base.problems.dae_problem import DAEProblem
from daelab.impl.base.methods.method import Method
from daelab.impl.base.statistics.collector import StatsCollector
from daelab.impl.base.statistics.run_state import RunState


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
        """
        Getter for the method.

        Returns
        -------
        Method
            The method instance.
        """

        return self.__method

    @property
    def problem(self):
        """
        Getter for the problem.

        Returns
        -------
        DAEProblem
            The problem instance.
        """

        return self.method.problem

    def step(
        self,
        u0: Array | SemiexplicitArray,
        t: float,
        dt: float,
        collector: StatsCollector = None,
        state: RunState | None = None,
    ):
        """
        Executes a single time step of size dt.

        Parameters
        ----------
        u0 : Array or SemiexplicitArray
            Solution at time ``t``.
        t : float
            Start time of the step.
        dt : float
            Step size.
        collector : StatsCollector, optional
            If given, ``collector.collect(event, state)`` is called at the
            events ``pre_step``, ``pre_iteration``, ``post_iteration`` and
            ``post_step``.
        state : RunState, optional
            State that is updated in place and passed to the collector. A new
            one is created if it is not given.

        Returns
        -------
        Array or SemiexplicitArray
            Solution at time ``t + dt``.
        """

        if state is None:
            state = RunState(problem=self.problem, method=self.method)

        state.t, state.dt, state.iteration = t, dt, 0
        state.residual, state.converged, state.u = np.nan, False, u0.copy()
        self._collect(collector, "pre_step", state)

        self.method.u[0] = u0.copy()
        self.method.init_node_values(t, dt)

        k, residual = 0, np.inf
        state.u = u0.copy()
        while k < self.maxiter and not residual < self.restol:
            state.iteration = k

            self._collect(collector, "pre_iteration", state)
            self.method.update_node_values(t, dt, k + 1)

            residual = self.method.compute_residual(dt)

            k += 1
            state.iteration, state.residual = k, residual
            state.u = self.method.step_update().copy()
            self._collect(collector, "post_iteration", state)

        u_step = self.method.step_update()

        state.u = u_step.copy()
        state.converged = bool(k >= self.maxiter or residual < self.restol)
        self._collect(collector, "post_step", state)

        return u_step

    @staticmethod
    def _collect(collector, event, state):
        """
        Passes the current state to the collector, if there is one.

        Parameters
        ----------
        collector : StatsCollector or None
            Collects the statistics that are registered for ``event``. If it is
            ``None``, nothing happens, so that ``step`` can be used without
            logging.
        event : str
            Event that has just been reached, e.g. ``"pre_step"`` or
            ``"post_iteration"``.
        state : RunState
            Current state of the run.
        """

        if collector is not None:
            return collector.collect(event, state)
