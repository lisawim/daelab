import time

from daelab.impl.base.datatypes.array import Array
from daelab.impl.base.datatypes.semiexplicit import SemiexplicitArray
from daelab.impl.simulation.time_stepper import TimeStepper
from daelab.impl.base.statistics.collector import StatsCollector
from daelab.impl.base.statistics.run_state import RunState


class Simulation:
    def __init__(
        self,
        stepper: TimeStepper,
        *,
        t0: float,
        dt: float,
        t_end: float,
        u0: Array | SemiexplicitArray,
        statistics=(),
    ):
        """Initialization routine."""

        if dt <= 0.0:
            raise ValueError("dt must be a positive value.")

        if t0 >= t_end:
            raise ValueError("Nothing to do. Please provide t0, t_end with t0 < t_end.")

        prob = stepper.problem
        if not isinstance(u0, prob.dtype_u):
            raise TypeError(
                f"u0 must be of type {prob.dtype_u.__name__}, got {type(u0).__name__}."
            )

        # Early call helps to find out if statistics are wrong
        StatsCollector(prob, statistics)

        self.stepper = stepper
        self.dt = dt
        self.t0, self.t_end = t0, t_end
        self.u0 = u0.copy()
        self.statistics = tuple(statistics)

    def run(self):
        collector = StatsCollector(self.stepper.problem, self.statistics)
        state = RunState(problem=self.stepper.problem, method=self.stepper.method)

        u = self.u0.copy()
        state.t, state.dt, state.u = self.t0, 0.0, u.copy()

        start = time.perf_counter()
        collector.collect("pre_run", state)

        t, n = self.t0, 0
        while t < self.t_end:
            # Update of time step size
            last = self.t_end - t <= self.dt * (1 + 1e-8)
            dt = self.t_end - t if last else self.dt

            # Do the step
            state.step = n
            u = self.stepper.step(u, t, dt, collector, state)

            # Update current time
            t = self.t_end if last else t + dt
            n += 1

        state.elapsed = time.perf_counter() - start
        state.t, state.dt = self.t_end, 0.0
        collector.collect("post_run", state)

        u_end = u.copy()
        return u_end, collector.result()
