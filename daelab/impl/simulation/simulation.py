from daelab.impl.base.datatypes.array import Array
from daelab.impl.base.datatypes.semiexplicit import SemiexplicitArray
from daelab.impl.simulation.time_stepper import TimeStepper


class Simulation:
    def __init__(
        self,
        stepper: TimeStepper,
        *,
        t0: float,
        dt: float,
        t_end: float,
        u0: Array | SemiexplicitArray,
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

        self.stepper = stepper
        self.dt = dt
        self.t0, self.t_end = t0, t_end
        self.u0 = u0.copy()

    def run(self):
        u = self.u0.copy()

        t = self.t0
        while t < self.t_end:
            # Update of time step size
            last = self.t_end - t <= self.dt * (1 + 1e-8)
            dt = self.t_end - t if last else self.dt

            # Do the step
            u = self.stepper.step(u, t, dt)

            # Update current time
            t = self.t_end if last else t + dt

        u_end = u.copy()
        return u_end
