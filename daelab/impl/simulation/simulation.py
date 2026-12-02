from daelab.impl.base.datatypes.array import Array
from daelab.impl.base.datatypes.semiexplicit import SemiexplicitArray
from daelab.impl.simulation.time_stepper import TimeStepper


class Simulation:
    def __init__(
        self,
        stepper: TimeStepper,
        t0: float,
        dt: float,
        t_end: float,
        u0: Array | SemiexplicitArray,
    ):
        """Initialization routine."""

        if dt < 0.0:
            raise ValueError("dt must be a positive value.")

        if t0 >= t_end:
            raise ValueError("Nothing to do. Please provide t0, t_end with t0 < t_end.")

        if isinstance(u0, stepper.problem.dtype_u):
            raise TypeError(
                f"u0 must be of type {stepper.problem.dtype_u}, got {type(u0)}."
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
            dt = min(self.dt, self.t_end - t)

            # Do the step
            u = self.stepper.step(u, t, dt)

            # Update current time
            t += dt

        u_end = u.copy()
        return u_end
