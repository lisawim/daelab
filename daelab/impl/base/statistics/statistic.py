from dataclasses import dataclass, field
from typing import Any, Callable


SCOPES = ("iteration", "step", "run")
EVENTS = tuple(f"{p}_{sc}" for p in ("pre", "post") for sc in SCOPES)


@dataclass(frozen=True)
class Statistic:
    """
    A named quantity that is evaluated at one or more events of a run.

    Parameters
    ----------
    name : str
        Key under which the values are stored.
    when : str or tuple of str
        Event(s) at which ``func`` is called, see ``EVENTS``.
    func : callable
        Called as ``func(state)`` with a `RunState`; returns the value.

    Raises
    ------
    ValueError
        If ``when`` is empty or contains an unknown event.
    """

    name: str
    when: str | tuple[str, ...]
    func: Callable[[Any], Any]
    events: tuple[str, ...] = field(init=False, repr=False)

    def __post_init__(self):
        events = (self.when,) if isinstance(self.when, str) else tuple(self.when)
        if not events:
            raise ValueError("'when' must contain at least one event.")

        for event in events:
            if event not in EVENTS:
                raise ValueError(f"Unknown event {event!r}. Choose from {EVENTS}.")

        object.__setattr__(self, "events", events)


def statistic(name, when="post_step"):
    """Decorator: turns ``func(state)`` into a `Statistic`."""

    def wrap(func):
        return Statistic(name, when, func)

    return wrap


GENERAL_DEFAULT = (
    Statistic("residual", "post_iteration", lambda state: state.residual),
    Statistic("niter", "post_step", lambda state: state.iteration),
    Statistic("converged", "post_step", lambda state: state.converged),
    Statistic("runtime", "post_run", lambda state: state.elapsed),
)

OPTIONAL = {
    "u": Statistic("u", "post_step", lambda state: state.u.copy()),
}
