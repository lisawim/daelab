from dataclasses import dataclass, field
from typing import Any, Callable


SCOPES = ("iteration", "step", "run")
EVENTS = tuple(f"{p}_{sc}" for p in ("pre", "post") for sc in SCOPES)


@dataclass(frozen=True)
class Statistic:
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
