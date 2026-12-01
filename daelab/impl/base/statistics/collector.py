from daelab.impl.base.statistics.run_stats import Record, RunStats
from daelab.impl.base.statistics.statistic import (
    Statistic,
    GENERAL_DEFAULT,
    OPTIONAL,
    EVENTS,
)


class StatsCollector:
    """Decides which statistics are logged during a run."""

    def __init__(self, problem, selection=()):
        if isinstance(selection, str):
            raise TypeError(
                "selection must be a sequence of names or Statistic objects, "
                f"not the single string {selection!r}."
            )

        statistics = list(GENERAL_DEFAULT)
        statistics += list(getattr(problem, "default_statistics", ()))
        statistics += [self._resolve(item, statistics) for item in selection]

        names = [s.name for s in statistics]
        for name in names:
            if names.count(name) > 1:
                raise ValueError(f"Statistic {name!r} is registered more than once.")

        self.statistics = tuple(statistics)

        self._records = {name: [] for name in names}

    def collect(self, event, state):
        """Evaluates all statistics that are registered for ``event``."""

        if event not in EVENTS:
            raise ValueError(f"Unknown event {event!r}. Choose from {EVENTS}.")

        time = state.t if event.startswith("pre") else state.time
        for stat in self.statistics:
            if event not in stat.events:
                continue
            try:
                value = stat.func(state)
            except Exception as error:
                raise RuntimeError(
                    f"Statistic {stat.name!r} failed at {event!r} "
                    f"(step {state.step}, iteration {state.iteration}): {error}"
                ) from error
            self._records[stat.name].append(
                Record(state.step, state.iteration, time, value, event)
            )

    def result(self):
        """Returns the logged values."""

        return RunStats(self._records)

    @staticmethod
    def _resolve(item, already_registered):
        if isinstance(item, Statistic):
            return item
        if isinstance(item, str):
            if item in OPTIONAL:
                return OPTIONAL[item]
            if any(s.name == item for s in already_registered):
                raise ValueError(f"Statistic {item!r} is already logged by default.")
            raise ValueError(
                f"Unknown statistic {item!r}. Optional statistics: {sorted(OPTIONAL)}."
            )
        raise TypeError(
            f"Expected a name or a Statistic object, got {type(item).__name__}."
        )
