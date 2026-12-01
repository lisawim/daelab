from daelab.impl.base.statistics.statistic import Statistic, GENERAL_DEFAULT, OPTIONAL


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
