from daelab.impl.base.statistics.run_stats import Record, RunStats
from daelab.impl.base.statistics.statistic import (
    Statistic,
    GENERAL_DEFAULT,
    OPTIONAL,
    EVENTS,
)


class StatsCollector:
    """
    Decides which statistics are logged during a run.

    The logged statistics are, in this order, the general defaults, the
    defaults of the problem (``problem.default_statistics``) and the
    statistics selected by the user.

    Parameters
    ----------
    problem : object
        Problem of the run; may provide ``default_statistics``.
    selection : sequence of str or Statistic, optional
        Additional statistics. A string selects one of the optional
        statistics by name, a `Statistic` is used as it is.

    Raises
    ------
    TypeError
        If ``selection`` is a single string or contains something that is
        neither a string nor a `Statistic`.
    ValueError
        If a name is unknown or if a name is used more than once.
    """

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
        """
        Evaluates all statistics that are registered for ``event``.

        Each value is stored together with the step and iteration of
        ``state`` and a time: the start of the step ``state.t`` for
        ``pre_*`` events, the end of the step ``state.time`` for ``post_*``
        events.

        Parameters
        ----------
        event : str
            One of ``EVENTS``.
        state : RunState
            Current state of the run, passed to every statistic function.

        Raises
        ------
        ValueError
            If ``event`` is not a known event.
        RuntimeError
            If a statistic function fails; the original error is the cause.
        """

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
        """
        Returns the logged values.

        Returns
        -------
        RunStats
            Values of all statistics; later calls of `collect` do not change it.
        """

        return RunStats(self._records)

    @staticmethod
    def _resolve(item, already_registered):
        """
        Turns one entry of the selection into a `Statistic`.

        Parameters
        ----------
        item : str or Statistic
            A `Statistic` is returned as it is. A string selects one of the
            optional statistics by its name, see ``OPTIONAL``.
        already_registered : list of Statistic
            Statistics that are logged anyway, i.e. the general defaults and
            the defaults of the problem. Only used to give a helpful error
            message if ``item`` is the name of one of them.

        Returns
        -------
        Statistic
            The selected statistic.

        Raises
        ------
        ValueError
            If ``item`` is a string that is not the name of an optional
            statistic. The message differs if the name belongs to a statistic
            that is already logged by default.
        TypeError
            If ``item`` is neither a string nor a `Statistic`.
        """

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
