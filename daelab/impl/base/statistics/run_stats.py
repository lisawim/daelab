from dataclasses import dataclass
import numpy as np
from typing import Any, NamedTuple


class Record(NamedTuple):
    """One logged value together with where and when it was logged."""

    step: int
    iteration: int
    time: float
    value: Any
    event: str


@dataclass(kw_only=True)
class RunStats:
    """
    Read-only result of a run: the logged values of all statistics.

    Parameters
    ----------
    records : dict
        Maps each statistic name to a list of `Record`.
    """

    def __init__(self, records):
        """Initialization routine."""
        self._records = {name: list(rows) for name, rows in records.items()}

    def names(self):
        """
        Names of all logged statistics.

        Returns
        -------
        list
            The list containing the names of the logged statistics.
        """

        return list(self._records)

    def __contains__(self, name):
        """
        Returns the ``name`` if it is contained in ``_records``.

        Parameters
        ----------
        name : str
            Name of the statistic.

        Returns
        -------
        list
            The list containing the names of the logged statistics.
        """

        return name in self._records

    def get(self, name, step=None, event=None):
        """
        Returns the logged values of one statistic.

        Parameters
        ----------
        name : str
            Name of the statistic.
        step : int, optional
            Only values logged in this time step.
        event : str, optional
            Only values logged at this event.

        Returns
        -------
        Series
            Values with step, iteration, time and event of each entry.

        Raises
        ------
        KeyError
            If no statistic with this name was logged.
        """

        if name not in self._records:
            raise KeyError(f"Unknown statistic {name!r}. Available: {self.names()}.")
        rows = [
            r
            for r in self._records[name]
            if (step is None or r.step == step) and (event is None or r.event == event)
        ]
        return Series(
            step=np.array([r.step for r in rows], dtype=int),
            iteration=np.array([r.iteration for r in rows], dtype=int),
            time=np.array([r.time for r in rows], dtype=float),
            value=_stack([r.value for r in rows]),
            event=np.array([r.event for r in rows], dtype=str),
        )


def _stack(values):
    try:
        return np.array(values)
    except ValueError:
        out = np.empty(len(values), dtype=object)
        out[:] = values
        return out


@dataclass(frozen=True)
class Series:
    """
    All logged values of one statistic as arrays of equal length.

    Parameters
    ----------
    step, iteration : numpy.ndarray of int
        Time step and iteration at which each value was logged.
    time : numpy.ndarray of float
        Time at which each value was logged.
    value : numpy.ndarray
        The values; stacked along the first axis if they all have the same
        shape, otherwise an object array.
    event : numpy.ndarray of str
        Event at which each value was logged, e.g. ``"post_step"``.
    """

    step: np.ndarray
    iteration: np.ndarray
    time: np.ndarray
    value: np.ndarray
    event: np.ndarray

    def __len__(self):
        """
        Returns the length of the one statistic.

        Returns
        -------
        int
            Length of statistic.
        """
        return len(self.value)
