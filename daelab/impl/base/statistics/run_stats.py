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
    """

    def __init__(self, records):
        self._records = {name: list(rows) for name, rows in records.items()}

    @property
    def time(self):
        return self.t + self.dt

    def names(self):
        return list(self._records)

    def __contains__(self, name):
        return name in self._records

    def get(self, name, step=None, event=None):
        """Returns the logged values of one statistic."""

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
    """All logged values of one statistic as arrays of equal length."""

    step: np.ndarray
    iteration: np.ndarray
    time: np.ndarray
    value: np.ndarray
    event: np.ndarray

    def __len__(self):
        return len(self.value)
