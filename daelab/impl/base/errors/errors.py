class DaelabErrors(Exception):
    """Base class of all errors raised by daelab."""

    pass


class ProblemError(DaelabErrors):
    """
    Error is raised if a problem could not be solved, e.g. because a solver
    fails.
    """

    pass


class NewtonError(DaelabErrors):
    """Error is raised if Newton's method failed."""

    pass
