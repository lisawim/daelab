import numpy as np
import pytest

from qmat import QDELTA_GENERATORS


class KDependentGenerator:
    """Implicit-Euler matrix scaled with ``1 + 1 / k`` in sweep ``k``."""

    def __init__(self, qGen):
        self.nodes = qGen.genCoeffs()[0]

    @classmethod
    def isKDependent(cls):
        return True

    def getQDelta(self, k=None):
        steps = np.diff(np.concatenate([[0.0], self.nodes]))
        QD = np.tril(np.tile(steps, (len(self.nodes), 1)))
        return (1.0 + 1.0 / k) * QD


@pytest.fixture
def k_dependent_QD_type(monkeypatch):
    """Registers the k-dependent QDelta type ``"K-TEST"``."""
    monkeypatch.setitem(QDELTA_GENERATORS, "K-TEST", KDependentGenerator)
    return "K-TEST"


@pytest.fixture
def check_sweeps_use_QD_of_sweep_k(k_dependent_QD_type):
    """
    Returns a check: sweep ``k`` of a method with ``"K-TEST"`` equals sweep
    ``k`` of the same method whose ``QD`` is set to the matrix of sweep
    ``k`` by hand. ``make(QD_type)`` creates the method.
    """

    def check(make, problem, dt=0.01, num_sweeps=3):
        changing = make(k_dependent_QD_type).bind(problem)
        reference = make("IE").bind(problem)
        generator = KDependentGenerator(changing.coll)
        for method in (changing, reference):
            method.u[0] = problem.u_exact(0.0)
            method.init_node_values(0.0, dt)

        for k in range(1, num_sweeps + 1):
            reference.QD = generator.getQDelta(k=k)
            reference.update_node_values(0.0, dt, k)
            changing.update_node_values(0.0, dt, k)

            np.testing.assert_allclose(
                changing.u.as_flat(),
                reference.u.as_flat(),
                rtol=0.0,
                atol=1e-14,
            )

    return check
