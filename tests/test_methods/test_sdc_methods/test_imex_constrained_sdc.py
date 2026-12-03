import numpy as np
import pytest

from daelab.impl.base.datatypes.node_list import NodeList
from daelab.impl.base.datatypes.semiexplicit import SemiexplicitArray
from daelab.impl.base.methods.imex_sdc import IMEXSDCMethod
from daelab.impl.methods.sdc_methods.imex_constrained_sdc import IMEXConstrainedSDC
from daelab.impl.problems.linear_manufactured_dae import LinearManufacturedDAE
from daelab.impl.problems.linear_ascher_petzold_dae import LinearAscherPetzoldDAE
from tests.test_methods.test_sdc_methods.test_constrained_sdc import DummyQDeltaGenerator

from qmat import QDELTA_GENERATORS


class DummyQDeltaGenerator:
    def __init__(self, qGen):
        self.gGen = qGen

    def getQDelta(self, k: int = None):
        return np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 4.0], [0.0, 0.0, 0.0]])


def assert_unchanged(node_list, snap):
    for node, (diff, alg) in zip(node_list, snap, strict=False):
        assert np.array_equal(node.diff.values, diff)
        assert np.array_equal(node.alg.values, alg)


def make_method(problem, num_nodes, QI_type, QE_type):
    imex_sdc_c = IMEXConstrainedSDC(
        num_nodes=num_nodes,
        quad_type="RADAU-RIGHT",
        QI_type=QI_type,
        QE_type=QE_type,
    )

    imex_sdc_c.setup(problem=problem)

    return imex_sdc_c


@pytest.mark.parametrize("QI_type", ["IE", "LU", "MIN-SR-S", "MIN-SR-NS"])
@pytest.mark.parametrize("QE_type", ["EE", "PIC"])
@pytest.mark.parametrize("num_nodes", [2, 3, 4, 5])
def test_QD_attributes_are_correctly_stored(QI_type, QE_type, num_nodes):
    kwargs = {
        "num_nodes": num_nodes,
        "quad_type": "RADAU-RIGHT",
        "QI_type": QI_type,
        "QE_type": QE_type,
    }
    sdc_c = IMEXConstrainedSDC(**kwargs)

    assert sdc_c.QI_type == QI_type and sdc_c.QE_type == QE_type
    assert isinstance(sdc_c.QI, np.ndarray) and isinstance(sdc_c.QE, np.ndarray)
    assert sdc_c.QI.shape == sdc_c.QE.shape == (num_nodes, num_nodes)


def test_get_QDelta_explicit_should_raise_value_error_if_matrix_is_upper_triangular(
    monkeypatch,
):
    monkeypatch.setitem(QDELTA_GENERATORS, "TRIU", DummyQDeltaGenerator)

    err_msg_match = "Explicit QDelta matrix must be of lower-triangular form!"
    with pytest.raises(ValueError, match=err_msg_match):
        IMEXConstrainedSDC(
            num_nodes=3, quad_type="RADAU-RIGHT", QI_type="IE", QE_type="TRIU"
        )


def test_get_QDelta_implicit_should_raise_value_error_if_matrix_is_upper_triangular(
    monkeypatch,
):
    monkeypatch.setitem(QDELTA_GENERATORS, "TRIU", DummyQDeltaGenerator)

    err_msg_match = "Implicit QDelta matrix must be of lower-triangular form!"
    with pytest.raises(ValueError, match=err_msg_match):
        IMEXConstrainedSDC(
            num_nodes=3, quad_type="RADAU-RIGHT", QI_type="TRIU", QE_type="EE"
        )


def test_get_QDelta_explicit_should_raise_value_error_if_diagonal_entries_are_nonzero():
    err_msg_match = "Explicit QDelta matrix must have zero diagonal entries."
    with pytest.raises(ValueError, match=err_msg_match):
        IMEXConstrainedSDC(num_nodes=3, quad_type="RADAU-RIGHT", QI_type="IE", QE_type="IE")


@pytest.mark.parametrize("QI_type", ["IE", "LU", "MIN-SR-S"])
@pytest.mark.parametrize("QI_type", ["EE", "PIC"])
@pytest.mark.parametrize("num_nodes", [2, 3, 4, 5])
def test_compute_defect_equals_dt_times_Q_minus_QD_applied_to_full_f(
    num_nodes, QI_type, QE_type, dt=0.5
):
    problem = LinearManufacturedDAE()
    imex_sdc_c = make_method(problem, num_nodes, QI_type, QE_type)

    u_before, f_before = imex_sdc_c.u, imex_sdc_c.f
    F = np.stack([imex_sdc_c.f[j + 1].diff.full_rhs.values for j in range(num_nodes)])

    defect = imex_sdc_c.compute_defect(dt)

    expected = dt * np.tensordot(imex_sdc_c.Q - imex_sdc_c.QD, F, axes=(1, 0))
    assert isinstance(defect, NodeList) and len(defect) == num_nodes

    for m in range(num_nodes):
        assert isinstance(defect[m], SemiexplicitArray)
        assert np.allclose(defect[m].diff, expected[m], rtol=0.0, atol=1e-14)
        assert np.all(defect[m].alg.values == 0.0)

    assert_unchanged(imex_sdc_c.u, u_before)
    assert_unchanged(imex_sdc_c.f, f_before)
