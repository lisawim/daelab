import numpy as np
import pytest

from daelab.impl.base.methods.imex_sdc import IMEXSDCMethod
from tests.test_base.test_methods.test_sdc import DummyQDeltaGenerator

from qmat import QDELTA_GENERATORS


def test_attributes_are_initialized_correctly():
    num_nodes = 3
    quad_type = "RADAU-RIGHT"
    QI_type = "IE"
    QE_type = "EE"
    node_type = "CHEBY-1"
    imex_sdc = IMEXSDCMethod(
        num_nodes=num_nodes,
        quad_type=quad_type,
        QI_type=QI_type,
        QE_type=QE_type,
        node_type=node_type,
    )

    assert imex_sdc.num_nodes == num_nodes
    assert imex_sdc.quad_type == quad_type
    assert imex_sdc.QI_type == QI_type
    assert imex_sdc.QE_type == QE_type
    assert imex_sdc.QD_type is None
    assert isinstance(imex_sdc.QI, np.ndarray)
    assert isinstance(imex_sdc.QE, np.ndarray)
    assert imex_sdc.QD is None
    assert imex_sdc.node_type == node_type
    assert imex_sdc.QE.shape == (num_nodes, num_nodes)
    assert imex_sdc.QI.shape == (num_nodes, num_nodes)
    assert imex_sdc.u is None
    assert imex_sdc.f is None


def test_get_QDelta_explicit_should_raise_value_error_if_matrix_is_upper_triangular(
    monkeypatch,
):
    monkeypatch.setitem(QDELTA_GENERATORS, "TRIU", DummyQDeltaGenerator)

    err_msg_match = "Explicit QDelta matrix must be of lower-triangular form!"
    with pytest.raises(ValueError, match=err_msg_match):
        IMEXSDCMethod(
            num_nodes=3, quad_type="RADAU-RIGHT", QI_type="IE", QE_type="TRIU"
        )


def test_get_QDelta_implicit_should_raise_value_error_if_matrix_is_upper_triangular(
    monkeypatch,
):
    monkeypatch.setitem(QDELTA_GENERATORS, "TRIU", DummyQDeltaGenerator)

    err_msg_match = "Explicit QDelta matrix must be of lower-triangular form!"
    with pytest.raises(ValueError, match=err_msg_match):
        IMEXSDCMethod(
            num_nodes=3, quad_type="RADAU-RIGHT", QI_type="TRIU", QE_type="EE"
        )


def test_get_QDelta_explicit_should_raise_value_error_if_diagonal_entries_are_nonzero():
    err_msg_match = "Explicit QDelta matrix must have zero diagonal entries."
    with pytest.raises(ValueError, match=err_msg_match):
        IMEXSDCMethod(num_nodes=3, quad_type="RADAU-RIGHT", QI_type="IE", QE_type="IE")


def test_get_QDelta_implicit_returns_lower_triangular_matrix():
    num_nodes = 3
    quad_type = "RADAU-RIGHT"
    QI_type = "IE"
    QE_type = "EE"
    sdc = IMEXSDCMethod(
        num_nodes=num_nodes,
        quad_type=quad_type,
        QI_type=QI_type,
        QE_type=QE_type,
    )

    QI = sdc.get_QDelta_implicit(QI_type=QI_type)
    assert isinstance(QI, np.ndarray)
    assert QI.shape == (num_nodes, num_nodes)


def test_get_QDelta_explicit_returns_lower_triangular_matrix():
    num_nodes = 3
    quad_type = "RADAU-RIGHT"
    QI_type = "IE"
    QE_type = "EE"
    sdc = IMEXSDCMethod(
        num_nodes=num_nodes, quad_type=quad_type, QI_type=QI_type, QE_type=QE_type
    )

    QE = sdc.get_QDelta_explicit(QE_type=QE_type)
    assert isinstance(QE, np.ndarray)
    assert QE.shape == (num_nodes, num_nodes)
