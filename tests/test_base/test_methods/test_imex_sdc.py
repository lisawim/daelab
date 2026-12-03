import numpy as np
import pytest

from daelab.impl.base.methods.imex_sdc import IMEXSDCMethod

from qmat import QDELTA_GENERATORS


def test_attributes_are_initialized_correctly():
    num_nodes = 3
    quad_type = "RADAU-RIGHT"
    node_type = "CHEBY-1"
    imex_sdc = IMEXSDCMethod(
        num_nodes=num_nodes,
        quad_type=quad_type,
        node_type=node_type,
    )

    assert imex_sdc.num_nodes == num_nodes
    assert imex_sdc.quad_type == quad_type
    assert imex_sdc.node_type == node_type
    assert imex_sdc.u is None
    assert imex_sdc.f is None
