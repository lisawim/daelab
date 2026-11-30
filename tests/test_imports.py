import daelab
import daelab.impl.problems
import daelab.impl.methods


def test_package_import():
    assert daelab is not None


def test_problems_import():
    assert daelab.impl.problems is not None


def test_methods_import():
    assert daelab.impl.methods is not None
