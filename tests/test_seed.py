import numpy as np

from drshym.utils.seed import set_seed


def test_set_seed_numpy_repeatability():
    set_seed(42)
    a = np.random.rand(3)
    set_seed(42)
    b = np.random.rand(3)
    assert (a == b).all()
