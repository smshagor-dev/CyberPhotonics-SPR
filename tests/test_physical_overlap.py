import numpy as np
import pytest
from sprpcf.simulation.physical_overlap import field_similarity, regional_fraction

def test_weighted_overlap():
    a = np.array([[[1.,1.]],[[0.,0.]],[[0.,0.]]])
    b = a.copy()
    b[0,0,1] = -1
    w = np.array([[3.,1.]])
    assert field_similarity(a,b,w) == pytest.approx(.5)
    assert field_similarity(a,1j*a,w) == pytest.approx(1)
    assert regional_fraction(a,w,np.array([[True,False]])) == pytest.approx(.75)

def test_zero_norm():
    a = np.zeros((3,1,2))
    with pytest.raises(ValueError):
        field_similarity(a,a,np.ones((1,2)))
