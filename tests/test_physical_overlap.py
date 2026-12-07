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


def test_real_mixed_basis_reconstruction():
    from skfem import Basis, MeshTri, ElementTriN1, ElementTriP1
    from sprpcf.simulation.physical_overlap import reconstruct_vector
    basis = Basis(MeshTri().refined(2), ElementTriN1() * ElementTriP1(), intorder=4)
    coefficients = np.zeros(basis.N, dtype=complex)
    indices = basis.split_indices()
    coefficients[indices[1]] = 2 + 3j
    field = reconstruct_vector(basis, coefficients)
    assert np.allclose(field[:2], 0)
    assert np.allclose(field[2], 2 + 3j)
    assert field_similarity(field, 1j * field, basis.dx) == pytest.approx(1)
