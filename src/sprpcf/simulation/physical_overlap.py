"""Physical-space field diagnostics, not proof of modal identity."""
import numpy as np

def field_similarity(a, b, weights):
    """Phase-invariant normalized L2 overlap on common physical quadrature.
    
    Fields have shape (components, elements, quadrature points).
    E and H must be evaluated separately, never mixed in arbitrary units.
    """
    a, b, w = np.asarray(a), np.asarray(b), np.asarray(weights)
    if a.shape != b.shape or a.ndim != 3 or a.shape[1:] != w.shape:
        raise ValueError("incompatible quadrature fields")
    if not all(np.isfinite(x).all() for x in (a,b,w)) or np.any(w < 0):
        raise ValueError("invalid quadrature")
    aa = np.sum(w * np.sum(abs(a)**2, axis=0))
    bb = np.sum(w * np.sum(abs(b)**2, axis=0))
    if min(aa,bb) <= 0:
        raise ValueError("zero field norm")
    return float(abs(np.sum(w * np.sum(a.conj()*b, axis=0))) / np.sqrt(aa*bb))

def regional_fraction(field, weights, mask):
    """Fraction of squared field amplitude, not dispersive energy."""
    f,w,m = np.asarray(field),np.asarray(weights),np.asarray(mask)
    if f.ndim != 3 or f.shape[1:] != w.shape or m.shape != w.shape or m.dtype != bool:
        raise ValueError("incompatible regional quadrature")
    if not np.isfinite(f).all() or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("invalid quadrature")
    density = w * np.sum(abs(f)**2, axis=0)
    total = density.sum()
    if total <= 0:
        raise ValueError("zero field norm")
    return float(density[m].sum()/total)

def reconstruct_vector(basis, coefficients):
    """Reconstruct mixed transverse Nedelec and longitudinal nodal fields."""
    parts = basis.split(np.asarray(coefficients))
    if len(parts) != 2:
        raise ValueError("expected transverse/longitudinal mixed basis")
    (ct,bt),(cz,bz) = parts
    transverse = np.asarray(bt.interpolate(ct))
    longitudinal = np.asarray(bz.interpolate(cz))
    if transverse.shape[0] != 2 or transverse.shape[1:] != longitudinal.shape:
        raise ValueError("unexpected mixed field shape")
    if not np.allclose(bt.global_coordinates(), bz.global_coordinates()):
        raise ValueError("inconsistent quadrature coordinates")
    return np.concatenate((transverse,longitudinal[None]),axis=0)
