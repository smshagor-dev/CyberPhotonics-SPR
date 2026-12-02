"""Physical L2 field diagnostics on the native mixed FEM basis (not energy density)."""
import numpy as np

def samples(basis, coefficients):
    et, ez = basis.interpolate(np.asarray(coefficients))
    return np.concatenate((np.asarray(et), np.asarray(ez)[None, ...]), axis=0)

def localization(basis, coefficients, *, core_radius, channel_x,
                 channel_y, channel_radius, gold_thickness):
    geometry = np.asarray([core_radius, channel_x, channel_y, channel_radius, gold_thickness], dtype=float)
    if not np.all(np.isfinite(geometry)) or min(core_radius, channel_radius, gold_thickness) <= 0:
        raise ValueError("invalid explicit native geometry")
    field = samples(basis, coefficients)
    x, y = basis.global_coordinates()
    weights = basis.dx
    density = np.sum(abs(field)**2, axis=0)
    total = np.sum(density * weights)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("invalid physical field norm")
    r = np.hypot(x-channel_x, y-channel_y)
    masks = {"core": np.hypot(x,y) <= core_radius,
             "gold_interface_neighborhood": abs(r-channel_radius) <= gold_thickness,
             "outer_gold_interface_neighborhood": abs(r-channel_radius-gold_thickness) <= gold_thickness}
    return {key: float(np.sum(density*weights*mask)/total) for key,mask in masks.items()}

def physical_overlap(basis, a, b):
    a, b = samples(basis,a), samples(basis,b)
    w = basis.dx
    aa = np.sum(abs(a)**2*w)
    bb = np.sum(abs(b)**2*w)
    if not np.all(np.isfinite([aa, bb])) or min(aa,bb)<=0:
        raise ValueError("invalid physical field norm")
    return float(abs(np.sum((a/np.sqrt(aa)).conj()*(b/np.sqrt(bb))*w)))
