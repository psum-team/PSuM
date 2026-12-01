# A charge in uniform electric and magnetic fields: the gyration and the E x B drift.
#
#   python3 test/pypsum/cases/cyclotron.py [2|3]
#
# Units: eps0 = e = m = 1.
import sys

import numpy as np

import pypsum
from pypsum import BKind, Kind

AMP = 0.03                                                   # the electric field's size


def basis(t, w, drift):
    """The columns of v = [v_E +] a cos(w t) + b sin(w t): a constant, and the turn."""
    return np.stack(([np.ones_like(t)] if drift else []) + [np.cos(w * t), np.sin(w * t)], axis=1)


def fit(t, v, omega_c):
    """The omega, and the coefficients of v = v_E + a cos(w t) + b sin(w t), at the omega with the
    least left over."""
    best = None
    for w in np.linspace(0.97 * omega_c, 1.03 * omega_c, 3001):
        A = basis(t, w, True)
        coef = np.linalg.lstsq(A, v, rcond=None)[0]
        r = float(np.sum((v - A @ coef) ** 2))
        if best is None or r < best[0]:
            best = (r, w)
    A = basis(t, best[1], True)
    return best[1], np.linalg.lstsq(A, v, rcond=None)[0], A


def run(dim):
    dt, steps, every, omega_c = 0.02, 1200, 5, 1.0            # 24 time units; read every 5 steps; q B / m with B = 1
    sim = pypsum.Engine()
    grid = sim.grid("g", [-30.0] * dim, [30.0] * dim, [4] * dim)
    e_field = sim.field("E", grid, quantity_size=dim)
    e_field.fill((AMP,) + (0.0,) * (dim - 1))                 # E = (e, 0[, 0]): along x
    b_field = sim.field("B", grid, quantity_size=1 if dim == 2 else 3)
    b_field.fill(1.0 if dim == 2 else (0.0, 0.0, 1.0))        # across the plane in 2d, along z in 3d
    ion = sim.species("ion", dim=dim, mass=1.0, charge=1.0, weight=1.0)
    ion.insert([0.0] * dim, [0.0, 1.0, 0.0][:dim])            # at the origin, at speed 1
    trace = []                                                # how it moves, every 5 steps
    for step in sim.steps(steps):
        ion.push_in_b(e_field, b_field, dt, kind=Kind.DirectCartesian, b_kind=BKind.Cartesian)
        if step % every == 0:
            trace.append(ion.read().velocities[0])
    v = np.array(trace)                                       # (samples, dim)
    t = np.arange(len(v)) * every * dt

    omega, coef, A = fit(t, v, omega_c)                      # v = v_E + the turn
    v_e, u = coef[0], A[:, 1:] @ coef[1:]                     # the drift, and the turn about it
    v_e_wanted = np.array([0.0, -AMP, 0.0][:dim])             # E x B / B^2
    r_l = np.sqrt(((np.array([0.0, 1.0, 0.0][:dim]) - v_e_wanted) ** 2).sum()) / omega_c
    radius = np.sqrt((u * u).sum(axis=1)).mean() / omega
    print(f"cyclotron, {dim}d: omega_c measured {omega:.6f}, expected {omega_c:.6f}; the drift {v_e.round(5)}, "
          f"expected {v_e_wanted}; r_L measured {radius:.6f}, expected {r_l:.6f}")
    if not (0.99 < omega / omega_c < 1.01 and 0.99 < radius / r_l < 1.01
            and abs(v_e - v_e_wanted).max() < 0.01 * AMP):    # nan fails too
        sys.exit(f"FAIL: not the motion of a charge in uniform E and B, in {dim}d")


if __name__ == "__main__":
    dims = [int(a) for a in sys.argv[1:]] or [2, 3]
    for dim in dims:
        run(dim)
    print("OK: the charge gyrates at omega_c, drifting at E x B / B^2, in " + ", ".join(f"{d}d" for d in dims))
