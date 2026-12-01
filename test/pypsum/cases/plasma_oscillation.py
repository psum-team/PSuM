# A cold plasma oscillates at its plasma frequency.
#
#   python3 test/pypsum/cases/plasma_oscillation.py [1|2|3]
#
# Units: eps0 = e = m = 1, and the density n = 1, so omega_p = 1.
import math
import sys

import numpy as np

import pypsum
from pypsum import BC, EDGES, Geometry, Kind, Solver

CELLS = {1: 64, 2: 32, 3: 16}            # a side of the box, in cells
ACROSS = {1: 10, 2: 4, 3: 2}             # electrons along a side of a cell: ACROSS ** dim a cell


def wave(positions, k, dim):
    """The wave's velocity shape along k: k cos along an axis, sin along the others; a list, an axis each."""
    rest = [np.prod([np.sin(k[j] * positions[:, j]) for j in range(dim) if j != i], axis=0) if dim > 1 else 1.0 for i in range(dim)]
    return [k[i] * np.cos(k[i] * positions[:, i]) * rest[i] for i in range(dim)]


def run(dim):
    side, dt, steps, v0 = 1.0, 0.03, 500, 0.002                 # 15 time units, two swings and a half; small, so no electron reaches a side
    cells, across = CELLS[dim], ACROSS[dim]
    n = (cells * across) ** dim
    weight = side ** dim / n                                    # a macro-electron: weight electrons of charge -1 and mass 1
    omega_p = math.sqrt(n * weight / side ** dim)                # n e^2 / (eps0 m) = 1
    k = 2 * math.pi / side * np.array([1.0, 0.5, 0.5][:dim])     # the wave's vector; the electrons swing v0 / omega_p across

    sim = pypsum.Engine()
    grid = sim.grid("g", [0.0] * dim, [side] * dim, [cells] * dim)
    names = (("cnt", True), ("phi", True))
    cnt, phi = (sim.field(name, grid, on_device=on) for name, on in names)
    ele = sim.species("e", dim=dim, mass=1.0, charge=-1.0, weight=weight)
    edges = {face: BC.Dirichlet for face in EDGES[dim]}          # the wave is 0 on the sides
    solver = sim.poisson((None, Solver.OneD, Solver.TwoD, Solver.ThreeD)[dim], grid, edges=edges, epsilon=1.0)

    # the load: a lattice, across by across (by across) a cell; the wave's velocity is along k
    x = (np.arange(cells * across) + 0.5) / (cells * across) * side
    pos = np.stack([a.ravel() for a in np.meshgrid(*([x] * dim), indexing="ij")], axis=1)
    vel = v0 * np.stack(wave(pos, k, dim), axis=1) / np.linalg.norm(k)
    ele.insert_deposit(pos, vel, kind=Kind.GradientCartesian, into=cnt)

    mode = []                                                   # the wave: its velocity mode, v0 at the start
    for step in sim.steps(steps):
        cnt.to_density(Geometry.Cartesian, 1.0)               # the charge of a macro-electron over the cell's volume
        cnt.add(n * weight / side ** dim)                     # the fixed background of positive charge
        solver.solve(cnt, phi)                              # a host solver takes the copies itself

        cnt.zero()
        ele.push(phi, dt, kind=Kind.GradientCartesian)
        left = ele.leave_buffer()                               # one that left the box is put back at the other side
        if left.count:
            ele.insert(left.positions % side, left.velocities)  # the deposit below takes it with the others
        ele.deposit(cnt, kind=Kind.GradientCartesian)
        read = ele.read()
        mode.append(2 ** dim * np.mean(sum(read.velocities[:, i] * s for i, s in enumerate(wave(read.positions, k, dim)))) / np.linalg.norm(k))

    mode = np.array(mode)
    t = (np.arange(steps) + 0.5) * dt                           # what is read follows each push
    sign_changes = np.nonzero(mode[:-1] * mode[1:] < 0)[0]      # the wave changes sign: half a swing apart
    crossings = t[sign_changes] + dt * abs(mode[sign_changes]) / (abs(mode[sign_changes]) + abs(mode[sign_changes + 1]))
    omega = math.pi / np.mean(np.diff(crossings))
    print(f"plasma oscillation, {dim}d: omega measured {omega:.5f}, omega_p {omega_p:.5f}; "
          f"{len(crossings)} sign changes, the swing stays within {abs(mode).max() / v0:.3f} of its start")
    if not 0.98 < omega / omega_p < 1.02 or not 0.9 < abs(mode).max() / v0 < 1.1:   # nan fails too
        sys.exit(f"FAIL: omega is not omega_p within 2%: {omega / omega_p:.5f}")


if __name__ == "__main__":
    dims = [int(a) for a in sys.argv[1:]] or [1, 2, 3]
    for dim in dims:
        run(dim)
    print("OK: the plasma swings at omega_p, in " + ", ".join(f"{d}d" for d in dims))
