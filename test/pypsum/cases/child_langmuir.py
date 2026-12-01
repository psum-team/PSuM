# A vacuum diode carries at most the Child-Langmuir current.
#
#   python3 test/pypsum/cases/child_langmuir.py [1|2|3]
#
# Units: eps0 = e = m = 1, d = V0 = 1, so J = 4 sqrt(2) / 9 and the anode speed is sqrt(2).
import math
import sys

import numpy as np

import pypsum
from pypsum import BC, Boundary, EDGES, Geometry, Kind, Solver

GAP, ANODE = 1.0, 1.0
CELLS = {1: (64,), 2: (64, 64), 3: (64, 16, 16)}      # the gap along the first axis, then the cross-section
CROSS = {1: (), 2: (0.5,), 3: (0.5, 0.5)}             # the cross-section's sides
FACES = {1: ("left", "right"), 2: ("west", "east"), 3: ("xneg", "xpos")}   # the cathode's, the anode's
WEIGHT = {1: 2e-4, 2: 4e-5, 3: 4e-5}                  # a macro-electron is weight electrons


def run(dim):
    dt, injected_speed = 0.01, 0.05                          # a time step; the speed the electrons enter at
    # steps: two crossings and a half to settle, half as many to average over, read every 5
    settle, average, sample = 500, 250, 5
    cells, side = CELLS[dim], (GAP,) + CROSS[dim]
    weight = WEIGHT[dim]
    current = 4.0 / 9.0 * math.sqrt(2.0) * ANODE ** 1.5 / GAP ** 2   # Child and Langmuir
    per_step = current * dt / weight * float(np.prod(CROSS[dim]))   # macro-electrons to enter, a step, over the cross-section

    sim = pypsum.Engine()
    grid = sim.grid("g", [0.0] * dim, list(side), list(cells))
    names = (("cnt", True), ("phi", True))
    cnt, phi = (sim.field(name, grid, on_device=on) for name, on in names)
    ele = sim.species("e", dim=dim, mass=1.0, charge=-1.0, weight=weight)
    cathode, anode = FACES[dim]
    edges = {face: BC.Neumann for face in EDGES[dim]}            # nothing changes across the strip
    edges[cathode] = (BC.Dirichlet, 0.0)                         # the cathode, held at 0
    edges[anode] = (BC.Dirichlet, ANODE)                         # the anode, held at V0
    solver = sim.poisson((None, Solver.OneD, Solver.TwoD, Solver.ThreeD)[dim], grid, edges=edges, epsilon=1.0)

    owed, batches, profile = 0.0, 0, np.zeros(cells[0] + 1)
    for step in sim.steps(settle + average):
        cnt.to_density(Geometry.Cartesian, 1.0, boundary=Boundary.Half)   # the counts become the density in place; the sides hold half a cell's volume
        solver.solve(cnt, phi)                              # a host solver takes the copies itself
        if step >= settle and step % sample == 0:
            profile += phi.array().mean(axis=tuple(range(1, dim)))   # one block read, averaged over the cross-section

        cnt.zero()
        ele.push(phi, dt, kind=Kind.GradientCartesian)            # to the anode: they are absorbed, and not put back
        owed += per_step                                          # whole macro-electrons a step, the rest owed
        batch, owed, batches = int(owed), owed - int(owed), batches + 1
        # one cell in from the cathode; over the cross-section, a golden-ratio spread, each step set off from the last
        where = [np.full(batch, 1.0 / cells[0])] + [(np.arange(batch) * 0.618034 ** (a + 1) + 0.618 * batches) % 1.0 * CROSS[dim][a]
                                                 for a in range(dim - 1)]
        ele.insert(np.stack(where, axis=1), np.stack([np.full(batch, injected_speed)] + [np.zeros(batch)] * (dim - 1), axis=1))
        ele.deposit(cnt, kind=Kind.GradientCartesian)

    profile /= average // sample
    tau = 3 * GAP / math.sqrt(2.0)                             # the crossing time of the limiting flow
    cnt.to_density(Geometry.Cartesian, 1.0, boundary=Boundary.Half)   # the last step's counts as a density, for the charge below
    held = cnt.integral(Geometry.Cartesian)                   # the charge in the gap at the end: the density, integrated
    wanted = -current * tau * float(np.prod(CROSS[dim]))       # what the law says it holds
    x = np.arange(cells[0] + 1) / cells[0] * GAP
    inside = (x >= 0.2 * GAP) & (x <= 0.8 * GAP)
    law = ANODE * (x / GAP) ** (4.0 / 3.0)                        # Child and Langmuir's potential
    error = abs(profile[inside] / law[inside] - 1.0).max()
    near = x <= 0.25 * GAP                                        # the law's slope is 0 at the cathode: a linear term there is the field
    slope = np.linalg.lstsq(np.stack([x[near], x[near] ** (4.0 / 3.0)], axis=1), profile[near], rcond=None)[0][0]
    cathode_field = -slope * GAP / ANODE                          # of the vacuum field, the anode's over d: at the limiting current, about none
    print(f"Child-Langmuir, {dim}d: {ele.count} macro-electrons in the gap; the potential within {100 * error:.1f}% of the 4/3-power law "
          f"over the middle of the gap; the cathode field {cathode_field:.3f} of the vacuum field; "
          f"it holds {held:.3f} of the law's {wanted:.3f} charge")
    if not error < 0.05 or not abs(cathode_field) < 0.15:
        sys.exit("FAIL: not the space-charge-limited flow: potential off by more than 5%, or a cathode field of more than 15%")


if __name__ == "__main__":
    dims = [int(a) for a in sys.argv[1:]] or [1, 2]
    for dim in dims:
        run(dim)
    print("OK: at the Child-Langmuir current the potential follows the 4/3-power law, in " + ", ".join(f"{d}d" for d in dims))
