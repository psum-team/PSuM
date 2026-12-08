"""Random draws for a run: the velocities of a gas at a temperature, and places in or on a body. The layer is described in pypsum/__init__.py."""
import math

import numpy as np

from .stl_outline import geometry_of

BOLTZMANN = 1.3805e-23        # the runtime's, as its wall re-emission reads a kelvin: speeds go as sqrt(k T / m)


def _source(seed):
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def _dim(dim):
    if dim not in (2, 3):
        raise ValueError(f"particles have two or three coordinates; dim={dim!r} given")
    return dim


def _count(count):
    if int(count) != count or count < 0:
        raise ValueError(f"count is a number of particles; {count!r} given")
    return int(count)


def maxwellian(count, dim, *, mass, temperature, drift=None, seed=None):
    """The velocities of count particles of a gas moving with drift, at rest in itself at a temperature: a
    Maxwell distribution about the drift, (count, dim) doubles, for Species.insert. A component's variance is
    k T / m, m the mass in the particles' units and T in kelvin as the runtime reads a wall's -- k is the
    Boltzmann constant of SI, BOLTZMANN -- so that a gas and the wall that turns it back diffusely, at one
    temperature, have the one spread of speeds. For k T = 1 with m = 1 the temperature is 1 / BOLTZMANN.
    Two dimensions are two components, the third dropped. seed: a number, a Generator, or None."""
    dim = _dim(dim)
    if not mass > 0.0:
        raise ValueError(f"mass is the particles', and positive; {mass!r} given")
    if not temperature >= 0.0:
        raise ValueError(f"temperature is in kelvin, and not negative; {temperature!r} given")
    drift = np.zeros(dim) if drift is None else np.asarray(drift, dtype=np.float64)
    if drift.shape != (dim,):
        raise ValueError(f"drift is the flow's velocity, {dim} numbers; {drift.shape} given")
    spread = np.sqrt(BOLTZMANN * temperature / mass)
    return drift + spread * _source(seed).standard_normal((_count(count), dim))


# ---- places ------------------------------------------------------------------------------------

def _mesh(triangles):
    """Two things told of a mesh: whether every edge is shared by two triangles (it is closed, and has an
    inside), and whether the two triangles on each edge run it the one way and the other (it is wound the one
    way round). Both from the edges' ends matched to the nine decimals."""
    ids = np.unique(np.round(triangles.reshape(-1, 3), 9), axis=0, return_inverse=True)[1].reshape(-1, 3)
    runs = ids[:, [[0, 1], [1, 2], [2, 0]]]                     # (a triangle, an edge, its two ends in the running order)
    low, high = runs.min(axis=2).ravel(), runs.max(axis=2).ravel()
    key = low.astype(np.int64) * (int(ids.max()) + 1) + high
    way = np.where(runs[..., 0].ravel() == low, 1, -1)           # from the lower number to the higher: +1
    _, which, sharing = np.unique(key, return_inverse=True, return_counts=True)
    closed = bool((sharing == 2).all())
    agreed = bool((np.bincount(which, weights=way) == 0).all())
    return closed, agreed


def _oriented(triangles):
    """The triangles wound the one way round, the body's volume positive: what a tetrahedron's sign is read
    from. A mesh whose triangles disagree -- rare, and not one of this layer's making -- is turned to agree,
    walking it from triangle to triangle."""
    if not _mesh(triangles)[1]:
        ids = np.unique(np.round(triangles.reshape(-1, 3), 9), axis=0, return_inverse=True)[1].reshape(-1, 3)
        sides = {}
        for t, (i, j, k) in enumerate(ids):
            for u, v in ((i, j), (j, k), (k, i)):
                sides.setdefault((min(u, v), max(u, v)), []).append((t, u < v))
        neighbours = {}
        for on in sides.values():
            if len(on) == 2:
                (t, dt), (s, ds) = on
                neighbours.setdefault(t, []).append((s, dt == ds))
                neighbours.setdefault(s, []).append((t, dt == ds))
        turned, seen = np.zeros(len(triangles), bool), np.zeros(len(triangles), bool)
        for start in range(len(triangles)):
            if seen[start]:
                continue
            seen[start], walking = True, [start]
            while walking:
                t = walking.pop()
                for s, same in neighbours.get(t, ()):
                    if not seen[s]:
                        seen[s], turned[s] = True, turned[t] ^ same
                        walking.append(s)
        triangles = triangles.copy()
        triangles[turned] = triangles[turned][:, [0, 2, 1]]
    volume = np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum()
    return triangles if volume >= 0.0 else triangles[:, [0, 2, 1]]


def _in_tets(count, source, tets):
    """count places, each even over its tetrahedron -- tets (a tetrahedron, a corner, x, y, z each: the corner
    and the three others) -- as the tetrahedra's own places, (count, 4, 3)."""
    u = np.sort(source.random((count, 3)), axis=1)      # three uniforms in order: their spacings, the last stretch
    share = np.column_stack((u[:, 0], u[:, 1] - u[:, 0], u[:, 2] - u[:, 1], 1.0 - u[:, 2]))   # included, are even over
    return np.einsum("nki,nk->ni", tets, share)          # the tetrahedron -- the spacings of uniforms are a Dirichlet of ones


def _parity(points, triangles):
    """For each point, whether a ray along x from it meets these triangles an odd number of times: every
    point by every triangle together, in runs where that is many."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    e1, e2 = b[:, 1:] - a[:, 1:], c[:, 1:] - a[:, 1:]                       # the triangles seen along the ray
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    usable = np.abs(area) > 1e-14 * (1.0 + np.abs(e1).sum(axis=1) + np.abs(e2).sum(axis=1))
    safe = np.where(usable, area, 1.0)                              # a triangle edge-on to the ray crosses nowhere
    inside = np.zeros(len(points), bool)
    run = max(1, 2_000_000 // max(len(triangles), 1))
    for i in range(0, len(points), run):
        mine, to_p = points[i:i + run], points[i:i + run, 1:, None] - a[:, 1:].T[None, :, :]   # (a point, a coordinate, a triangle)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (to_p[:, 0, :] * e2[None, :, 1] - to_p[:, 1, :] * e2[None, :, 0]) / safe     # of the point in the triangle,
            v = (e1[None, :, 0] * to_p[:, 1, :] - e1[None, :, 1] * to_p[:, 0, :]) / safe     # seen along the ray: p = p0 + u e1 + v e2
        over = usable[None, :] & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
        height = a[None, :, 0] + u * (b[:, 0] - a[:, 0])[None, :] + v * (c[:, 0] - a[:, 0])[None, :]   # where the ray meets it
        inside[i:i + run] = ((over & (mine[:, 0, None] < height)).sum(axis=1) % 2) == 1    # an odd number of meetings: inside
    return inside


def _by_parity(points, triangles):
    """For each point, whether it is within the closed mesh, its every triangle tried: slow, and sure."""
    return np.concatenate([_parity(points[i:i + 2000], triangles) for i in range(0, len(points), 2000)])


def _bucketed(triangles):
    """The mesh's triangles seen along x and bucketed by the cells of a grid over y and z, a side x side,
    that each one's box covers: a ray along x from a place is tried against its cell's triangles only."""
    low, high = triangles.min(axis=1)[:, 1:], triangles.max(axis=1)[:, 1:]
    origin = low.min(axis=0)
    size = np.maximum(high.max(axis=0) - origin, 1e-300)
    box = np.sqrt(np.mean((high[:, 0] - low[:, 0]) * (high[:, 1] - low[:, 1])))   # a triangle's box in the plane, a side
    side = int(np.clip(round(size.max() / max(box, 1e-300)), 8, 256))             # of it: a cell holds a triangle or so
    first = np.floor((low - origin) / size * side).astype(int).clip(0, side - 1)
    last = np.floor((high - origin) / size * side).astype(int).clip(0, side - 1)
    buckets = [[] for _ in range(side * side)]
    for t in range(len(triangles)):
        for j in range(first[t, 0], last[t, 0] + 1):
            for k in range(first[t, 1], last[t, 1] + 1):
                buckets[j * side + k].append(t)
    kept = [(b, np.array(bucket, dtype=np.int64)) for b, bucket in enumerate(buckets) if bucket]
    return triangles, origin, size, side, kept


def _within_cells(points, buckets):
    """For each point, whether a ray along x from it meets the mesh an odd number of times: it is inside. The
    points sorted into their cells, a cell's against its own triangles at a time."""
    triangles, origin, size, side, kept = buckets
    place = np.floor((points[:, 1:] - origin) / size * side).astype(int).clip(0, side - 1)
    number = place[:, 0] * side + place[:, 1]
    order, sorted_by = np.argsort(number, kind="stable"), np.sort(number)
    inside = np.zeros(len(points), bool)
    first = np.searchsorted(sorted_by, [b for b, _ in kept], "left")
    last = np.searchsorted(sorted_by, [b for b, _ in kept], "right")
    for c in np.nonzero(first < last)[0]:                          # the cells with points in them
        mine = order[first[c]:last[c]]
        inside[mine] = _parity(points[mine], triangles[kept[c][1]])
    return inside


def _pick(share, count, source):
    """count draws of a tetrahedron's or a triangle's number, each in proportion to its share."""
    return np.searchsorted(np.cumsum(share), source.random(count) * share.sum())


def _plan(triangles):
    """How places are drawn evenly through a closed mesh's volume. The mesh is cut into tetrahedra, each on a
    triangle and the body's centre of volume, and a place is drawn from a tetrahedron in proportion to its
    size, then even within it. A body that is star-shaped about its centre -- a sphere, a convex or a lumpy
    grain -- has every tetrahedron of the one sign, and every draw is in the body: a draw costs then what the
    drawing costs. A body with a hole or a bay has tetrahedra of both signs, and some of what they span is not
    the body: a draw is kept when a ray from it meets the mesh an odd number of times."""
    triangles = _oriented(triangles)
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    at_origin = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    heart = ((a + b + c) / 4.0 * at_origin[:, None]).sum(axis=0) / at_origin.sum()     # the body's centre of volume
    e1, e2, e3 = b - a, c - a, heart - a
    size = np.einsum("ij,ij->i", e1, np.cross(e2, e3)) / 6.0                         # the tetrahedra from the centre, signed
    chosen = np.nonzero(size != 0.0)[0]
    share = np.abs(size[chosen]) / np.abs(size[chosen]).sum()
    tets = np.stack((a[chosen], b[chosen], c[chosen], np.broadcast_to(heart, a[chosen].shape)), axis=1)
    if (size[chosen] < 0.0).all():                               # star-shaped about the centre, which is in the body:
        return tets, share, None                                # every draw is in the body, at the drawing's own cost
    # otherwise -- a hole through the body, a bay in it -- a draw is kept when a ray from it meets the mesh an
    # odd number of times: told against the triangles of its cell alone
    return tets, share, _bucketed(triangles)


def _in_volume(plan, count, source, tries=200):
    tets, share, buckets = plan
    pick = _pick(share, count, source)
    if buckets is None:
        return _in_tets(count, source, tets[pick])
    taken, found, fill = [], 0, None
    for _ in range(tries):
        need = count - found
        many = need if fill is None else min(int(need / fill * 1.2) + 100, 2_000_000)
        draw = _in_tets(many, source, tets[_pick(share, many, source)])
        keep = draw[_within_cells(draw, buckets)]
        fill = max(len(keep) / many, 1e-6)
        taken.append(keep)
        found += len(keep)
        if found >= count:
            return np.concatenate(taken)[:count]
    raise RuntimeError(f"too little of what the triangles span with the centre is the body: {found} places found of {count} asked")


def inside(body, count, dim=3, *, seed=None):
    """count places spread evenly through a closed body, (count, dim) doubles, for Species.insert. For
    particles in space they are even over its volume; for particles of two dimensions the third coordinate
    of the same places is dropped -- even over the volume seen along z, which is even over a cross-section
    for a body that is a prism along z, as a body for a two-dimensional run well is. body is a Body or what
    holds one, as the engine has it. A surface that is not closed has no inside: ValueError, and
    on_surface() takes any. seed as in maxwellian."""
    dim, count = _dim(dim), _count(count)
    shape = getattr(body, "body", body)                         # the Body itself: its plan is made once and kept on it
    plan = shape.__dict__.get("_volume")
    if plan is None:
        triangles = geometry_of(body)
        if not len(triangles) or not _mesh(triangles)[0]:
            raise ValueError("inside() asks a closed surface, every edge in two triangles; this one is not: on_surface() takes any")
        plan = shape.__dict__["_volume"] = _plan(triangles)
    return _in_volume(plan, count, _source(seed))[:, :dim]


def on_surface(body, count, dim=3, *, seed=None):
    """count places spread evenly over a surface, (count, dim) doubles, for Species.insert: over its
    triangles, each in proportion to its area. For particles of two dimensions the third coordinate of the
    same places is dropped. body is a Body or what holds one, as the engine has it, closed or not.
    seed as in maxwellian."""
    dim, count = _dim(dim), _count(count)
    source = _source(seed)
    triangles = geometry_of(body)
    if not len(triangles):
        raise ValueError("the surface has no triangles")
    areas = 0.5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    which = np.nonzero(areas > 0.0)[0]
    pick = which[_pick(areas[which], count, source)]
    s, t = source.random(count), source.random(count)
    root = np.sqrt(s)                                            # even over the triangle, not bunched at a corner
    share = np.stack((1.0 - root, root * (1.0 - t), root * t), axis=1)
    return np.einsum("nki,nk->ni", triangles[pick], share)[:, :dim]
