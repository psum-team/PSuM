"""outline: the lines where STL surfaces meet a plane, drawn on Axes of matplotlib's. The layer is described in pypsum/__init__.py."""
import numpy as np

from .body import Body, stl_triangles


def geometry_of(thing):
    """What is drawn for one surface: its triangles where the engine has it. A Body; a Conductor, a Dielectric or a
    Material, through its body."""
    body = getattr(thing, "body", thing)
    if not isinstance(body, Body):
        raise TypeError(f"an outline is asked of a Body, a conductor, a dielectric or a material -- an STL's path is made a Body "
                        f"first; {thing!r} given")
    triangles = stl_triangles(body.file)
    if body.scale != 1.0:
        triangles = triangles * body.scale
    if body.translate is not None:
        triangles = triangles + np.asarray(body.translate)
    return triangles


def entries(bodies):
    """What is drawn, item by item of what was given: (a name for a legend or None, the surfaces, their style or {}).
    An item is a surface; (a name, a surface); (a surface, a style); (a name, a surface, a style); and the surface of
    any of these may be several, drawn alike under the one name. A surface is a Body or what holds one. A style is a
    dict of color, linewidth, alpha and linestyle, for this item alone."""
    for item in bodies:
        name, style, things = None, {}, item
        if isinstance(item, tuple):
            if len(item) == 3:
                name, things, style = item
            elif len(item) == 2 and isinstance(item[1], dict):
                things, style = item                       # a style is told before a name: a path is a string too
            elif len(item) == 2:
                name, things = item
            else:
                raise TypeError(f"an item of an outline is a surface, (a name, a surface), (a surface, a style) or (a name, a surface, a style); {item!r} given")
        if not isinstance(style, dict):
            raise TypeError(f"an item's style is a dict of color, linewidth, alpha and linestyle; {style!r} given")
        if not isinstance(things, (list, tuple)):
            things = [things]
        yield name, things, style


def section(triangles, axis, at):
    """Where the triangles meet the plane axis = at: the segments' two ends, an array of (m, 2, 3). A triangle lying
    in the plane gives none. A plane through vertices is moved a hair, that the segments meeting there be found."""
    distance = triangles[..., axis] - (at + 1e-9 * (1.0 + float(np.abs(triangles[..., axis]).max())))   # the hair, past any vertex on the plane
    below = distance < 0.0
    crosses, points = [], []                                 # an edge a row: whether it crosses the plane, and where
    with np.errstate(divide="ignore", invalid="ignore"):     # an edge along the plane crosses nowhere: its where is not read
        for i, j in ((0, 1), (1, 2), (2, 0)):
            crosses.append(below[:, i] != below[:, j])
            points.append(triangles[:, i] + (triangles[:, j] - triangles[:, i]) * (distance[:, i] / (distance[:, i] - distance[:, j]))[:, None])
    crosses, points = np.stack(crosses, axis=1), np.stack(points, axis=1)          # (n, 3 edges), (n, 3 edges, xyz)
    count = crosses.sum(axis=1)
    triangle, edge = np.nonzero(crosses)                     # triangle by triangle; a triangle crossing twice gives two in a row
    twice = count[triangle] == 2                             # a triangle crossing once or thrice grazes a corner: left out
    return points[triangle[twice], edge[twice]].reshape(-1, 2, 3)


def projected_edges(triangles, kept):
    """Every edge of every triangle, seen along the other axis: the segments' two ends, an array of (m, 2, 2)."""
    edges = triangles[:, [[0, 1], [1, 2], [2, 0]]][..., list(kept)]     # (n, 3 edges, two ends, the two coordinates kept)
    return np.ascontiguousarray(edges.reshape(-1, 2, 2))


def outline(axes, bodies, *, plane=(2, 0.0), axes_kept=(0, 1), mode="section", color="black", linewidth=1.5, alpha=1.0, linestyle="solid"):
    """Draw on a matplotlib Axes the outlines of STL surfaces, in the Axes' data coordinates; the Axes is the caller's,
    and nothing comes back. bodies, item by item: a Body, a Conductor, a Dielectric or a Material -- or several of
    these drawn alike; an item may carry a name, for a
    legend the caller shows, and a style, a dict of color, linewidth, alpha and linestyle for it alone (entries says
    the shapes an item takes). color, linewidth, alpha and linestyle are the lines' where an item says no otherwise.

    mode "section": the lines where each surface meets a plane -- plane is the axis the plane lies across, and where
    on it. For a picture of a two-dimensional field the plane is z = 0, where the particles are; for a slice of a
    three-dimensional one, the slice's own plane. mode "projection": every edge of each surface seen along an axis,
    for a picture of a mean along it.
    axes_kept: the picture's two axes, (across, up)."""
    from matplotlib.collections import LineCollection
    if mode not in ("section", "projection"):
        raise ValueError(f"mode is 'section' or 'projection'; {mode!r} given")
    across, up = axes_kept
    for name, things, style in entries(bodies):
        lines = []
        for thing in things:
            triangles = geometry_of(thing)
            segments = section(triangles, *plane) if mode == "section" else projected_edges(triangles, (across, up))
            if len(segments):
                lines.append(segments[:, :, [across, up]] if mode == "section" else segments)
        if lines:
            lines = np.concatenate(lines, axis=0)
            axes.add_collection(LineCollection(lines, label=name, color=style.get("color", color), linewidths=style.get("linewidth", linewidth),
                                               alpha=style.get("alpha", alpha), linestyles=style.get("linestyle", linestyle)))
    return axes
