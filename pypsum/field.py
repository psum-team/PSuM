"""Field: one of the objects an Engine holds. The layer is described in pypsum/__init__.py."""
import ctypes
import math

import numpy as np

from . import capi as C
from ._common import _Object, _byref, _doubles, _ints, _ref
from .enums import Boundary, Geometry
from .stl_outline import outline as _outline


def _block(field):
    """The numbers of the field as one array, in the port's block: nodes x quantity_size, the nodes in
    C order, the quantities of a node together (what a .mas content block holds)."""
    flat = np.zeros(int(np.prod(field.shape)) * field.quantity_size)
    field.sim.call(C.psum_engine_field_get_block, field._ref(), _doubles(flat))
    return flat.reshape(field.shape) if field.quantity_size == 1 else flat.reshape(field.shape + (field.quantity_size,))


def _axis(which):
    """An axis as the picture names it: 0, 1 or 2, or "x", "y" or "z"."""
    if isinstance(which, str):
        which = "xyz".index(which)
    if which not in (0, 1, 2):
        raise ValueError(f"an axis is 0, 1 or 2 -- x, y or z; {which!r} given")
    return int(which)


class _Fixed:
    """matplotlib's formatter for a tick: every number is written the same width, a sign, two
    decimals and an exponent, so that a range of numbers never widens what is written beside an axis."""

    def __call__(self, value, position=None):
        return "%+.2e" % value


def _log_norm(values, low, high, decades, anchor):
    """matplotlib's norm on a logarithmic scale, and five ticks of the colour bar, even in the scale's own
    measure. The scale spans low to high as given; or, with decades, that many orders of magnitude from the
    most there is down, or from the least there is up (anchor), and what lies beyond is the end colour.
    Of the values themselves where all are above nought; otherwise of their size about nought, linear
    within the least of them -- the symlog -- so that nought has a colour of its own."""
    from matplotlib import colors
    sizes = np.abs(values[values != 0.0])
    if not len(sizes) or high == low:                               # nothing to put on a scale: a plain linear
        one = float(high)                                           # bar, said so -- a frame of a run before anything
        low, high = (0.0, 1.0) if one == 0.0 else (min(0.0, 2.0 * one), max(0.0, 2.0 * one))   # has happened is common
        return None, [low + (high - low) * i / 4 for i in range(5)], low, high, " -- all nought, a linear bar" if one == 0.0 else " -- one value, a linear bar"
    if decades is not None and not decades > 0:
        raise ValueError(f"decades is how many orders of magnitude the scale spans, and positive; {decades!r} given")
    least = float(sizes.min())
    if low > 0.0:                                                 # all above nought: the scale of the values
        if decades is None:
            bottom, top = low, high
        elif anchor == "most":
            bottom, top = high / 10.0 ** decades, high
        else:
            bottom, top = max(low, least), max(low, least) * 10.0 ** decades
        return colors.LogNorm(vmin=bottom, vmax=top), np.geomspace(bottom, top, 5), low, high, ""
    # about nought: the scale of the size, linear within the least size the scale goes down to
    if decades is None:
        floor, bottom, top = least, low, high
    elif anchor == "most":
        floor, bottom, top = max(abs(low), abs(high)) / 10.0 ** decades, low, high
    else:                                                         # up from the least: nought keeps its side, and
        floor = least                                             # the far side is the least, that many decades up
        bottom = -least * 10.0 ** decades if low < 0.0 else 0.0
        top = least * 10.0 ** decades if high > 0.0 else 0.0
    norm = colors.SymLogNorm(linthresh=floor, linscale=1.0, vmin=bottom, vmax=top, base=10)
    of = lambda v: np.sign(v) * np.log10(1.0 + abs(v) / floor)      # the scale's own measure of a value
    at = lambda t: np.sign(t) * floor * (10.0 ** abs(t) - 1.0)      # and the value of a place in it
    return norm, [float(at(t)) for t in np.linspace(of(bottom), of(top), 5)], low, high, ""


class Field(_Object):
    """A field: a scalar one (one number a node) or a vector one. Whether it lives on the device
    or on the host was said when it was made; the methods are the same either way: the
    descriptor says which side, and the port reads it."""

    def __init__(self, sim, desc, status, invariants, described, grid):
        super().__init__(sim, desc, status, invariants, described)
        self.grid = grid

    @property
    def on_device(self):
        return bool(self.invariants()["on_device"])

    @property
    def dim(self):
        return int(self.invariants()["dim"])

    @property
    def quantity_size(self):
        """How many numbers a node holds: 1 for a scalar field, 2 or 3 for a vector one."""
        return int(self.invariants()["quantity_size"])

    @property
    def scalar_kind(self):
        """PSUM_SCALAR_DOUBLE, or PSUM_SCALAR_FLOAT."""
        return int(self.invariants()["scalar_kind"])

    @property
    def shape(self):
        """The nodes on each axis, as many axes as the grid has."""
        return tuple(int(n) for n in self.invariants()["node_counts"][:self.dim])

    def _call(self, port, *args):
        self.sim.call(port, self._ref(), *args)
        return self

    def _ref_of(self, other):
        return _ref(other, self.sim, C.psum_engine_field_desc_get, C.psum_obj_field_desc)

    def fill(self, value, component=None):
        """Every node becomes value: a number, every component of a vector field alike, or a
        sequence of quantity_size numbers, one a component -- fill((e, 0, 0)), the usual way to
        set an electric field. With component=i, that component alone becomes value and the
        others stay as they were. A number goes in by the runtime's own fill; a sequence in one
        file round trip."""
        if component is not None:
            if self.quantity_size == 1:
                raise ValueError("a scalar field is one component: fill(value) fills it")
            values = self.array()
            values[..., component] = value
            return self.set_array(values)
        values = np.asarray(value, dtype=np.float64)
        if values.ndim == 0:
            return self._call(C.psum_engine_field_fill, float(values))
        if values.shape != (self.quantity_size,):
            raise ValueError(f"this field is {self.quantity_size} numbers a node: a number, or that many; {value!r} given")
        return self._call(C.psum_engine_field_fill_vector, _doubles(values))

    def zero(self):
        return self._call(C.psum_engine_field_set_zero)

    def add(self, value):
        return self._call(C.psum_engine_field_add, value)

    __iadd__ = add

    def copy_from(self, src):
        """Become a copy of another field, on whichever side this one is."""
        return self._call(C.psum_engine_field_copy, self._ref_of(src))

    def add_field(self, other):
        """Become this field plus another, node by node: axpby(1.0, other, 1.0)."""
        return self.axpby(1.0, other, 1.0)

    def axpby(self, a, x, b):
        """Become a * x + b * this, node by node. x is another field of the same grid and
        quantity size, or this one itself: axpby(0.0, self, 0.5) halves it in place,
        axpby(1.0, self, 1.0) doubles it.         One call wherever the two live, the device or the host."""
        self.sim.call(C.psum_engine_field_axpby, a, self._ref_of(x), b, self._ref())
        return self

    def interp(self, points, order=1):
        """The field's values at points in the grid's own coordinates: an array of one value a
        point for a scalar field, of quantity_size numbers a point for a vector one. One point
        alone, its dim coordinates, gives a float or an array of quantity_size. Every point has
        to lie on the grid.

        order says how the nodes about a point are read: 0, the nearest node's value as it is;
        1 (the default), linear between the nodes -- a node reads as its own value, the way
        between two neighbours as their mean; 2, 3 and 4, B-splines of that order: as exact on
        a field linear in the coordinates, smoother elsewhere, but not through the nodes -- a
        value on one node spreads to those about it, and reads on its own node as a part of
        itself (in two dimensions: 9/16 at order 2, 4/9 at 3, 0.36 at 4), the sum over the
        nodes kept. One call for every point, wherever the field lives."""
        points = np.asarray(points, dtype=np.float64)
        one = points.ndim == 1
        points = points.reshape(1, -1) if one else points
        if points.ndim != 2 or points.shape[1] != self.dim:
            raise ValueError(f"this field has {self.dim} axes; an array of shape (count, {self.dim}) of points given as {points.shape}")
        out = np.zeros((len(points), self.quantity_size))
        self.sim.call(C.psum_engine_field_interp, self._ref(), int(order), _doubles(points), len(points), _doubles(out))
        if one:
            return out[0, 0] if self.quantity_size == 1 else out[0]
        return out[:, 0] if self.quantity_size == 1 else out

    def to_density(self, geometry, scale, *, boundary=Boundary.Half):
        """What is deposited in this field becomes a density: charge times scale over the node's
        measure. boundary says how a node on a side of the grid is measured -- Half (the default),
        the half a cell a deposit by linear weights onto a side leaves, which is the density the
        side has; Full, a whole cell's volume, which makes the sides read half of what they hold.
        On a Dirichlet side it says nothing to the solver -- the charge of the nodes a side holds
        is not read -- but what you read of the field is the density either way."""
        self.sim.call(C.psum_engine_deposit_to_density, self._ref(), geometry.value, boundary.value, scale)
        return self

    def at(self, *node):
        """What one node holds, one index per axis of the grid: a float for a scalar field, an
        array of quantity_size for a vector one. The runtime writes every number of the node
        into what it is given, so room for all of them is given here, as doubles: the port's
        out parameter is double* whatever the field's own scalar kind (a float field was not
        tried here, this build has none). On a device field that is a device operation,
        whatever the size."""
        if len(node) != self.dim:
            raise ValueError(f"this field has {self.dim} axes; {len(node)} indices given")
        value = (ctypes.c_double * self.quantity_size)()
        self.sim.call(C.psum_engine_field_get_node, self._ref(), _ints(node), value)
        return value[0] if self.quantity_size == 1 else np.array(value)

    def __getitem__(self, node):
        return self.at(*(node if isinstance(node, tuple) else (node,)))

    def __setitem__(self, node, value):
        """Set one node: a number for a scalar field, quantity_size numbers for a vector one.
        The whole field goes out and back, a mas file round trip, the runtime having no port that
        writes one node -- so fill and set_array are the cheap ways to set many."""
        node = node if isinstance(node, tuple) else (node,)
        if len(node) != self.dim:
            raise ValueError(f"this field has {self.dim} axes; {len(node)} indices given")
        if self.quantity_size > 1 and np.asarray(value, dtype=np.float64).shape != (self.quantity_size,):
            raise ValueError(f"a node of this field is {self.quantity_size} numbers; {value!r} given")
        values = self.array()
        values[node] = value
        return self.set_array(values)

    def array(self):
        """The whole field: an array of this field's shape for a scalar one, of that shape and
        one more axis of quantity_size for a vector one.

        One file round trip: the runtime writes the field out and the file's one block of numbers
        is the array. The runtime has no port that hands out a block of a field, and node by node
        is some 7 us a node, which a large field cannot afford."""
        return _block(self)

    def set_array(self, values):
        """Put an array into the whole field, in one file round trip: of the field's shape for a
        scalar one, of that shape and one axis of quantity_size for a vector one -- what array()
        hands out. The route is a mas file for now; the call is what a port of blocks will keep."""
        values = np.ascontiguousarray(values, dtype=np.float64)
        wanted = self.shape if self.quantity_size == 1 else self.shape + (self.quantity_size,)
        if values.shape != wanted:
            raise ValueError(f"this field wants an array of shape {wanted}; {values.shape} given")
        return self._call(C.psum_engine_field_set_block, _doubles(values))

    def _reduce(self, op):
        out = (ctypes.c_double * self.quantity_size)()
        self.sim.call(C.psum_engine_field_reduce, self._ref(), op, out)
        return out[0] if self.quantity_size == 1 else np.array(out)

    def sum(self):
        """The sum of what the nodes hold: a float for a scalar field, an array of a component each
        for a vector one."""
        return self._reduce(C.PSUM_REDUCE_SUM)

    def max(self):
        """The largest of what the nodes hold, a component each for a vector field."""
        return self._reduce(C.PSUM_REDUCE_MAX)

    def min(self):
        """The smallest of what the nodes hold, a component each for a vector field."""
        return self._reduce(C.PSUM_REDUCE_MIN)

    def integral(self, geometry=Geometry.Cartesian, *, boundary=Boundary.Half):
        """The field integrated over the grid: what a node holds times the cell it stands for, a
        side's node standing for half a cell by Boundary.Half (the default), as to_density has it.
        A float for a scalar field, an array of a component each for a vector one."""
        out = (ctypes.c_double * self.quantity_size)()
        self.sim.call(C.psum_engine_field_integral, self._ref(), geometry.value, boundary.value, out)
        return out[0] if self.quantity_size == 1 else np.array(out)

    def save(self, path):
        """Write the field as a mas file."""
        return self._call(C.psum_engine_field_save_mas, path)

    def load(self, path):
        """Become what a mas file holds, a file save() wrote: the field of that name. The field is
        looked up in the file by its name; the name and the rest of the descriptor have to be what
        the file says."""
        return self._call(C.psum_engine_field_load_mas, path)

    def plot(self, path, variable_names=None, time=0.0):
        """Write the field as a plot file: what the runtime writes for a viewer, the names of the
        variables it holds given to the file, and the time it is said to be of."""
        return self._call(C.psum_engine_field_plot, path, variable_names, time)

    def image(self, path=None, *, component=None, slice=None, average=None, limits=None, size=(640, 480), cmap="viridis",
              equal=False, outline=(), points=None, log=False, decades=None, anchor="most"):
        """The field as a picture, drawn here and not by the runtime: a line for a field of one dimension, a coloured map for
        one of two, and for one of three a map of what is looked at -- a slice, a plane through the grid (slice: the axis it
        lies across, and a place on it; through the middle without one), or the mean along an axis (average: the axis).
        One of the two, not both; neither is the slice through the middle of the last axis.

        A vector field shows one component of a node (component), or without one the size of the vector there. limits, a
        pair, fix the colours' low and high -- for pictures of one run to share, the range of the whole run's -- and have
        to hold the middle half of what is shown, or the call refuses: limits that leave it out make a picture of two
        colours. Without them the map runs over what is shown. size is the picture's in pixels.
        equal draws the two axes to scale -- a length of y as long as the same length of x, the map's box taking the
        shape of the grid's extent; without it the map fills its box, whatever the extent.
        log: the colours by orders of magnitude, that small values be told from nought and from one another.
        Of the values where all are above nought; otherwise of their size about nought, the scale linear
        within the least of them. The scale spans the limits -- the values' range, or limits as given -- or,
        with decades, that many orders of magnitude from the most there is down (anchor "most"), or from the
        least there is up (anchor "least"); what lies beyond is the end colour. The colour bar has five
        ticks, even in the scale's own measure. Not for a line: a line shows small values as it is.

        Where anything sits is fixed by the grid and the size alone: the numbers' range changes the colours and what the
        colour bar says, never where the axes and the bar are, so that the pictures of one grid lie side by side.

        outline: STL surfaces drawn over the map -- a Body, a Conductor, a Dielectric or a Material; an item may
        carry a name for a legend and a style, a dict of color, linewidth, alpha and
        linestyle for it alone: ("mirror", walls, {"color": "blue"}) -- in black without one (outline says the rest).
        Over a map of two dimensions, the lines where each meets the plane z = 0, where
        the particles are; over a slice, where it meets the slice's plane; over a mean along an axis, the outline of
        each seen along it. points: a Species, read, or a ParticleExport, its particles drawn as dots -- over a slice, those
        in the slice's cell alone. Neither is for a line.

        A path: the picture is written there, as a PNG. What comes back either way is the picture's pixels, an array of
        (height, width, 4), the rows from the top. matplotlib is wanted; nothing is displayed."""
        try:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
            from matplotlib.ticker import NullLocator
        except ImportError as why:
            raise ImportError("Field.image draws with matplotlib, which is not installed here: pip install matplotlib") from why
        values = self.array()
        shown_as = self.name
        if self.quantity_size != 1:
            if component is None:
                values, shown_as = np.sqrt((values ** 2).sum(axis=-1)), f"|{self.name}|"
            else:
                if not 0 <= component < self.quantity_size:
                    raise ValueError(f"component: one of 0..{self.quantity_size - 1} for this field, or None for the vector's size; {component!r} given")
                values, shown_as = values[..., component], f"{self.name}[{component}]"
        if self.dim < 3 and (slice is not None or average is not None):
            raise TypeError(f"slice and average say what of a field of three dimensions is shown; this field has {self.dim}")
        if self.dim == 1 and (outline or points is not None or log):
            raise TypeError("an outline, points or a logarithmic scale go with a map, a picture of two dimensions; this field has one")
        if decades is not None and not log:
            raise TypeError("decades says how far a logarithmic scale spans: give log too")
        if decades is not None and limits is not None:
            raise TypeError("the limits and decades each say the range of the colours: one of them, not both")
        if decades is not None and anchor not in ("most", "least"):
            raise ValueError(f"anchor is 'most' or 'least': where the decades are counted from; {anchor!r} given")
        if self.dim == 3:
            if slice is not None and average is not None:
                raise TypeError("a field of three dimensions is shown as a slice or as the mean along an axis: slice or average, not both")
            if average is not None:
                axis, what = _axis(average), "mean along"
            else:
                given = tuple(slice) if isinstance(slice, (tuple, list)) else (slice,)
                across, place = (given + (None, None))[:2]      # the axis it lies across, and a place on it; the middle without one
                axis = _axis(2 if across is None else across)
                what = "slice at"
            if axis >= self.dim:
                raise ValueError(f"this field has no axis {'xyz'[axis]}: it has {self.dim}")
            if average is None:
                where = self.axis_values(axis)
                place = len(where) // 2 if place is None else int(np.argmin(np.abs(where - place)))
                values = np.take(values, place, axis=axis)
            if average is not None:
                values = values.mean(axis=axis)
            kept = [a for a in range(3) if a != axis]
            what = f"{what} {'xyz'[axis]}"
            if average is None:
                stood = float(self.axis_values(axis)[place])
                if abs(stood) < 1e-9 * (self.grid.upper[axis] - self.grid.lower[axis]):   # a node's place, to the
                    stood = 0.0                                                           # node's own precision: not 2e-19 for the middle
                what += f" = {stood:+.3e}"
            plane = (axis, self.axis_values(axis)[place]) if average is None else None     # the slice's own plane
        else:
            kept, what, plane = list(range(self.dim)), "", (2, 0.0)          # a field of two dimensions lies in z = 0
        low, high = (float(values.min()), float(values.max())) if limits is None else (float(limits[0]), float(limits[1]))
        if limits is not None:
            quarter, three_quarters = (float(v) for v in np.percentile(values, [25, 75]))
            if not (low <= quarter and three_quarters <= high):
                raise ValueError(f"the limits {limits} leave the middle half of what is shown out: it runs over {values.min():+.3g} .. "
                                 f"{values.max():+.3g}, its middle half over {quarter:+.3g} .. {three_quarters:+.3g}; give limits that hold it, or none")
        if low == high and not log:                                # one value the whole map over: a range about it
            low, high = low - 1.0, high + 1.0
        norm, ticks = None, None                                    # the scale's norm and ticks, where logarithmic
        if log:                                                     # -- and logarithmic, a plain bar said so
            norm, ticks, low, high, said = _log_norm(values, low, high, decades, anchor)
            what += said
        figure = Figure(figsize=(size[0] / 100.0, size[1] / 100.0), dpi=100)
        FigureCanvasAgg(figure)
        figure.text(0.5, 0.955, "  ".join(t for t in (shown_as, what) if t), ha="center", va="center", fontsize=10)
        names = "xyz"
        axes = figure.add_axes([0.135, 0.14, 0.585, 0.72])     # where it sits: fixed, whatever the numbers are
        if len(kept) == 1:
            x = self.axis_values(kept[0])
            axes.plot(x, values, color="C0", linewidth=1.2)
            axes.set_xlim(x[0], x[-1])
            pad = 0.05 * (high - low)
            axes.set_ylim(low - pad, high + pad)
            axes.yaxis.set_major_formatter(_Fixed())
            axes.tick_params(axis="y", labelsize=8)
            axes.set_xlabel(names[kept[0]])
            axes.grid(True, color="0.88", linewidth=0.6)
        else:
            extent = (self.grid.lower[kept[0]], self.grid.upper[kept[0]], self.grid.lower[kept[1]], self.grid.upper[kept[1]])
            picture = axes.imshow(values.T, origin="lower", extent=extent, aspect="auto", cmap=cmap, norm=norm,
                                  vmin=None if norm is not None else low, vmax=None if norm is not None else high, interpolation="nearest")
            axes.set_xlabel(names[kept[0]])
            axes.set_ylabel(names[kept[1]])
            bar_axes = figure.add_axes([0.77, 0.14, 0.03, 0.72])   # beside the map; its labels end before the edge
            if equal:                                        # the map's box takes the extent's shape, about its middle, and
                axes.set_aspect("equal", adjustable="box")  # the colour bar is cut to the box's height
                axes.apply_aspect()
                box = axes.get_position()
                bar_axes.set_position([0.77, box.y0, 0.03, box.height])
            bar = figure.colorbar(picture, cax=bar_axes)
            bar.set_ticks(ticks if ticks is not None else [low + (high - low) * i / 4 for i in range(5)])
            bar.ax.yaxis.set_major_formatter(_Fixed())
            bar.ax.yaxis.set_minor_locator(NullLocator())         # the ticks between the ticks: none, on a scale least of all
            bar.ax.tick_params(labelsize=8)
            if outline:                                        # the surfaces, over the map: where they meet the plane shown
                _outline(axes, outline, plane=plane, axes_kept=(kept[0], kept[1]), mode="projection" if plane is None else "section")
            if points is not None:                             # the particles, over the map: a Species is read first
                where = np.asarray((points.read() if hasattr(points, "read") else points).positions)
                if plane is not None and self.dim == 3:
                    cell = (self.grid.upper[axis] - self.grid.lower[axis]) / self.shape[axis]
                    where = where[np.abs(where[:, axis] - plane[1]) <= cell]  # of a slice, those in its cell alone
                axes.scatter(where[:, kept[0]], where[:, kept[1]], s=3, color="0.15", linewidths=0, alpha=0.5, zorder=5)
        if path:
            figure.savefig(path, format="png", dpi=100)
        figure.canvas.draw()
        return np.asarray(figure.canvas.buffer_rgba()).copy()

    def axis_values(self, axis):
        """The coordinates of the nodes on one axis of the field's grid."""
        lower, upper, count = self.grid.lower[axis], self.grid.upper[axis], self.shape[axis]
        return lower + (upper - lower) * np.arange(count) / (count - 1) if count > 1 else np.array([lower])
