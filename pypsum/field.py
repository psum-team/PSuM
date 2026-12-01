"""Field: one of the objects an Engine holds. The layer is described in pypsum/__init__.py."""
import ctypes

import numpy as np

from . import capi as C
from ._common import _Object, _byref, _doubles, _ints, _ref
from .enums import Boundary, Geometry


def _block(field):
    """The numbers of the field as one array, in the port's block: nodes x quantity_size, the nodes in
    C order, the quantities of a node together (what a .mas content block holds)."""
    flat = np.zeros(int(np.prod(field.shape)) * field.quantity_size)
    field.sim.call(C.psum_engine_field_get_block, field._ref(), _doubles(flat))
    return flat.reshape(field.shape) if field.quantity_size == 1 else flat.reshape(field.shape + (field.quantity_size,))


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
        return self._call(C.psum_engine_field_add_field, self._ref_of(other))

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
