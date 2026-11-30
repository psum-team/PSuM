"""Field: one of the objects an Engine holds. The layer is described in pypsum/__init__.py."""
import ctypes
import itertools

import numpy as np

from . import capi as C
from ._common import _Object, _byref, _ints, _name


class Field(_Object):
    """A field: a scalar one (one number a node) or a vector one. Whether it lives on the device
    or on the host was said when it was made; the methods are the same either way."""

    def __init__(self, sim, name, status, invariants, described, grid):
        super().__init__(sim, name, status, invariants, described)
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

    def _call(self, on_device, on_host, *args):
        """The same operation through the device port or the host port, as this field is."""
        self.sim.call(on_device if self.on_device else on_host, self.name, *args)
        return self

    def fill(self, value):
        return self._call(C.psum_engine_field_fill, C.psum_engine_host_field_fill, value)

    def zero(self):
        return self._call(C.psum_engine_field_set_zero, C.psum_engine_host_field_set_zero)

    def add(self, value):
        return self._call(C.psum_engine_field_add, C.psum_engine_host_field_add, value)

    __iadd__ = add

    def copy_from(self, src):
        """Become a copy of another field, on whichever side this one is."""
        return self._call(C.psum_engine_field_copy, C.psum_engine_host_field_copy, _name(src))

    def add_field(self, other):
        return self._call(C.psum_engine_field_add_field, C.psum_engine_host_field_add_field, _name(other))

    def to_density(self, geometry, scale):
        self.sim.call(C.psum_engine_deposit_to_density, self.name, geometry.value, scale)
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
        port = C.psum_engine_field_get_node if self.on_device else C.psum_engine_host_field_get_node
        self.sim.call(port, self.name, _ints(node), value)
        return value[0] if self.quantity_size == 1 else np.array(value)

    def __getitem__(self, node):
        return self.at(*(node if isinstance(node, tuple) else (node,)))

    def array(self):
        """The whole field: an array of this field's shape for a scalar one, of that shape and
        one more axis for a vector one.

        The runtime has no port that hands out a block of a field. A host field is read node by
        node, which is cheap. A device field is first copied to a host field of the same grid and
        the same kind, because on the device every node read is a device operation."""
        counts = self.shape
        if self.on_device:
            with self.sim._scratch_field(self.grid, self.quantity_size, self.scalar_kind) as host:
                host.copy_from(self)
                return host.array()
        whole = np.array([self.at(*node) for node in itertools.product(*(range(n) for n in counts))], dtype=np.float64)
        return whole.reshape(counts) if self.quantity_size == 1 else whole.reshape(counts + (self.quantity_size,))

    def save(self, path):
        """Write the field as a mas file."""
        return self._call(C.psum_engine_field_save_mas, C.psum_engine_host_field_save_mas, path)
