"""Scalar: one of the objects an Engine holds. The layer is described in pypsum/__init__.py."""
import ctypes

from . import capi as C
from ._common import _KINDS, _Object, _byref, _fits


class Scalar(_Object):
    """A scalar the engine holds: a name, a kind, a value. Engine.scalar makes int and float
    ones and conductor() a double; a scalar of any of the twelve kinds can be taken by name."""

    def __init__(self, sim, desc, status):
        self._kind = int(desc.kind)
        named = _KINDS[self._kind][2] if self._kind in _KINDS else "an unknown kind"
        as_python = {C.PSUM_SCALAR_INT: int, C.PSUM_SCALAR_DOUBLE: float}.get(self._kind, self._kind)
        super().__init__(sim, desc, status, {"kind": as_python}, f"scalar '{desc.name.decode()}': {named}")

    @property
    def kind(self):
        """The kind as the runtime numbers it (SCALAR_INT, SCALAR_DOUBLE, ...)."""
        return self._kind

    def get(self):
        """The value as a Python value of its kind: an int, a float, a bool, or one character."""
        if self._kind in (C.PSUM_SCALAR_DOUBLE, C.PSUM_SCALAR_INT):
            value = ctypes.c_double() if self._kind == C.PSUM_SCALAR_DOUBLE else ctypes.c_int()
            self.sim.call(C.psum_engine_scalar_get_double if self._kind == C.PSUM_SCALAR_DOUBLE else C.psum_engine_scalar_get_int,
                          self._ref(), _byref(value))
            return value.value
        value = C.psum_scalar_value()
        self.sim.call(C.psum_engine_scalar_get, self._ref(), _byref(value))
        got = getattr(value, _KINDS[self._kind][0])
        return got.decode() if self._kind == C.PSUM_SCALAR_CHAR else bool(got) if self._kind == C.PSUM_SCALAR_BOOL else got

    def set(self, value):
        """The value. It must fit the scalar's kind: a bool only for a bool scalar, a number in
        range for the others; a char scalar is not set through this layer. This never makes a
        scalar."""
        kind = self._kind
        if kind not in _KINDS:
            raise TypeError(f"scalar '{self.name}': a scalar of kind {kind} has no value here")
        if kind == C.PSUM_SCALAR_CHAR:
            raise TypeError(f"scalar '{self.name}' is a char scalar: this layer sets no char scalar")
        member, wants, named = _KINDS[kind]
        a_number = isinstance(value, wants) or (kind in (C.PSUM_SCALAR_DOUBLE, C.PSUM_SCALAR_FLOAT) and isinstance(value, int))
        if isinstance(value, bool) != (kind == C.PSUM_SCALAR_BOOL) or not a_number:
            raise TypeError(f"scalar '{self.name}' is a {named} scalar: the value must be {named}")
        if kind == C.PSUM_SCALAR_DOUBLE:
            self.sim.call(C.psum_engine_scalar_set_double, self._ref(), float(value))
        elif kind == C.PSUM_SCALAR_INT:
            self.sim.call(C.psum_engine_scalar_set_int, self._ref(), _fits(value, named, self.name))
        elif kind == C.PSUM_SCALAR_BOOL:
            self._set_union("b", int(value))
        elif kind == C.PSUM_SCALAR_CHAR:
            if len(value) != 1 or ord(value) > 127:
                raise ValueError(f"scalar '{self.name}': the character must be one ASCII character")
            self._set_union("c", value.encode("ascii"))
        elif kind == C.PSUM_SCALAR_FLOAT:
            self._set_union(member, float(value))
        else:
            self._set_union(member, _fits(value, named, self.name))
        return self

    def _set_union(self, member, number):
        """Through the port of any kind: the member of the kind, the rest of the union 0."""
        value = C.psum_scalar_value()
        setattr(value, member, number)
        self.sim.call(C.psum_engine_scalar_set, self._ref(), _byref(value))
