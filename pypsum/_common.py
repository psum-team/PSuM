"""What the classes of the layer a user writes against share: their base, and how a Python value becomes what a port takes."""
import ctypes

import numpy as np

from . import capi as C


_byref = ctypes.byref
_NOT_GIVEN = float("nan")       # a particle constant a call leaves out: the runtime reads NaN as "the species' own"


# a scalar kind: the member of psum_scalar_value that holds it, what a value must be, the kind's name
_KINDS = {C.PSUM_SCALAR_DOUBLE: ("f64", float, "double"), C.PSUM_SCALAR_FLOAT: ("f32", float, "float"),
          C.PSUM_SCALAR_INT: ("i32", int, "int"), C.PSUM_SCALAR_INT64: ("i64", int, "int64"),
          C.PSUM_SCALAR_UINT64: ("u64", int, "uint64"), C.PSUM_SCALAR_UINT32: ("u32", int, "uint32"),
          C.PSUM_SCALAR_INT16: ("i16", int, "int16"), C.PSUM_SCALAR_UINT16: ("u16", int, "uint16"),
          C.PSUM_SCALAR_INT8: ("i8", int, "int8"), C.PSUM_SCALAR_UINT8: ("u8", int, "uint8"),
          C.PSUM_SCALAR_BOOL: ("b", bool, "bool"), C.PSUM_SCALAR_CHAR: ("c", bytes, "char")}


# what a kind's C type can hold
_RANGES = {"int": (-2 ** 31, 2 ** 31 - 1), "int64": (-2 ** 63, 2 ** 63 - 1), "uint64": (0, 2 ** 64 - 1),
           "uint32": (0, 2 ** 32 - 1), "int16": (-2 ** 15, 2 ** 15 - 1), "uint16": (0, 2 ** 16 - 1),
           "int8": (-128, 127), "uint8": (0, 255)}


def _ref(x, sim=None, port=None, desc=None):
    """What the ports take for an object of the runtime: a pointer to its descriptor, good for
    an argument and for a descriptor's field alike. An object of this layer carries its
    descriptor; a name is looked up, through the desc_get port given."""
    if not isinstance(x, str):
        return ctypes.pointer(x._desc)
    looked = desc()
    sim.call(port, x, _byref(looked))
    return ctypes.pointer(looked)


def _b(s):
    """A name as a descriptor carries it."""
    return None if s is None else s.encode() if isinstance(s, str) else s


def _text(raw):
    """What the runtime wrote into a char[N], as a str."""
    return raw.decode(errors="replace").split("\0", 1)[0] if raw else ""


def _doubles(a):
    """A float64 array as the double* a port takes, zero copy. The pointer keeps the array alive,
    a converted copy included: what is given may be a temporary."""
    return np.ascontiguousarray(a, dtype=np.float64).ctypes.data_as(C.P(ctypes.c_double))


def _ints(a):
    """Ints as the const int* a port takes."""
    return (ctypes.c_int * len(a))(*[int(x) for x in a])


def _batch(a, n):
    """What the runtime takes for a batch: (n, dim) doubles."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(n, -1)
    if a.shape[0] != n:
        raise ValueError(f"{a.shape[0]} rows where there are {n} particles")
    return np.ascontiguousarray(a)


def _body(body):
    """A body for a Poisson setup: its STL file, or (file, scale, translate) as the runtime takes it."""
    return (body, 1.0, None) if isinstance(body, str) else tuple(body)


def _fits(value, named, name):
    """An integer as the kind's C type can hold it; one that does not fit is refused here."""
    low, high = _RANGES[named]
    if not low <= value <= high:
        raise ValueError(f"scalar '{name}': the value does not fit {named}")
    return int(value)


class _Object:
    """Something the engine holds. Its descriptor is its handle: the one the runtime returned
    when it was made, or gives by ``desc_get``; every call carries it. ``invariants()`` is what
    the runtime said of it then, and ``status`` the code it gave."""

    def __init__(self, sim, desc, status, invariants, described):
        self.sim, self._desc, self.status = sim, desc, status
        self.name = desc.name.decode()
        self._invariants, self._described = invariants, described

    def _ref(self):
        """A pointer to this object's descriptor: what the ports address it by."""
        return ctypes.pointer(self._desc)

    def invariants(self):
        return dict(self._invariants)

    def __repr__(self):
        return f"<{type(self).__name__} {self._described}>"
