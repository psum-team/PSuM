"""Engine: the runtime through objects. The layer it makes with the other classes is described in pypsum/__init__.py."""
import contextlib
import os
import tempfile
import threading

import numpy as np

from . import capi as C
from ._common import _b, _byref, _name, _text
from .errors import PsumError
from .grid import Grid
from .field import Field
from .species import Species
from .particle_vector import ParticleVector
from .scalar import Scalar
from .poisson import Poisson


class Engine:
    """The runtime through objects.

    ``engine`` is the runtime's handle, what the ports of pypsum.capi take; ``call`` is one of
    those ports on this engine with the code turned into an exception.

    Failures. A call that fails raises PsumError: the code it gave and what the runtime said of
    it. The runtime keeps its account of a failure on the engine until the account is taken, and
    adds a line behind one left untaken. This layer takes the account when it raises, so through
    it the engine never holds one, and every exception carries its failure. 

    Threads. The runtime takes one call at a time on an engine and locks nothing itself: every
    call of this layer goes through ``call``, which holds the engine's lock across the port and
    the taking of the account. Several threads may share an Engine of this layer."""

    def __init__(self):
        self.engine = C.psum_engine_create()      # the runtime's handle
        if not self.engine:
            raise RuntimeError("psum_engine_create returned null")
        self._lock = threading.RLock()            # the runtime takes one call at a time on an engine
        self._templates = tempfile.TemporaryDirectory(prefix="pypsum_")   # where the runtime's prototypes are written
        self._host_of = {}                        # a host field per grid, to read device fields through

    handle = property(lambda s: s.engine)

    def __del__(self):
        engine, self.engine = getattr(self, "engine", None), None
        if engine:
            try:
                C.psum_engine_destroy(engine)
            except Exception:                     # the interpreter may be going down
                pass

    # ---- the one place a code becomes an exception ----
    def call(self, port, *args):
        """A port of pypsum.capi on this engine. Its code comes back if it is PSUM_OK; any other
        raises PsumError, carrying the code and what the runtime said of it -- taken off the
        engine, so that the exception holds exactly its own failure and the engine none of it."""
        with self._lock:                          # ctypes lets the GIL go for the duration of a C call
            code = port(self.engine, *args)
            if code == C.PSUM_OK:
                return code
            _, notes = self._take_failure()
        raise PsumError(code, notes)

    def _take_failure(self):
        """What the engine holds of a failure, taken whole and given back at once: (the status,
        the notes). The engine's lock is held by whoever calls this."""
        failure = C.psum_failure()
        if C.psum_engine_last_error_take(self.engine, _byref(failure)) != C.PSUM_OK:
            return C.PSUM_OK, []
        had = (failure.status, [failure.notes[i].decode(errors="replace") for i in range(failure.count)])
        C.psum_engine_last_error_release(self.engine, _byref(failure))
        return had

    def _create(self, port, *args, descriptor):
        """A create port, the descriptor it fills given last. PSUM_OK; or PSUM_ERR_EXISTS when an
        identical object is there already: that code comes back, and the object is the one that
        exists. Anything else raises."""
        with self._lock:
            code = port(self.engine, *args, _byref(descriptor))
            if code == C.PSUM_OK:
                return code
            _, notes = self._take_failure()      # the runtime leaves a note on every non-zero code, EXISTS too:
            if code == C.PSUM_ERR_EXISTS:        # the object's status says it; the engine's account is let go
                return code
        raise PsumError(code, notes)

    # ---- what the engine holds ----
    def grid(self, name, lower, upper, cells):
        """A grid: its name, its box, its cells on each axis."""
        lower, upper, cells = (np.asarray(a, dtype=np.float64).reshape(-1) for a in (lower, upper, cells))
        dim = len(lower)
        if not 1 <= dim <= 3 or len(upper) != dim or len(cells) != dim:
            raise ValueError(f"lower, upper and cells must have one entry per axis, 1 to 3 axes; {dim}, {len(upper)} and {len(cells)} given")
        if (cells != np.floor(cells)).any():
            raise ValueError("cells must hold whole numbers")
        d = C.psum_obj_grid_desc()
        d.name, d.dim = _b(name), dim
        d.lower[:], d.upper[:] = lower.tolist() + [0.0] * (3 - dim), upper.tolist() + [0.0] * (3 - dim)
        d.node_count[:] = [int(n) for n in cells] + [0] * (3 - dim)
        status = self._create(C.psum_engine_grid_create, descriptor=d)
        return Grid(self, name, status, {"dim": d.dim, "lower": np.array(d.lower), "upper": np.array(d.upper), "node_count": np.array(d.node_count)},
                    f"grid '{name}': dim={d.dim}")

    def field(self, name, grid, on_device=True, quantity_size=1, scalar_kind=C.PSUM_SCALAR_DOUBLE):
        """A field on a grid, on the device (the usual) or on the host. quantity_size: 1 for a
        scalar field, 2 or 3 for a vector one (a one-dimensional grid takes 1 only).
        scalar_kind: PSUM_SCALAR_DOUBLE, or PSUM_SCALAR_FLOAT where the build has float fields."""
        d = C.psum_obj_field_desc()
        status = self._create(C.psum_engine_field_create_on_grid, name, _name(grid), int(quantity_size), int(scalar_kind), 1 if on_device else 0, descriptor=d)
        invariants = {"dim": d.dim, "on_device": d.on_device, "quantity_size": d.quantity_size, "scalar_kind": d.scalar_kind,
                      "lower": np.array(d.lower), "upper": np.array(d.upper), "node_counts": np.array(d.node_counts)}
        return Field(self, name, status, invariants, f"field '{name}': dim={d.dim}, quantity_size={d.quantity_size}, on_device={d.on_device}", grid)

    def species(self, name, dim, mass=None, charge=None, weight=None):
        """A particle species. Its own mass, charge and weight are what a push or a deposit
        uses when the call gives none."""
        d = C.psum_obj_species_desc()
        d.name, d.dim = _b(name), dim
        d.has_global_mass, d.global_mass = mass is not None, 0.0 if mass is None else mass
        d.has_global_charge, d.global_charge = charge is not None, 0.0 if charge is None else charge
        d.has_global_weight, d.global_weight = weight is not None, 0.0 if weight is None else weight
        status = self._create(C.psum_engine_particles_create, descriptor=d)
        return Species(self, name, status,
                       {"dim": d.dim, "mass": d.global_mass if d.has_global_mass else None, "charge": d.global_charge if d.has_global_charge else None,
                        "weight": d.global_weight if d.has_global_weight else None}, f"species '{name}': dim={d.dim}")

    def scalar(self, name, kind=int):
        """A scalar the engine holds, starting at 0: int or float, or one of the runtime's kinds by its number."""
        d = C.psum_obj_scalar_desc()
        d.name, d.kind = _b(name), int({int: C.PSUM_SCALAR_INT, float: C.PSUM_SCALAR_DOUBLE}.get(kind, kind))
        status = self._create(C.psum_engine_scalar_create, descriptor=d)
        return Scalar(self, name, status, d.kind)

    def particle_vector(self, name, dim):
        """A particle vector the engine holds, to be loaded from a file and inserted into a species."""
        d = C.psum_obj_particle_vector_desc()
        d.name, d.dim = _b(name), dim
        status = self._create(C.psum_engine_particle_vector_create, descriptor=d)
        return ParticleVector(self, name, status, {"dim": d.dim}, f"particle vector '{name}': dim={d.dim}")

    def poisson(self, kind, grid, *edges, **what):
        """A Poisson slot: the kind, the grid, then what each face does, in the order the
        runtime numbers them (one dimension: left, right; two: north, south, east, west;
        three: xpos, xneg, ypos, yneg, zpos, zneg). Then the backend, the permittivity and
        the bodies: see Poisson."""
        return Poisson(self, kind, grid, edges, **what)

    def steps(self, n, start=0):
        """start, start + 1, ...: a loop to iterate, wrap in a progress bar, or leave. It reads nothing."""
        yield from range(start, start + n)

    # ---- names of their own ----
    def conductor(self, name):
        """The scalar holding a conductor's potential: the engine's double under that name."""
        d = C.psum_obj_scalar_desc()
        self.call(C.psum_engine_scalar_desc_get, name, _byref(d))
        return Scalar(self, name, C.PSUM_OK, d.kind)

    def particle_vector_template(self, dim):
        """The runtime's model of a particle-vector file: the properties this build's particles
        carry, each shaped (count, dim, 1). Written afresh; the path is where."""
        path = os.path.join(self._templates.name, f"vector_template_{dim}.mas")
        self.call(C.psum_engine_particle_vector_mas_prototype, dim, path)
        return path

    def particle_vector_layout(self, dim):
        """What a particle of this build carries, read from the runtime's model of a
        particle-vector file: for each property its name, its type as a mas file names it
        ("double", "int64", ...), and its shape for one particle, the count in front left
        out. A file for ParticleVector.load holds one block a property, named
        <vector>.<property>, shaped (count,) + that shape. Needs MasFile, as every reading
        of a mas file does."""
        mas_file = self._mas_file()
        reader = mas_file(self.particle_vector_template(dim))
        return [{"property": block["name"].split(".", 1)[1], "type": block["type"], "shape": tuple(block["shape"][1:])}
                for block in reader.get_info()]

    def particle_template(self, dim):
        """The runtime's model of a one-particle file."""
        path = os.path.join(self._templates.name, f"particle_template_{dim}.mas")
        self.call(C.psum_engine_particle_mas_prototype, dim, path)
        return path

    def last_error(self):
        """What the engine still holds of a failure: {"status": the code of the most recent call
        that failed, "message": every note, the oldest first, "; " between them}. Changes nothing.
        Through this layer nothing stays on the engine -- a failed call raises and takes its
        failure with it -- so this tells of failures made with pypsum.capi on sim.engine directly."""
        failure = C.psum_error()
        self.call(C.psum_engine_last_error, _byref(failure))
        return {"status": failure.status, "message": _text(failure.message)}

    def take_failure(self):
        """What the engine still holds of a failure, taken whole so that the engine forgets it:
        (the status, the notes). The one way to clear it; after it, last_error() is all zeroes."""
        with self._lock:
            return self._take_failure()

    def queue_info(self):
        """The queue the engine works on: device, vendor and platform by name; kind, 0 host,
        1 CPU, 2 GPU, 3 accelerator; in_order, 1 when kernels on it run in order."""
        info = C.psum_queue_info()
        self.call(C.psum_engine_queue_info, _byref(info))
        return {"device": _text(info.device), "vendor": _text(info.vendor), "platform": _text(info.platform),
                "kind": int(info.kind), "in_order": int(info.in_order)}

    def universe_info(self):
        info = C.psum_universe_info()
        self.call(C.psum_engine_universe_info, _byref(info))
        return {key: int(getattr(info, key)) for key, _ in info._fields_}

    # ---- for the objects of this layer ----
    @contextlib.contextmanager
    def _scratch_field(self, grid, quantity_size=1, scalar_kind=C.PSUM_SCALAR_DOUBLE):
        """A host field of this grid and this kind, to read a device field through: one each, reused."""
        key = (grid.name, quantity_size, scalar_kind)
        if key not in self._host_of:
            kind = "" if (quantity_size, scalar_kind) == (1, C.PSUM_SCALAR_DOUBLE) else f"_q{quantity_size}_k{scalar_kind}"
            self._host_of[key] = self.field(f"_pypsum_host_of_{grid.name}{kind}", grid, on_device=False, quantity_size=quantity_size, scalar_kind=scalar_kind)
        yield self._host_of[key]

    def _mas_file(self):
        """MasFile, the writer of particle files: a module of its own, built on its own."""
        from . import mas_file_py
        return mas_file_py.MasFile
