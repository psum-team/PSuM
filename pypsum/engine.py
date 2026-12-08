"""Engine: the runtime through objects. The layer it makes with the other classes is described in pypsum/__init__.py."""
import ctypes
import os
import tempfile
import threading

import numpy as np

from . import capi as C
from ._common import _b, _byref, _ref, _text
from .conductor import Conductor
from .dielectric import Dielectric
from .material import Material
from .enums import EDGES, Mapping, Population
from .errors import PsumError
from .grid import Grid
from .field import Field
from .species import Species
from .particle_vector import ParticleVector
from .scalar import Scalar
from .poisson import Poisson


def _scratch_root():
    """Where an engine's temporary files go: TMPDIR when it says; else /dev/shm, a file round trip
    through memory being some 1.2 to 2.4 times as fast, when there is one with a gigabyte to go on
    with; else whatever tempfile picks. The engine's directory is removed with the engine."""
    told = os.environ.get("TMPDIR")
    if told:
        return told
    try:
        space = os.statvfs("/dev/shm")
        if space.f_bavail * space.f_frsize >= 1 << 30:
            return "/dev/shm"
    except OSError:
        pass
    return None                                          # the choice of tempfile


class Engine:
    """The runtime through objects.

    ``engine`` is the runtime's handle, what the ports of pypsum.capi take; ``call`` is one of
    those ports on this engine with the code turned into an exception.

    Failures. A call that fails raises PsumError: the code it gave and what the runtime said of
    it. The runtime keeps its account of a failure on the engine until the account is taken, and
    adds a line behind one left untaken. This layer takes the account when it raises, so through
    it the engine never holds one, and every exception carries exactly its own failure. The
    account is taken with psum_engine_last_error_take and given back with
    psum_engine_last_error_release, at once: the notes in an exception are copies. A create that
    finds the object there already is not a failure here -- the object comes back with its
    status -- and the account the runtime left of it is taken and let go in the same way.

    Threads. The runtime takes one call at a time on an engine and locks nothing itself: every
    call of this layer goes through ``call``, which holds the engine's lock across the port and
    the taking of the account. Several threads may share an Engine of this layer; with
    pypsum.capi on ``engine`` directly they must take one call at a time themselves."""

    def __init__(self, _engine=None):
        self.engine = _engine or C.psum_engine_create()      # the runtime's handle: given by restore, or made here
        if not self.engine:
            raise RuntimeError("psum_engine_create returned null")
        self._lock = threading.RLock()            # the runtime takes one call at a time on an engine
        self._templates = tempfile.TemporaryDirectory(prefix="pypsum_", dir=_scratch_root())   # the prototypes and the scratch files
        self._properties = None                   # what the universe binds to its particles: asked once
        self._scratch_count = 0                   # how many scratch files of this engine have been made
        self._poisson_of = {}                     # a pair of fields per grid and side, for a solve across sides
        self._populations = {}                    # the populations registered, kept until the particle boundary is made
        self._registered = []                     # the species the runtime has as populations, once the boundary is made
        self._boundary = None                     # the particle boundary's materials, from particle_boundary() until the
        self._boundary_built = False              # runtime has them; the populations go to the runtime first, once

    handle = property(lambda s: s.engine)

    def __del__(self):
        engine, self.engine = getattr(self, "engine", None), None
        if engine:
            try:
                C.psum_engine_destroy(engine)
            except Exception:                     # the interpreter may be going down
                pass
        templates, self._templates = getattr(self, "_templates", None), None
        if templates is not None:                  # the scratch and template files of this engine go too
            try:
                templates.cleanup()
            except Exception:
                pass

    # ---- the one place a code becomes an exception ----
    _PUSH_PORTS = ()                            # set below: the ports that move or read particles in a way a push does

    def call(self, port, *args):
        """A port of pypsum.capi on this engine. Its code comes back if it is PSUM_OK; any other
        raises PsumError, carrying the code and what the runtime said of it -- taken off the
        engine, so that the exception holds exactly its own failure and the engine none of it."""
        if self._boundary is not None and not self._boundary_built and port in Engine._PUSH_PORTS:
            raise RuntimeError("the particle boundary is given but not made: its populations are not registered yet -- "
                               "population_register({species: Population...}) -- and a push now would go free of every surface")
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

    def _create(self, port, descriptor, *args):
        """A create port: the descriptor is given first and comes back authentic. PSUM_OK; or
        PSUM_ERR_EXISTS when an identical object is there already: that code comes back, and the
        object is the one that exists. Anything else raises."""
        with self._lock:
            code = port(self.engine, _byref(descriptor), *args)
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
        d.cell_count[:] = [int(n) for n in cells] + [0] * (3 - dim)
        status = self._create(C.psum_engine_grid_create, d)
        return self._grid(d, status)

    def field(self, name, grid, on_device=True, quantity_size=1, scalar_kind=C.PSUM_SCALAR_DOUBLE):
        """A field on a grid, on the device (the usual) or on the host. quantity_size: 1 for a
        scalar field, 2 or 3 for a vector one (a one-dimensional grid takes 1 only).
        scalar_kind: PSUM_SCALAR_DOUBLE, or PSUM_SCALAR_FLOAT where the build has float fields."""
        d = C.psum_obj_field_desc()
        d.name, d.on_device, d.quantity_size, d.scalar_kind = _b(name), 1 if on_device else 0, int(quantity_size), int(scalar_kind)
        status = self._create(C.psum_engine_field_create, d, _ref(grid))
        return self._field(d, grid, status)

    def species(self, name, dim, mass=None, charge=None, weight=None):
        """A particle species. Its own mass, charge and weight are what a push or a deposit
        uses when the call gives none."""
        d = C.psum_obj_species_desc()
        d.name, d.dim = _b(name), dim
        d.has_global_mass, d.global_mass = mass is not None, 0.0 if mass is None else mass
        d.has_global_charge, d.global_charge = charge is not None, 0.0 if charge is None else charge
        d.has_global_weight, d.global_weight = weight is not None, 0.0 if weight is None else weight
        status = self._create(C.psum_engine_particles_create, d)
        return self._species(d, status)

    def scalar(self, name, kind=int):
        """A scalar the engine holds, starting at 0: int or float, or one of the runtime's kinds by its number."""
        d = C.psum_obj_scalar_desc()
        d.name, d.kind = _b(name), int({int: C.PSUM_SCALAR_INT, float: C.PSUM_SCALAR_DOUBLE}.get(kind, kind))
        status = self._create(C.psum_engine_scalar_create, d)
        return self._scalar(d, status)

    def particle_vector(self, name, dim):
        """A particle vector the engine holds, to be loaded from a file and inserted into a species."""
        d = C.psum_obj_particle_vector_desc()
        d.name, d.dim = _b(name), dim
        status = self._create(C.psum_engine_particle_vector_create, d)
        return self._vector(d, status)

    def particle_boundary(self, materials):
        """The engine's one particle boundary: the surfaces, each a Material with what it does to what meets it. A push
        deals every registered species' particle that meets one as the material has it; population_register says which
        species, as what. The runtime takes the populations first, and once; this layer keeps what is given of either
        until both are, and makes the boundary then -- so that the two may come in either order. Until the boundary is
        made no push goes: it would go free of every surface. Once made, nothing of it changes; the materials are the
        engine's from then, and their collected, reset and recorded ask them."""
        if self._boundary_built:
            raise RuntimeError("the engine has a particle boundary already: one per engine")
        materials = list(materials)
        for material in materials:
            if not isinstance(material, Material):
                raise TypeError(f"a material is a Material -- pypsum.Material(kind, body); {material!r} given")
        self._boundary = materials
        self._make_particle_boundary()
        return materials

    def _make_particle_boundary(self):
        """The boundary, once its materials and its populations both are given: the populations go to the runtime
        first, all of them in one call, and the boundary after."""
        materials = self._boundary
        if materials is None or self._boundary_built or not self._populations:
            return
        self._register()
        d = C.psum_opt_particle_boundary_set_desc()
        stls = (C.psum_opt_stl_geometry * len(materials))()
        for slot, material in zip(stls, materials):
            slot.file, slot.scale = _b(material.body.file), material.body.scale
            if material.body.translate is not None:
                slot.translate = (ctypes.c_double * len(material.body.translate))(*material.body.translate)
        d.stls = C.psum_opt_stl_geometries(stls, len(materials))
        array = (C.psum_opt_material_desc * len(materials))()
        for i, (slot, material) in enumerate(zip(array, materials)):
            slot.kind, slot.diffuse_policy = material.kind.value, material.diffuse.value
            slot.wall_temperature_name, slot.wall_temperature = material.wall_temperature
            slot.voltage_threshold_name, slot.voltage_threshold = material.voltage_threshold
            slot.stl = i
            slot.record_vector, slot.charge_field = _b(material.record_vector), _b(material.charge_field)
        d.materials, d.material_count = array, len(materials)
        self.call(C.psum_engine_particle_boundary_init, _byref(d))     # all the descriptor points to lives until here
        self._boundary_built = True
        for i, material in enumerate(materials):
            material.sim, material.index = self, i

    def _register(self):
        """What is registered so far goes to the runtime, in one call; a species twice is the runtime's to refuse."""
        items = list(self._populations.items())
        taken = (C.psum_obj_species_desc * len(items))(*[species._desc for species, _ in items])
        kinds = (ctypes.c_int * len(items))(*[population.value for _, population in items])
        self.call(C.psum_engine_population_register, taken, kinds, len(items))
        self._registered.extend(species for species, _ in items)
        self._populations = {}

    def population_register(self, populations):
        """The species a push deals with the particle boundary, each as a population: {species: Population}. The
        species are the engine's already, species() having made them; the one registered as Population.Atom is where
        the atoms off a wall go. Kept until the boundary's materials are given too -- particle_boundary -- when the
        boundary is made; given after those, the boundary is made here and now. A species is registered once; more
        after the boundary is made is the runtime's to take or refuse."""
        populations = dict(populations)
        for species, population in populations.items():
            if not isinstance(population, Population):
                raise TypeError(f"a population is a Population; {population!r} given for {species!r}")
            if any(species is had for had in self._populations) or any(species is had for had in self._registered):
                raise TypeError(f"the species {species.name!r} is registered twice")
        self._populations.update(populations)
        if self._boundary is None:
            return self
        if self._boundary_built:
            try:
                self._register()
            except Exception:
                for species in populations:
                    self._populations.pop(species, None)
                raise
        else:
            self._make_particle_boundary()
        return self

    def poisson(self, kind, grid, *, edges, backend=None, options=None, epsilon=8.854e-12, conductors=(),
                dielectrics=(), mapping=Mapping.Slice, slice_z=0.0, robin_center=None):
        """A Poisson slot: the kind, the grid, and what each face does -- edges, a dict of the face's
        name to its condition, one entry a face: left and right in one dimension, north, south, east
        and west in two, xpos, xneg, ypos, yneg, zpos and zneg in three; the names set_edge takes.
        A face's entry is its condition, or the condition and the value it is held at, a tuple:
        {"west": BC.Dirichlet, "east": (BC.Dirichlet, 1.0)} -- the value can change after, with
        set_edge. Then the setup, as Poisson takes it: the backend, the permittivity outside the
        bodies, the conductors -- Conductor, a body held at a potential -- and the dielectrics,
        Dielectric, a body of a permittivity; each carries its own body, an STL put in space.

        backend is the solver's: None for the runtime's own choice, or a name -- native,
        sycl_multigrid_gpu, sycl_multigrid32f_gpu, eigen_multigrid_cpu, cuda_sparselu_gpu. options is
        the backend's own, a string of a keyword and its value, a space between: for the multigrid
        backends "I nx J ny K nz depth d max_cycles n pre_relax a post_relax b" -- I, J, K the grid's
        node counts, which the multigrid backends want and, wrongly told, die on; depth the levels
        down to the coarsest, fewer than the default when the coarsest would be too small; max_cycles,
        pre_relax and post_relax as their names say. For a 3d grid with bodies, depth is best at the
        least that keeps the coarsest level under 8192 nodes."""
        if not isinstance(edges, dict):
            raise TypeError("edges is a dict of face name to what the face does, e.g. {'west': BC.Dirichlet, ...}")
        wanted = EDGES[grid.dim]
        unknown = set(edges) - set(wanted)
        if unknown:
            raise TypeError(f"a {grid.dim}d grid has the faces {', '.join(wanted)}; {', '.join(sorted(unknown))} is not one")
        missing = set(wanted) - set(edges)
        if missing:
            raise TypeError(f"a {grid.dim}d grid wants a condition for each face; {', '.join(sorted(missing))} left out")
        conditions, values = {}, {}
        for face in wanted:                                   # a condition, or a condition and its value
            entry = edges[face]
            if isinstance(entry, tuple):
                if len(entry) != 2:
                    raise TypeError(f"{face}: a condition, or the condition and the value it is held at; {entry!r} given")
                conditions[face], values[face] = entry
            else:
                conditions[face] = entry
        slot = Poisson(self, kind, grid, [conditions[face] for face in wanted], backend=backend, options=options,
                       epsilon=epsilon, conductors=conductors, dielectrics=dielectrics,
                       mapping=mapping, slice_z=slice_z, robin_center=robin_center)
        for face, value in values.items():
            slot.set_edge(face, value)
        return slot

    def steps(self, n, start=0):
        """start, start + 1, ...: a loop to iterate, wrap in a progress bar, or leave. It reads nothing."""
        yield from range(start, start + n)

    # ---- what the engine holds already, by name: an engine restored from a file, a conductor ----
    def grid_of(self, name):
        """The grid called name, as the engine holds it."""
        return self._grid(self._taken(C.psum_engine_grid_desc_get, C.psum_obj_grid_desc(), name), C.PSUM_OK)

    def field_of(self, name, grid=None):
        """The field called name, as the engine holds it. grid: its grid, when known -- a device
        field is read whole through a host field of its grid, and without the grid it is read
        where it is, a device operation a node."""
        return self._field(self._taken(C.psum_engine_field_desc_get, C.psum_obj_field_desc(), name), grid, C.PSUM_OK)

    def species_of(self, name):
        """The species called name, as the engine holds it."""
        return self._species(self._taken(C.psum_engine_species_desc_get, C.psum_obj_species_desc(), name), C.PSUM_OK)

    def scalar_of(self, name):
        """The scalar called name, of any of the twelve kinds, as the engine holds it."""
        return self._scalar(self._taken(C.psum_engine_scalar_desc_get, C.psum_obj_scalar_desc(), name), C.PSUM_OK)

    def particle_vector_of(self, name):
        """The particle vector called name, as the engine holds it."""
        return self._vector(self._taken(C.psum_engine_particle_vector_desc_get, C.psum_obj_particle_vector_desc(), name), C.PSUM_OK)

    def conductor(self, name):
        """The scalar holding a conductor's potential: the engine's double under that name."""
        return self.scalar_of(name)

    def save(self, path):
        """The engine as a mas file: every object it holds (grids, fields, species, scalars, ...)."""
        self.call(C.psum_engine_save, path)

    @classmethod
    def restore(cls, path):
        """An engine made from what save() wrote into a file, the other way than Engine(): it
        holds what the engine that saved held. The file has to be one save() wrote: when no
        engine can be made from it, because it is not there or cannot be read, RuntimeError
        comes up, saying so. A Poisson slot is not an object of the engine: it is made again."""
        engine = C.psum_engine_restore(path)
        if not engine:
            raise RuntimeError(f"psum_engine_restore returned null: no engine can be made from {path!r}")
        return cls(engine)

    def _ref_of(self, field):
        """A field as a port addresses it: its descriptor; a name is looked up."""
        return _ref(field, self, C.psum_engine_field_desc_get, C.psum_obj_field_desc)

    # ---- a descriptor as an object of this layer ----
    def _taken(self, port, desc, name):
        """The engine's descriptor of the object called name; NOT_FOUND when there is none. The
        runtime gives the name back as the pointer it was given, so the descriptor is given a
        name of its own here: one that lives as long as the object."""
        self.call(port, name, _byref(desc))
        desc.name = name.encode()
        return desc

    def _grid(self, d, status):
        name = d.name.decode()
        return Grid(self, d, status, {"dim": d.dim, "lower": np.array(d.lower), "upper": np.array(d.upper), "cell_count": np.array(d.cell_count)},
                    f"grid '{name}': dim={d.dim}")

    def _field(self, d, grid, status):
        name = d.name.decode()
        invariants = {"dim": d.dim, "on_device": d.on_device, "quantity_size": d.quantity_size, "scalar_kind": d.scalar_kind,
                      "lower": np.array(d.lower), "upper": np.array(d.upper), "node_counts": np.array(d.node_counts)}
        return Field(self, d, status, invariants, f"field '{name}': dim={d.dim}, quantity_size={d.quantity_size}, on_device={d.on_device}", grid)

    def _species(self, d, status):
        name = d.name.decode()
        return Species(self, d, status,
                       {"dim": d.dim, "mass": d.global_mass if d.has_global_mass else None, "charge": d.global_charge if d.has_global_charge else None,
                        "weight": d.global_weight if d.has_global_weight else None}, f"species '{name}': dim={d.dim}")

    def _scalar(self, d, status):
        return Scalar(self, d, status)

    def _vector(self, d, status):
        name = d.name.decode()
        return ParticleVector(self, d, status, {"dim": d.dim, "on_device": d.on_device}, f"particle vector '{name}': dim={d.dim}")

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

    def particle_properties(self):
        """The properties this universe binds to its particles, a set of names: 'mass', 'charge',
        'weight', 'random_seed'. Asked of the runtime once and kept: it is the build's, not the
        run's. What the read-backs hand out for a particle is what is in this set."""
        if self._properties is None:
            info = self.universe_info()
            self._properties = {name for name in ("mass", "charge", "weight", "random_seed") if info.get("particle_has_" + name)}
        return self._properties

    # ---- for the objects of this layer ----
    def _poisson_scratch(self, grid, on_device):
        """The pair of fields a Poisson solve on one side takes a rho and a phi of the other side
        through: one pair a grid and a side, made the first time it is wanted and kept after, so a
        solve across sides copies into the same two fields every time."""
        key = (grid.name, bool(on_device))
        if key not in self._poisson_of:
            side = "device" if on_device else "host"
            self._poisson_of[key] = (self.field(f"_pypsum_poisson_rho_{side}_{grid.name}", grid, on_device=on_device),
                                     self.field(f"_pypsum_poisson_phi_{side}_{grid.name}", grid, on_device=on_device))
        return self._poisson_of[key]

    def _scratch_file(self):
        """A path of its own in the engine's temporary directory: a mas file to write an object
        into and read it back from (what Field.array and Field.set_array do)."""
        self._scratch_count += 1
        return os.path.join(self._templates.name, f"pypsum_scratch_{self._scratch_count}.mas")

    def _mas_file(self):
        """MasFile, the writer of particle files: a module of its own, built on its own."""
        from . import mas_file_py
        return mas_file_py.MasFile


Engine._PUSH_PORTS = tuple(C.__getattr__(name) for name in ("psum_engine_drift", "psum_engine_leapfrog", "psum_engine_boris", "psum_engine_deposit",
                                                            "psum_engine_particles_append_deposit"))
