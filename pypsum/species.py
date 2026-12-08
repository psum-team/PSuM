"""Species: one of the objects an Engine holds. The layer is described in pypsum/__init__.py."""
import ctypes

import numpy as np

from . import capi as C
from ._common import _NOT_GIVEN, _Object, _b, _batch, _byref, _doubles, _ref
from .enums import DepositKind
from .particle_export import ParticleExport


class Species(_Object):
    """A particle species: particles of one kind, a position and a velocity each."""

    @property
    def count(self):
        """How many particles it holds now. A call into the runtime."""
        n = ctypes.c_size_t()
        self.sim.call(C.psum_engine_particles_count, self._ref(), _byref(n))
        return n.value

    def _size(self):
        """(how many particles, their dim): what sizes the buffers a port writes into."""
        n, dim = ctypes.c_size_t(), ctypes.c_int()
        self.sim.call(C.psum_engine_particles_size, self._ref(), _byref(n), _byref(dim))
        return n.value, dim.value

    @property
    def dim(self):
        """How many coordinates a particle has."""
        return int(self.invariants()["dim"])

    def _name_of(self, x):
        """A field as the operators' descriptors name it: a device field's name, None for none.
        A name given is taken as it is; the runtime refuses a field that is not a device one."""
        return None if x is None else x.name.encode() if isinstance(x, _Object) else x.encode() if isinstance(x, str) else x

    def _ref_of(self, x):
        """A field as a port addresses it: its descriptor, looked up by name when a name is given."""
        return _ref(x, self.sim, C.psum_engine_field_desc_get, C.psum_obj_field_desc)

    def _batch_of(self, positions, velocities):
        """What the ports take for what was given: (n, dim) doubles each, and n. A one-dimensional
        array is one particle when it has dim entries; for a species of one dimension it is n
        particles."""
        pos, vel = (np.asarray(a, dtype=np.float64) for a in (positions, velocities))
        if pos.ndim == 1:
            pos = pos.reshape(1, self.dim) if self.dim != 1 and pos.shape[0] == self.dim else pos.reshape(-1, 1)
        if vel.ndim == 1:
            vel = vel.reshape(1, self.dim) if self.dim != 1 and vel.shape[0] == self.dim else vel.reshape(-1, 1)
        n = pos.shape[0]
        if pos.shape[1] != self.dim or vel.shape != pos.shape:
            raise ValueError(f"positions and velocities must be two arrays of shape (n, {self.dim}), or one particle's {self.dim} each; "
                             f"{pos.shape} and {vel.shape} given")
        return _batch(pos, n), _batch(vel, n), n

    def insert(self, positions, velocities):
        """Append particles: two arrays of shape (n, dim), or the dim entries of one particle.
        The order is not kept. One particle goes in through the port for one, more through the
        port for a batch."""
        pos, vel, n = self._batch_of(positions, velocities)
        if n == 1:
            self.sim.call(C.psum_engine_particles_append, self._ref(), _doubles(pos[0]), _doubles(vel[0]))
        else:
            self.sim.call(C.psum_engine_particles_append_n, self._ref(), n, _doubles(pos), _doubles(vel))
        return self

    def insert_deposit(self, positions, velocities, *, kind, into, weight=None):
        """Append particles and deposit their charge in one call, as the runtime does it in one
        shot. How many were taken comes back. The arrays as in insert; kind, into and weight
        as in push."""
        pos, vel, n = self._batch_of(positions, velocities)
        accepted = ctypes.c_size_t()
        self.sim.call(C.psum_engine_particles_append_deposit, self._ref(), n, _doubles(pos), _doubles(vel), self._ref_of(into), kind.value,
                     _NOT_GIVEN if weight is None else weight, _byref(accepted))
        return accepted.value

    def deposit(self, into, *, kind, weight=None, laying=DepositKind.Charge):
        """Deposit what every particle carries onto a field, with no push. kind and into as in
        push. laying: DepositKind.Charge, the weight times the charge of each -- what to_density
        makes a charge density of; or DepositKind.Count, the weight alone -- the number of
        macro-particles a node stands for. weight is what each particle lays in place of either,
        not a factor on them: electrons of weight 3 lay -3 each without it, -1 with weight=-1,
        +1 with weight=1, whatever laying. The deposit reads the particles only: one outside
        the field's grid lays nothing, and stays as it is."""
        d = C.psum_opt_deposit_desc()
        d.species, d.field, d.e_id, d.weight = _b(self.name), self._name_of(into), kind.value, _NOT_GIVEN if weight is None else weight
        d.kind = laying.value
        self.sim.call(C.psum_engine_deposit, _byref(d))
        return self

    def insert_vector(self, vector):
        """Append the particles of a particle vector. An insert appends: the next one appends again."""
        self.sim.call(C.psum_engine_species_insert, self._ref(), _ref(vector))
        return self

    def push(self, field, dt, *, kind, q_m=None, into=None, weight=None):
        """Leapfrog push through an electric field.

        kind says how `field` is to be read: a potential whose gradient is taken, or E
        itself, and in which geometry. It has no default on purpose -- the one that would
        suit most runs reads an axisymmetric potential the wrong way, and nothing would say so.
        A dielectric boundary lays the charge of what it takes by the same map: in an
        axisymmetric run -- particles in space, fields over z and r -- give an axisymmetric
        Kind to every push, or their charge lands by x and y.

        q_m left out: the species' own charge over mass; an error if the species has none.
        into: a field the charge is deposited into before the push. weight left out: the
        species' own."""
        d = C.psum_opt_leapfrog_desc()
        d.species, d.e_field, d.e_id, d.dt = _b(self.name), self._name_of(field), kind.value, dt
        d.deposit_field = self._name_of(into)
        d.q_m, d.deposit_weight = _NOT_GIVEN if q_m is None else q_m, _NOT_GIVEN if weight is None else weight
        self.sim.call(C.psum_engine_leapfrog, _byref(d))
        return self

    def push_in_b(self, e_field, b_field, dt, *, kind, b_kind, q_m=None, into=None, weight=None):
        """Boris push through an electric and a magnetic field. The conventions of push; kind
        says how `e_field` is read and b_kind how `b_field` is, and neither has a default."""
        d = C.psum_opt_boris_desc()
        d.species, d.e_field, d.b_field = _b(self.name), self._name_of(e_field), self._name_of(b_field)
        d.e_id, d.b_id, d.dt = kind.value, b_kind.value, dt
        d.deposit_field = self._name_of(into)
        d.q_m, d.deposit_weight = _NOT_GIVEN if q_m is None else q_m, _NOT_GIVEN if weight is None else weight
        self.sim.call(C.psum_engine_boris, _byref(d))
        return self

    def drift(self, dt, *, kind=None, into=None, weight=None):
        """Move positions only. into: a field to deposit into; with one, kind says how the
        deposit maps the particles onto the field, as in push, and has no default for the same
        reason. weight as in push. kind says too how a dielectric boundary lays the charge of
        what it takes: in an axisymmetric run give the axisymmetric Kind, into or no into."""
        if into is not None and kind is None:
            raise TypeError("drift with into= needs kind: how the deposit maps onto the field, a Kind")
        d = C.psum_opt_drift_desc()
        d.species, d.dt, d.e_id = _b(self.name), dt, 0 if kind is None else kind.value
        d.deposit_field = self._name_of(into)
        d.deposit_weight = _NOT_GIVEN if weight is None else weight
        self.sim.call(C.psum_engine_drift, _byref(d))
        return self

    def leave_buffer(self):
        """The particles that left the domain in the last push, as a ParticleExport. The last push's
        report, not a queue: reading it takes nothing out, and the next push replaces it. A
        species that was never pushed has none: the runtime says so, and PsumError comes back."""
        return ParticleExport._from_port(self, C.psum_engine_leave_buffer_get)

    def read(self):
        """All particles, as a ParticleExport.

        The order is the engine's storage order, not the order of insertion; position and
        velocity stay paired. It holds only between calls that change the particles."""
        return ParticleExport._from_port(self, C.psum_engine_particles_get_all)

    def compress(self):
        self.sim.call(C.psum_engine_particles_compress, self._ref())
        return self

    def save(self, path):
        """Write the species as a mas file."""
        self.sim.call(C.psum_engine_species_save_mas, self._ref(), path)
        return self

    def load(self, path):
        """Become what a mas file holds, a file save() wrote: the particles of the species of that
        name, with their own properties. The species is looked up in the file by its name; the name
        and the rest of the descriptor have to be what the file says."""
        self.sim.call(C.psum_engine_species_load_mas, self._ref(), path)
        return self
