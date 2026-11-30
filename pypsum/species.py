"""Species: one of the objects an Engine holds. The layer is described in pypsum/__init__.py."""
import ctypes

import numpy as np

from . import capi as C
from ._common import _NOT_GIVEN, _Object, _b, _batch, _byref, _doubles, _name
from .particle_readback import ParticleReadback


class Species(_Object):
    """A particle species: particles of one kind, a position and a velocity each."""

    @property
    def count(self):
        """How many particles it holds now. A call into the runtime."""
        n = ctypes.c_size_t()
        self.sim.call(C.psum_engine_particles_count, self.name, _byref(n))
        return n.value

    def _size(self):
        """(how many particles, their dim): what sizes the buffers a port writes into."""
        n, dim = ctypes.c_size_t(), ctypes.c_int()
        self.sim.call(C.psum_engine_particles_size, self.name, _byref(n), _byref(dim))
        return n.value, dim.value

    @property
    def dim(self):
        """How many coordinates a particle has."""
        return int(self.invariants()["dim"])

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
            self.sim.call(C.psum_engine_particles_append, self.name, _doubles(pos[0]), _doubles(vel[0]))
        else:
            self.sim.call(C.psum_engine_particles_append_n, self.name, n, _doubles(pos), _doubles(vel))
        return self

    def insert_deposit(self, positions, velocities, *, kind, into, weight=None):
        """Append particles and deposit their charge in one call, as the runtime does it in one
        shot. How many were taken comes back. The arrays as in insert; kind, into and weight
        as in push."""
        pos, vel, n = self._batch_of(positions, velocities)
        deposit_field, deposit_weight = self._deposit(into, weight)
        accepted = ctypes.c_size_t()
        self.sim.call(C.psum_engine_particles_append_deposit, self.name, n, _doubles(pos), _doubles(vel), deposit_field, kind.value,
                     _NOT_GIVEN if deposit_weight is None else deposit_weight, _byref(accepted))
        return accepted.value

    def deposit(self, into, *, kind, weight=None):
        """Deposit the charge of every particle onto a field, with no push. kind, into and
        weight as in push."""
        deposit_field, deposit_weight = self._deposit(into, weight)
        d = C.psum_opt_deposit_desc()
        d.species, d.field, d.e_id, d.weight = _b(self.name), _b(deposit_field), kind.value, _NOT_GIVEN if deposit_weight is None else deposit_weight
        self.sim.call(C.psum_engine_deposit, _byref(d))
        return self

    def insert_vector(self, vector):
        """Append the particles of a particle vector. An insert appends: the next one appends again."""
        self.sim.call(C.psum_engine_species_insert, self.name, _byref(vector._descriptor()))
        return self

    def _deposit(self, into, weight):
        """What the runtime is told about depositing: a field by name, and a weight or none."""
        if into is not None and not getattr(into, "on_device", True):
            raise ValueError("the field deposited into is a host field; a push works on the device: copy the result to the host afterwards")
        return (_name(into) if into is not None else None), weight

    @staticmethod
    def _read(field):
        """The field a push reads, by name: it must be on the device."""
        if not getattr(field, "on_device", True):
            raise ValueError("the field a push reads is a host field; a push works on the device: copy it to a device field first")
        return _name(field)

    def push(self, field, dt, *, kind, q_m=None, into=None, weight=None):
        """Leapfrog push through an electric field.

        kind says how `field` is to be read: a potential whose gradient is taken, or E
        itself, and in which geometry. It has no default on purpose -- the one that would
        suit most runs reads an axisymmetric potential the wrong way, and nothing would say so.

        q_m left out: the species' own charge over mass; an error if the species has none.
        into: a field the charge is deposited into before the push. weight left out: the
        species' own."""
        deposit_field, deposit_weight = self._deposit(into, weight)
        d = C.psum_opt_leapfrog_desc()
        d.species, d.e_field, d.e_id, d.dt = _b(self.name), _b(self._read(field)), kind.value, dt
        d.deposit_field = _b(deposit_field)
        d.q_m, d.deposit_weight = _NOT_GIVEN if q_m is None else q_m, _NOT_GIVEN if deposit_weight is None else deposit_weight
        self.sim.call(C.psum_engine_leapfrog, _byref(d))
        return self

    def push_in_b(self, e_field, b_field, dt, *, kind, b_kind, q_m=None, into=None, weight=None):
        """Boris push through an electric and a magnetic field. The conventions of push; kind
        says how `e_field` is read and b_kind how `b_field` is, and neither has a default."""
        deposit_field, deposit_weight = self._deposit(into, weight)
        d = C.psum_opt_boris_desc()
        d.species, d.e_field, d.b_field = _b(self.name), _b(self._read(e_field)), _b(self._read(b_field))
        d.e_id, d.b_id, d.dt = kind.value, b_kind.value, dt
        d.deposit_field = _b(deposit_field)
        d.q_m, d.deposit_weight = _NOT_GIVEN if q_m is None else q_m, _NOT_GIVEN if deposit_weight is None else deposit_weight
        self.sim.call(C.psum_engine_boris, _byref(d))
        return self

    def drift(self, dt, *, kind=None, into=None, weight=None):
        """Move positions only. into: a field to deposit into; with one, kind says how the
        deposit maps the particles onto the field, as in push, and has no default for the same
        reason. weight as in push."""
        if into is not None and kind is None:
            raise TypeError("drift with into= needs kind: how the deposit maps onto the field, a Kind")
        deposit_field, deposit_weight = self._deposit(into, weight)
        d = C.psum_opt_drift_desc()
        d.species, d.dt, d.e_id, d.deposit_field = _b(self.name), dt, 0 if kind is None else kind.value, _b(deposit_field)
        d.deposit_weight = _NOT_GIVEN if deposit_weight is None else deposit_weight
        self.sim.call(C.psum_engine_drift, _byref(d))
        return self

    def leave_buffer(self):
        """The particles that left the domain in the last push, as a ParticleReadback. The last push's
        report, not a queue: reading it takes nothing out, and the next push replaces it. A
        species that was never pushed has none: the runtime says so, and PsumError comes back."""
        return ParticleReadback._from_readback(self, C.psum_engine_leave_buffer_get)

    def read(self):
        """All particles, as a ParticleReadback.

        The order is the engine's storage order, not the order of insertion; position and
        velocity stay paired. It holds only between calls that change the particles."""
        return ParticleReadback._from_port(self, C.psum_engine_particles_get_all)

    def compress(self):
        self.sim.call(C.psum_engine_particles_compress, self.name)
        return self

    def save(self, path):
        self.sim.call(C.psum_engine_species_save_mas, self.name, path)
        return self
