"""ParticleExport: particle data taken out of the engine, as the runtime hands it back. The layer is described in pypsum/__init__.py."""
import ctypes

import numpy as np

from . import capi as C
from ._common import _byref, _doubles


class ParticleExport:
    """Particle data taken out of the engine: how many particles, of what dimension, and their
    positions and velocities, two arrays of shape (count, dim). It is the C psum_particles_export:
    a copy made by a call, holding nothing in the engine -- unlike a ParticleVector, which is an
    object the engine keeps. len(readback) is the count; the particles come two by two out of
    zip(readback.positions, readback.velocities).

    A universe that binds a property to its particles hands it out too, an array each: mass,
    charge and weight as doubles, random_seed as uint32; where it binds none, they are None.

    Had from more than one place: Species.read(), every particle of a species;
    Species.leave_buffer(), those that left the domain in the last push; ParticleVector.read(),
    the particles of a vector. What a set is, is the method's to say."""

    def __init__(self, count, dim, bound=()):
        self.count, self.dim = int(count), int(dim)
        self.positions = np.zeros((self.count, self.dim))
        self.velocities = np.zeros((self.count, self.dim))
        self.mass = np.zeros(self.count) if "mass" in bound else None
        self.charge = np.zeros(self.count) if "charge" in bound else None
        self.weight = np.zeros(self.count) if "weight" in bound else None
        self.random_seed = np.zeros(self.count, dtype=np.uint32) if "random_seed" in bound else None

    @classmethod
    def _from_port(cls, holder, port):
        """What a port writes through a psum_particles_export: the shape first, every array left
        null, then into the arrays -- those of the properties the universe binds to its particles
        too, and no others: an array asked for a property the particles do not carry is refused."""
        with holder.sim._lock:                              # the shape and the fill: no call of another thread in between
            report = C.psum_particles_export()
            holder.sim.call(port, holder._ref(), _byref(report))
            made = cls(report.count, report.dim, holder.sim.particle_properties())
            if made.count:
                report.pos, report.vel = _doubles(made.positions), _doubles(made.velocities)
                if made.mass is not None:
                    report.mass, report.charge, report.weight = _doubles(made.mass), _doubles(made.charge), _doubles(made.weight)
                    report.random_seed = made.random_seed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
                holder.sim.call(port, holder._ref(), _byref(report))
            return made

    def __len__(self):
        return self.count

    def __repr__(self):
        return f"<ParticleExport {self.count} particles of {self.dim} coordinates>"
