"""ParticleReadback: particle data taken out of the engine, as the runtime hands it back. The layer is described in pypsum/__init__.py."""
import numpy as np

from . import capi as C
from ._common import _byref, _doubles


class ParticleReadback:
    """Particle data taken out of the engine: how many particles, of what dimension, and their
    positions and velocities, two arrays of shape (count, dim). It is the C psum_readback:
    a copy made by a call, holding nothing in the engine -- unlike a ParticleVector, which is
    an object the engine keeps. len(readback) is the count; the particles come two by two out
    of zip(readback.positions, readback.velocities).

    Had from more than one place: Species.read(), every particle of a species; Species.leave_buffer(),
    those that left the domain in the last push. What a set is, is the method's to say."""

    def __init__(self, count, dim):
        self.count, self.dim = int(count), int(dim)
        self.positions = np.zeros((self.count, self.dim))
        self.velocities = np.zeros((self.count, self.dim))

    @classmethod
    def _from_port(cls, species, port):
        """What a port writes into the two arrays, the count and the dim asked of the species first."""
        with species.sim._lock:                              # the count and the fill: no call of another thread in between
            count, dim = species._size()
            made = cls(count, dim)
            species.sim.call(port, species.name, _doubles(made.positions), _doubles(made.velocities))
            return made

    @classmethod
    def _from_readback(cls, species, port):
        """What a port writes through a psum_readback: the shapes first, with pos and vel left
        null, then into the arrays."""
        with species.sim._lock:                              # the shapes and the fill: no call of another thread in between
            report = C.psum_readback()
            species.sim.call(port, species.name, _byref(report))
            made = cls(report.count, report.dim)
            if made.count:
                report.pos, report.vel = _doubles(made.positions), _doubles(made.velocities)
                species.sim.call(port, species.name, _byref(report))
            return made

    def __len__(self):
        return self.count

    def __repr__(self):
        return f"<ParticleReadback {self.count} particles of {self.dim} coordinates>"
