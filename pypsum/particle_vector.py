"""ParticleVector: one of the objects an Engine holds. The layer is described in pypsum/__init__.py."""
import ctypes

from . import capi as C
from ._common import _Object, _b, _byref


class ParticleVector(_Object):
    """A vector of particles the engine holds, to be inserted into a species. Particles enter
    the engine from mas files: load the file into a vector, insert the vector. What such a
    file holds, Engine.particle_vector_layout says."""

    @property
    def dim(self):
        return int(self.invariants()["dim"])

    @property
    def count(self):
        n = ctypes.c_size_t()
        self.sim.call(C.psum_engine_particle_vector_count, self.name, _byref(n))
        return n.value

    def _descriptor(self):
        """What species_insert takes for this vector: its name and its dim."""
        d = C.psum_obj_particle_vector_desc()
        d.name, d.dim = _b(self.name), self.dim
        return d

    def load(self, path):
        """The vector's particles become those of the file. Its blocks are named after the
        vector of the file, each shaped (count, dim, 1) for a vector property; a file of any
        other shape is refused with IO and the vector keeps what it held."""
        self.sim.call(C.psum_engine_particle_vector_load_mas, self.name, path)
        return self

    def save(self, path):
        self.sim.call(C.psum_engine_particle_vector_save_mas, self.name, path)
        return self
