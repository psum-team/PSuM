"""ParticleVector: one of the objects an Engine holds. The layer is described in pypsum/__init__.py."""
import ctypes

from . import capi as C
from ._common import _Object, _byref, _ref
from .particle_export import ParticleExport



class ParticleVector(_Object):
    """A vector of particles the engine holds, to be inserted into a species. Particles enter
    the engine from mas files: load the file into a vector, insert the vector. What such a
    file holds, Engine.particle_vector_layout says. A Material of the Record kinds has one of
    its own, made by the engine: every push puts in it what met the material, and it is had
    with Engine.particle_vector_of(name) -- or Material.recorded() -- and emptied with clear()."""

    @property
    def dim(self):
        return int(self.invariants()["dim"])

    @property
    def count(self):
        n = ctypes.c_size_t()
        self.sim.call(C.psum_engine_particle_vector_count, self._ref(), _byref(n))
        return n.value

    def load(self, path):
        """The vector's particles become those of the file. Its blocks are named after the
        vector of the file, each shaped (count, dim, 1) for a vector property; a file of any
        other shape is refused with IO and the vector keeps what it held."""
        self.sim.call(C.psum_engine_particle_vector_load_mas, self._ref(), path)
        return self

    def save(self, path):
        self.sim.call(C.psum_engine_particle_vector_save_mas, self._ref(), path)
        return self

    def clear(self):
        """The vector holds nothing after. A record's vector, filled by every push, is emptied by this once what it
        holds is taken -- inserted into a species, read, saved."""
        self.sim.call(C.psum_engine_particle_vector_clear, self._ref())
        return self

    def read(self):
        """All particles of the vector, as a ParticleExport: a copy; the vector stays as it is."""
        return ParticleExport._from_port(self, C.psum_engine_particle_vector_get_all)
