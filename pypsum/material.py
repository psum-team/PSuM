"""Material: a surface and what it does to what meets it, for the engine's material set. The layer is described in pypsum/__init__.py."""
import ctypes

from . import capi as C
from ._common import _b, _byref
from .body import Body
from .enums import Diffuse, MaterialKind, Population
from .material_collected import MaterialCollected


def _named(value):
    """A material's number: the name of a double the engine holds, as bytes, or none; and the value, NaN when it is named."""
    if value is None:
        return None, float("nan")
    if isinstance(value, str):
        return _b(value), float("nan")
    return None, float(value)


def _population(population):
    """What the ports take for a population: its number, or -1 for every one."""
    if population is None:
        return -1
    if not isinstance(population, Population):
        raise TypeError(f"a population is a Population, or None for every one; {population!r} given")
    return population.value


class Material:
    """A surface an STL draws -- open or closed -- and what it does to a particle that meets it in a push,
    as its kind says. Conductor and Dielectric take an electron or an ion: its charge is kept, and the particle; an ion
    comes back as atoms, as many as its weight makes, that leave the wall as diffuse says, into the species registered as
    Population.Atom. An atom is turned back off a wall, as diffuse says. Downstream turns back an electron whose kinetic
    energy is under voltage_threshold times its charge, as a mirror would; what else meets it is taken, its charge kept.
    Count takes what meets it and keeps the count, the charge, the mass, the momentum and the energy; TransparentCount
    keeps them and lets it through. A species registered as none of the populations goes through every surface as if it
    were not there.

    wall_temperature is the wall's, for Diffuse.WallTemperature: kelvin, as the runtime reads it, with the Boltzmann constant
    of SI -- 1.3805e-23 -- and the atom's mass in its species' units; an atom comes off with the speed of sqrt(2 k T / m).
    voltage_threshold is Downstream's, in the species' energy units. Either a number, or the name of a double the engine
    holds, read at every push -- as a conductor's potential is, Poisson.conductor.

    The surface is the STL put in space; Body says how it is scaled and moved. A material is the engine's once
    Engine.particle_boundary has taken it into its set; collected and reset ask it then."""

    def __init__(self, kind, file, scale=1.0, translate=None, center=False, diffuse=Diffuse.KeepSpeed,
                 wall_temperature=None, voltage_threshold=None):
        if not isinstance(kind, MaterialKind):
            raise TypeError(f"a material's kind is a MaterialKind; {kind!r} given")
        if not isinstance(diffuse, Diffuse):
            raise TypeError(f"how an atom leaves the wall is a Diffuse; {diffuse!r} given")
        self.kind, self.diffuse = kind, diffuse
        self.wall_temperature = _named(wall_temperature)
        self.voltage_threshold = _named(voltage_threshold)
        self.body = Body(file, scale=scale, translate=translate, center=center)
        self.sim, self.index = None, None          # the engine whose set has it, and where in the set; once it has

    def _taken(self):
        """The material's number in the engine's set; it is in none until Engine.particle_boundary takes it."""
        if self.sim is None:
            raise RuntimeError("the material is in no engine's set yet: Engine.particle_boundary takes it")
        return self.index

    def collected(self, population=None):
        """What the material collected, of one population or -- without one -- of every one. A call into the runtime."""
        c = C.psum_material_collected()
        self.sim.call(C.psum_engine_material_collected_get, self._taken(), _population(population), _byref(c))
        return MaterialCollected(c.count, c.charge, c.mass, c.momentum, c.energy)

    def reset(self, population=None):
        """What the material collected is noughted, of one population or of every one. A call into the runtime."""
        self.sim.call(C.psum_engine_material_collected_reset, self._taken(), _population(population))
        return self

    def __repr__(self):
        return f"<Material {self.kind.name}: {self.body.file}, {self.diffuse.name}>"
