"""Dielectric: a body of a permittivity, for a Poisson slot. The layer is described in pypsum/__init__.py."""
from .body import Body


class Dielectric:
    """A closed body an STL draws, of a permittivity inside: what a Poisson slot takes as one of
    its dielectrics. The permittivity outside the bodies is the slot's, Engine.poisson's epsilon.
    The body is the STL put in space; Body says how it is scaled and moved. The permittivity is
    fixed when the slot is made: the runtime has no port to change it after."""

    def __init__(self, name, file, epsilon, scale=1.0, translate=None, center=False):
        self.name, self.epsilon = name, epsilon
        self.body = Body(file, scale=scale, translate=translate, center=center)

    def __repr__(self):
        return f"<Dielectric {self.name!r}: {self.body.file}, epsilon {self.epsilon:g}>"
