"""Dielectric: a body of a permittivity, for a Poisson slot. The layer is described in pypsum/__init__.py."""
from .body import as_body


class Dielectric:
    """A closed body an STL draws, of a permittivity inside: what a Poisson slot takes as one of
    its dielectrics. The permittivity outside the bodies is the slot's, Engine.poisson's epsilon.
    The body is a Body: the STL put in space, made beforehand and shared as wanted. The permittivity is
    fixed when the slot is made: the runtime has no port to change it after."""

    def __init__(self, name, body, epsilon):
        """body: a Body, the STL put in space."""
        self.name, self.epsilon = name, epsilon
        self.body = as_body(body)

    def __repr__(self):
        return f"<Dielectric {self.name!r}: {self.body.file}, epsilon {self.epsilon:g}>"
