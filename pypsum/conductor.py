"""Conductor: a body held at a potential, for a Poisson slot. The layer is described in pypsum/__init__.py."""
from .body import as_body


class Conductor:
    """A closed body an STL draws, held at a potential: what a Poisson slot takes as one of its
    conductors. The name is the conductor's: the engine's double under it holds the potential, and
    Poisson.conductor(name) reaches it -- set it before a solve, and the solve reads the new value
    with no new init. The body is a Body: the STL put in space, made beforehand and shared as wanted."""

    def __init__(self, name, body, held_at=0.0):
        """body: a Body, the STL put in space."""
        self.name, self.held_at = name, held_at
        self.body = as_body(body)

    def __repr__(self):
        return f"<Conductor {self.name!r}: {self.body.file}, held at {self.held_at:+g}>"
