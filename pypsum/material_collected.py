"""MaterialCollected: what a material has collected, for the engine's material set. The layer is described in pypsum/__init__.py."""


class MaterialCollected:
    """What one material collected, of one population or of every one: how many particles met it,
    and the charge, the mass, the momentum and the energy they carried -- each a sum over the
    particles of weight times the particle's own. The counting materials fill all of it; the
    others keep the charge alone, and nothing else is counted. Taken with Material.collected;
    cleared with Material.reset."""

    def __init__(self, count, charge, mass, momentum, energy):
        self.count, self.charge, self.mass = count, charge, mass
        self.momentum, self.energy = tuple(momentum), energy

    def __repr__(self):
        momentum = ", ".join(f"{p:+g}" for p in self.momentum)
        return (f"<MaterialCollected: {self.count:g} particles, charge {self.charge:+g}, mass {self.mass:+g}, "
                f"momentum ({momentum}), energy {self.energy:+g}>")
