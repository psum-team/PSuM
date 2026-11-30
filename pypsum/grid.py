"""Grid: one of the objects an Engine holds. The layer is described in pypsum/__init__.py."""

from ._common import _Object


class Grid(_Object):
    @property
    def dim(self):
        return int(self.invariants()["dim"])

    @property
    def lower(self):
        return self.invariants()["lower"][:self.dim]

    @property
    def upper(self):
        return self.invariants()["upper"][:self.dim]

    @property
    def cells(self):
        """The cells on each axis; a field on this grid has one more node on each."""
        return self.invariants()["node_count"][:self.dim]
