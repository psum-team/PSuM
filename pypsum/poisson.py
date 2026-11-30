"""Poisson: one Poisson slot of an Engine. The layer is described in pypsum/__init__.py."""
import ctypes

from . import capi as C
from ._common import _b, _body, _byref, _name
from .enums import EDGES, Mapping


class Poisson:
    """One Poisson slot of the engine. The kind, the grid and what each face does are fixed
    when it is made; the values on the faces and on the conductors may change afterwards.
    There is one slot per dimension: a second one on the same dimension is refused.

    bodies: STL files of closed bodies, each the file alone or (file, scale, translate).
    conductors: (which body, name, potential); dielectrics: (which body, permittivity).
    mapping and slice_z: how a body in space is taken on a two-dimensional grid. The 1d slot
    takes no body: a setup with one is refused.
    robin_center: the point a Robin condition on a face is about, dim doubles. A Robin face
    without one: the runtime refuses the setup."""

    def __init__(self, sim, kind, grid, edges, *, backend=None, options=None, epsilon=8.854e-12,
                 bodies=(), conductors=(), dielectrics=(), mapping=Mapping.Slice, slice_z=0.0, robin_center=None):
        self.sim, self.kind, self.grid = sim, kind, grid
        faces = EDGES[grid.dim]
        if len(edges) != len(faces):
            raise ValueError(f"a {grid.dim}d grid has {len(faces)} faces, in this order: {', '.join(faces)}; {len(edges)} given")
        self.edges = dict(zip(faces, edges))
        d = C.psum_opt_poisson_desc()
        d.solver_kind = kind.value
        d.bc_kinds = (ctypes.c_int * len(edges))(*[bc.value for bc in edges])
        d.grid, d.backend, d.options, d.epsilon = _b(grid.name), _b(backend), _b(options), epsilon
        d.body_mapping, d.body_slice_z = C.PSUM_BODY_SLICE if mapping is None else mapping.value, slice_z
        if robin_center is not None:
            d.robin_center = (ctypes.c_double * len(robin_center))(*robin_center)
        bodies = [_body(b) for b in bodies]
        if bodies:
            array = (C.psum_opt_poisson_body_desc * len(bodies))()
            for slot, (file, scale, translate) in zip(array, bodies):
                slot.file, slot.scale = _b(file), scale
                if translate is not None:
                    slot.translate = (ctypes.c_double * len(translate))(*translate)
            d.bodies, d.body_count = array, len(bodies)
        conductors = [tuple(c) for c in conductors]
        if conductors:
            array = (C.psum_opt_poisson_conductor_body_desc * len(conductors))()
            for slot, (body, name, value) in zip(array, conductors):
                slot.body, slot.name, slot.value = body, _b(name), value
            d.conductor_bodies, d.conductor_body_count = array, len(conductors)
        dielectrics = [tuple(w) for w in dielectrics]
        if dielectrics:
            array = (C.psum_opt_poisson_dielectric_body_desc * len(dielectrics))()
            for slot, (body, permittivity) in zip(array, dielectrics):
                slot.body, slot.epsilon = body, permittivity
            d.dielectric_bodies, d.dielectric_body_count = array, len(dielectrics)
        sim.call(C.psum_engine_poisson_init, _byref(d))     # all the descriptor points to lives until here

    def edge(self, face):
        """What a face does."""
        return self.edges[face]

    def set_edge(self, face, value):
        """The value a face is held at. The face by its name ("right", "north", ...), or by the
        number the runtime gives it."""
        i = EDGES[self.grid.dim].index(face) if isinstance(face, str) else face
        self.sim.call(C.psum_engine_poisson_set_bc_value, self.kind.value, i, value)
        return self

    def conductor(self, name, value=None):
        """The conductor called name. With a value: its potential is set, and the next solve
        reads it, with no new init. Without: the scalar that holds it. The name is the
        engine's, not this slot's: one name is one value across the slots."""
        if value is None:
            return self.sim.conductor(name)
        self.sim.call(C.psum_engine_poisson_set_body_value, name, value)
        return self

    def solve(self, rho, phi):
        """rho -> phi, both on the device or both on the host."""
        on_device = bool(getattr(rho, "on_device", True))
        if on_device != bool(getattr(phi, "on_device", True)):
            raise ValueError("rho and phi must be on the same side, the device or the host")
        self.sim.call(C.psum_engine_poisson_solve_d if on_device else C.psum_engine_poisson_solve_h, self.kind.value, _name(rho), _name(phi))
        return phi

    def __repr__(self):
        return (f"<Poisson {self.kind} on grid {self.grid.name!r}: "
                + ", ".join(f"{face} {bc.name}" for face, bc in self.edges.items()) + ">")
