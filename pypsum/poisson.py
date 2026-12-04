"""Poisson: one Poisson slot of an Engine. The layer is described in pypsum/__init__.py."""
import ctypes

from . import capi as C
from ._common import _b, _byref
from .conductor import Conductor
from .dielectric import Dielectric
from .enums import EDGES, Mapping


class Poisson:
    """One Poisson slot of the engine. The kind, the grid and what each face does are fixed
    when it is made; the values on the faces and on the conductors may change afterwards.
    There is one slot per dimension: a second one on the same dimension is refused.
    A face goes by its name -- "west", "north", "xpos" -- as Engine.poisson and set_edge take
    it, or by the number the runtime gives it.

    conductors: the Conductor objects the slot took, kept here; one by its name with conductor().
    dielectrics: the Dielectric objects the slot took. Each of the two carries its own body, an
    STL put in space; the bodies the runtime's descriptor wants are made of them, in that order.
    mapping and slice_z: how a body in space is taken on a two-dimensional grid. The 1d slot
    takes no body: a setup with one is refused.
    robin_center: the point a Robin condition on a face is about, dim doubles. A Robin face
    without one: the runtime refuses the setup."""

    def __init__(self, sim, kind, grid, edges, *, backend=None, options=None, epsilon=8.854e-12,
                 conductors=(), dielectrics=(), mapping=Mapping.Slice, slice_z=0.0, robin_center=None):
        self.sim, self.kind, self.grid = sim, kind, grid
        self.on_device = "gpu" in (backend or "").lower()   # a solver on the device says so in its backend's name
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
        conductors, dielectrics = list(conductors), list(dielectrics)
        for conductor in conductors:
            if not isinstance(conductor, Conductor):
                raise TypeError(f"a conductor is a Conductor -- pypsum.Conductor(name, file, held_at=...); {conductor!r} given")
        for dielectric in dielectrics:
            if not isinstance(dielectric, Dielectric):
                raise TypeError(f"a dielectric is a Dielectric -- pypsum.Dielectric(name, file, epsilon); {dielectric!r} given")
        self.conductors, self.dielectrics = conductors, dielectrics
        bodies = [c.body for c in conductors] + [w.body for w in dielectrics]     # the conductors first, as the runtime numbers them
        if bodies:
            array = (C.psum_opt_stl_geometry * len(bodies))()
            for slot, body in zip(array, bodies):
                slot.file, slot.scale = _b(body.file), body.scale
                if body.translate is not None:
                    slot.translate = (ctypes.c_double * len(body.translate))(*body.translate)
            d.bodies = C.psum_opt_stl_geometries(array, len(bodies))
        if conductors:
            array = (C.psum_opt_poisson_conductor_body_desc * len(conductors))()
            for i, (slot, conductor) in enumerate(zip(array, conductors)):
                slot.body, slot.name, slot.value = i, _b(conductor.name), conductor.held_at
            d.conductor_bodies, d.conductor_body_count = array, len(conductors)
        if dielectrics:
            array = (C.psum_opt_poisson_dielectric_body_desc * len(dielectrics))()
            for i, (slot, dielectric) in enumerate(zip(array, dielectrics)):
                slot.body, slot.epsilon = len(conductors) + i, dielectric.epsilon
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
        conductor = self.sim.conductor(name)
        if value is None:
            return conductor
        self.sim.call(C.psum_engine_poisson_set_body_value, conductor._ref(), value)
        return self

    def solve(self, rho, phi):
        """rho -> phi. Which side the fields are on is the layer's business: a solver on the device
        takes device fields, one on the host host fields, and a field of the other side goes through
        a field of the solver's side that is made once and kept (Engine._poisson_scratch), the answer
        copied back to the field it was asked for."""
        solve_rho, solve_phi = rho, phi
        off = [f for f in (rho, phi) if bool(getattr(f, "on_device", self.on_device)) != self.on_device]
        if off:
            grid = getattr(rho, "grid", None) or getattr(phi, "grid", None)
            if grid is None:
                raise ValueError("a field on the other side than the solver's has to have its grid known here, to be copied across")
            scratch_rho, scratch_phi = self.sim._poisson_scratch(grid, self.on_device)
            if bool(rho.on_device) != self.on_device:
                solve_rho = scratch_rho.copy_from(rho)
            if bool(phi.on_device) != self.on_device:
                solve_phi = scratch_phi.copy_from(phi)
        self.sim.call(C.psum_engine_poisson_solve, self.kind.value, self.sim._ref_of(solve_rho), self.sim._ref_of(solve_phi))
        if solve_phi is not phi:
            phi.copy_from(solve_phi)
        return phi

    def __repr__(self):
        return (f"<Poisson {self.kind} on grid {self.grid.name!r}: "
                + ", ".join(f"{face} {bc.name}" for face, bc in self.edges.items()) + ">")
