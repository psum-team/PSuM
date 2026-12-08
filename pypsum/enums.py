"""The enumerations of the layer a user writes against, and the faces of a grid by name."""
import enum

from . import capi as C


class _Enum(enum.Enum):
    def __str__(self):
        return f"{type(self).__name__}.{self.name}"


class BC(_Enum):
    """What a face of the grid does."""
    Periodic = C.PSUM_BC_PERIODIC
    Dirichlet = C.PSUM_BC_DIRICHLET
    Robin = C.PSUM_BC_ROBIN
    Neumann = C.PSUM_BC_NEUMANN


class Boundary(_Enum):
    """How a node on a side of a grid is measured when a deposit becomes a density."""
    Full = C.PSUM_BOUNDARY_FULL_VOLUME
    Half = C.PSUM_BOUNDARY_HALF_VOLUME


class Geometry(_Enum):
    Cartesian = C.PSUM_GEOMETRY_CARTESIAN
    Axisymmetric = C.PSUM_GEOMETRY_AXISYMMETRIC


class Kind(_Enum):
    """How the field a push reads is meant: as a potential, whose gradient is taken, or as E itself."""
    GradientCartesian = C.PSUM_E_GRADIENT_CARTESIAN
    GradientAxisymmetric = C.PSUM_E_GRADIENT_AXISYM
    DirectCartesian = C.PSUM_E_DIRECT_CARTESIAN
    DirectAxisymmetric = C.PSUM_E_DIRECT_AXISYM


class BKind(_Enum):
    Cartesian = C.PSUM_B_CARTESIAN
    Axisymmetric = C.PSUM_B_AXISYM


class Solver(_Enum):
    OneD = C.PSUM_POISSON_1D
    TwoD = C.PSUM_POISSON_2D_CARTESIAN
    TwoDAxisymmetric = C.PSUM_POISSON_2D_AXISYMMETRIC
    ThreeD = C.PSUM_POISSON_3D


class Mapping(_Enum):
    """How a body in space is taken on a two-dimensional grid."""
    Slice = C.PSUM_BODY_SLICE
    Project = C.PSUM_BODY_PROJECT


class MaterialKind(_Enum):
    """What a material does to the particle that meets it."""
    Conductor = C.PSUM_MATERIAL_CONDUCTOR
    Dielectric = C.PSUM_MATERIAL_DIELECTRIC
    Downstream = C.PSUM_MATERIAL_DOWNSTREAM
    Count = C.PSUM_MATERIAL_COUNT
    TransparentCount = C.PSUM_MATERIAL_TRANSPARENT_COUNT
    Record = C.PSUM_MATERIAL_RECORD
    TransparentRecord = C.PSUM_MATERIAL_TRANSPARENT_RECORD


class Population(_Enum):
    """What a species is for the material set: the registered species are dealt with as this, in a push."""
    Electron = C.PSUM_POPULATION_ELECTRON
    Ion = C.PSUM_POPULATION_ION
    Atom = C.PSUM_POPULATION_ATOM


class Diffuse(_Enum):
    """How an atom leaves a wall: keeping the speed it came with, or with one drawn from the wall's temperature."""
    KeepSpeed = C.PSUM_DIFFUSE_KEEP_SPEED
    WallTemperature = C.PSUM_DIFFUSE_WALL_TEMPERATURE


class DepositKind(_Enum):
    """What a standalone deposit lays for a particle: its weight times its charge, or its weight alone."""
    Charge = C.PSUM_DEPOSIT_CHARGE
    Count = C.PSUM_DEPOSIT_COUNT


# the faces of a grid, by name, in the order the runtime numbers them
EDGES = {1: ("left", "right"),
         2: ("north", "south", "east", "west"),
         3: ("xpos", "xneg", "ypos", "yneg", "zpos", "zneg")}
