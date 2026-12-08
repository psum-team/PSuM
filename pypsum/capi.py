"""The runtime's C interface as it is.

psumrt.so is loaded, and what it declares is declared here once more: the functions with
their signatures, the structures, the constants. A port returns the code it returned; 
nothing here reads a code, raises, keeps a handle or shapes a result. That is the layer 
above: the classes of pypsum (engine.py, grid.py, field.py, etc.).

The declarations restate runtime/include/psum_runtime/psum_runtime_api.h and the headers it
includes. When
that header changes, this file changes the same way. check_capi.py holds the two against
each other, through the C compiler: run it whenever the header changes.
"""
import ctypes
import os

c = ctypes
P = ctypes.POINTER

# ---- types ---------------------------------------------------------------------
psum_engine_t = c.c_void_p                   # struct psum_engine_handle*: opaque here


class text:                                  # const char*: a str is encoded for the duration of the call
    @staticmethod
    def from_param(value):
        if value is None or isinstance(value, (bytes, bytearray)):
            return value
        if isinstance(value, str):
            return value.encode()
        raise TypeError("a name is a str or None, not %s" % type(value).__name__)


# status.hpp
PSUM_OK = 0
PSUM_ERR_ARG = -1                            # a null pointer or an out-of-range argument
PSUM_ERR_NOT_FOUND = -2                      # no object under the name
PSUM_ERR_EXISTS = -3                         # an identical object exists
PSUM_ERR_UNSUPPORTED = -4                    # no such type in this build; a solver backend that failed to build
PSUM_ERR_BACKEND = -5                        # error in a linear solver backend
PSUM_ERR_OVERFLOW = -6                       # capacity exceeded
PSUM_ERR_IO = -7                             # .mas save/load failure
PSUM_ERR_CONFLICT_TYPE = -8                  # same name, other TYPE invariants
PSUM_ERR_CONFLICT_VALUE = -9                 # same name and TYPE invariants, other VALUE invariants
PSUM_ERR_EXCEPTION = -10                     # an exception of another kind got out of the library
PSUM_ERROR_MESSAGE_MAX = 1024                # how much room psum_error.message has

# desc/scalar_desc.hpp
PSUM_SCALAR_DOUBLE, PSUM_SCALAR_FLOAT, PSUM_SCALAR_INT, PSUM_SCALAR_INT64, PSUM_SCALAR_UINT64, PSUM_SCALAR_UINT32 = range(6)
PSUM_SCALAR_INT16, PSUM_SCALAR_UINT16, PSUM_SCALAR_INT8, PSUM_SCALAR_UINT8, PSUM_SCALAR_BOOL, PSUM_SCALAR_CHAR = range(6, 12)

# psum_runtime_api.h
PSUM_E_GRADIENT_CARTESIAN, PSUM_E_GRADIENT_AXISYM, PSUM_E_DIRECT_CARTESIAN, PSUM_E_DIRECT_AXISYM = range(4)
PSUM_B_CARTESIAN, PSUM_B_AXISYM = 0, 1
PSUM_STRATEGY_AXISYMMETRIC, PSUM_STRATEGY_DIRECT = 1, 2   # the bits a strategy id is read by
PSUM_POISSON_1D, PSUM_POISSON_2D_CARTESIAN, PSUM_POISSON_2D_AXISYMMETRIC, PSUM_POISSON_3D = range(4)
PSUM_BC_PERIODIC, PSUM_BC_DIRICHLET, PSUM_BC_ROBIN, PSUM_BC_NEUMANN = range(4)
PSUM_GEOMETRY_CARTESIAN, PSUM_GEOMETRY_AXISYMMETRIC = 0, 1
PSUM_BOUNDARY_FULL_VOLUME, PSUM_BOUNDARY_HALF_VOLUME = 0, 1   # a node on a side of the grid: a whole cell's measure, or the half there
PSUM_REDUCE_SUM, PSUM_REDUCE_MAX, PSUM_REDUCE_MIN = range(3)   # what field_reduce reduces
PSUM_BODY_SLICE, PSUM_BODY_PROJECT = 0, 1
PSUM_MATERIAL_CONDUCTOR, PSUM_MATERIAL_DIELECTRIC, PSUM_MATERIAL_DOWNSTREAM = 0, 1, 2   # what a material does to what meets it
PSUM_MATERIAL_COUNT, PSUM_MATERIAL_TRANSPARENT_COUNT = 3, 4
PSUM_MATERIAL_RECORD, PSUM_MATERIAL_TRANSPARENT_RECORD, PSUM_N_MATERIAL = 5, 6, 7
PSUM_POPULATION_ELECTRON, PSUM_POPULATION_ION, PSUM_POPULATION_ATOM, PSUM_N_POPULATION = range(4)   # what a species is for the material set
PSUM_DIFFUSE_KEEP_SPEED, PSUM_DIFFUSE_WALL_TEMPERATURE = 0, 1   # how an atom leaves a wall
PSUM_DEPOSIT_CHARGE, PSUM_DEPOSIT_COUNT = 0, 1   # what a standalone deposit lays for a particle: its weight x charge, or its weight alone
# the universe of a build, as the header defaults it; the build's own values are psum_engine_universe_info's
PSUM_E_ORDER, PSUM_B_ORDER, PSUM_DIM_MASK, PSUM_AUTO_WRAP = 1, 1, 8, 0
PSUM_ENABLE_FLOAT_FIELDS, PSUM_BIND_MASS, PSUM_BIND_CHARGE = 0, 0, 0
PSUM_BIND_WEIGHT, PSUM_BIND_SEED = 0, 0


# ---- the one function of status.hpp: static inline there, so not in the library -----
_CODE_NAMES = {PSUM_OK: "PSUM_OK", PSUM_ERR_ARG: "PSUM_ERR_ARG", PSUM_ERR_NOT_FOUND: "PSUM_ERR_NOT_FOUND",
               PSUM_ERR_EXISTS: "PSUM_ERR_EXISTS", PSUM_ERR_UNSUPPORTED: "PSUM_ERR_UNSUPPORTED",
               PSUM_ERR_BACKEND: "PSUM_ERR_BACKEND", PSUM_ERR_OVERFLOW: "PSUM_ERR_OVERFLOW", PSUM_ERR_IO: "PSUM_ERR_IO",
               PSUM_ERR_CONFLICT_TYPE: "PSUM_ERR_CONFLICT_TYPE", PSUM_ERR_CONFLICT_VALUE: "PSUM_ERR_CONFLICT_VALUE",
               PSUM_ERR_EXCEPTION: "PSUM_ERR_EXCEPTION"}


def psum_status_name(status):
    """The name of a code, "?" when it is none of them. A code is a plain number: which family
    found a failure is said in the failure's own words, never worked out of the code."""
    return _CODE_NAMES.get(int(status), "?")


# ---- structures: field for field as in the headers --------------------------------

class psum_obj_scalar_desc(c.Structure):    # desc/scalar_desc.hpp
    _fields_ = [("name", c.c_char_p),
                ("kind", c.c_int)]          # PSUM_SCALAR_*


class psum_scalar_value(c.Union):           # desc/scalar_desc.hpp: the member of its kind holds it, the rest are 0
    _fields_ = [("f64", c.c_double), ("f32", c.c_float), ("i64", c.c_int64), ("u64", c.c_uint64), ("i32", c.c_int32),
                ("u32", c.c_uint32), ("i16", c.c_int16), ("u16", c.c_uint16), ("i8", c.c_int8), ("u8", c.c_uint8),
                ("b", c.c_int), ("c", c.c_char)]


class psum_obj_grid_desc(c.Structure):      # desc/grid_desc.hpp
    _fields_ = [("name", c.c_char_p),
                ("dim", c.c_int),           # 1..3
                ("lower", c.c_double * 3),  # dim doubles
                ("upper", c.c_double * 3),  # dim doubles
                ("cell_count", c.c_int * 3)]  # CELLS per axis


class psum_obj_field_desc(c.Structure):     # desc/field_desc.hpp
    _fields_ = [("name", c.c_char_p),
                ("dim", c.c_int),           # 1..3
                ("on_device", c.c_int),     # 1: device field / 0: host field
                ("quantity_size", c.c_int),  # 1..3 (1d: 1 only)
                ("scalar_kind", c.c_int),   # PSUM_SCALAR_DOUBLE / _FLOAT
                ("lower", c.c_double * 3),
                ("upper", c.c_double * 3),
                ("node_counts", c.c_int * 3)]  # nodes per axis (cells + 1)


class psum_obj_species_desc(c.Structure):   # desc/species_desc.hpp
    _fields_ = [("name", c.c_char_p),
                ("dim", c.c_int),           # 1..3
                ("has_global_mass", c.c_int), ("global_mass", c.c_double),
                ("has_global_charge", c.c_int), ("global_charge", c.c_double),
                ("has_global_weight", c.c_int), ("global_weight", c.c_double)]


class psum_obj_particle_vector_desc(c.Structure):   # desc/particle_vector_desc.hpp
    _fields_ = [("name", c.c_char_p),
                ("dim", c.c_int),           # of the particles it holds, 1..3
                ("on_device", c.c_int)]     # 1: a device_vector<P> on the device / 0: a std::vector<P> on the host


class psum_error(c.Structure):              # what the engine still holds of a failure
    _fields_ = [("status", c.c_int),        # the code of the most recent call that failed; PSUM_OK once the failure is taken
                ("message", c.c_char * PSUM_ERROR_MESSAGE_MAX)]   # the failure in words: what was wrong and to what


class psum_failure(c.Structure):            # a failure taken whole: its notes are memory the runtime made
    _fields_ = [("status", c.c_int),        # the code of the most recent call that failed
                ("count", c.c_int),         # how many notes: lengths has that many entries, notes that many strings
                ("lengths", P(c.c_int)),    # the length of each note, its terminator not counted
                ("notes", P(c.c_char_p))]   # each note, terminated


class psum_universe_info(c.Structure):      # out: 0 = double / cartesian, 1 = float / axisymmetric, for the first six
    _fields_ = [(n, c.c_int) for n in ("dim_mask", "pos_scalar", "vel_scalar", "e_order", "b_order", "auto_wrap", "enable_float_fields",
                                       "particle_has_mass", "particle_has_charge", "particle_has_weight", "particle_has_random_seed")]


class psum_queue_info(c.Structure):         # the queue the engine works on, told in plain values
    _fields_ = [("device", c.c_char * 256),  # the device's name, "" when it tells none
                ("vendor", c.c_char * 256),  # the device's vendor, "" when it tells none
                ("platform", c.c_char * 256),  # the platform's name, "" when it tells none
                ("kind", c.c_int),           # the device's kind: 0 host, 1 CPU, 2 GPU, 3 accelerator
                ("in_order", c.c_int)]       # 1: kernels on the queue run in order; 0: they may run out of order


class psum_opt_leapfrog_desc(c.Structure):  # one leapfrog step (E-only kick + drift), runtime-fused deposit
    _fields_ = [("species", c.c_char_p), ("e_field", c.c_char_p),   # a device field, by name
                ("e_id", c.c_int),          # strategy id, see PSUM_E_*
                ("dt", c.c_double),
                ("deposit_field", c.c_char_p),  # NULL: no deposit (gate uses e_field grid)
                ("q_m", c.c_double),        # NaN: see the particle constants
                ("deposit_weight", c.c_double)]  # NaN: see the particle constants


class psum_opt_boris_desc(c.Structure):     # one boris step (E + B rotation), runtime-fused deposit
    _fields_ = [("species", c.c_char_p), ("e_field", c.c_char_p), ("b_field", c.c_char_p),
                ("e_id", c.c_int), ("b_id", c.c_int),
                ("dt", c.c_double),
                ("deposit_field", c.c_char_p),  # NULL: no deposit (gate uses e_field grid)
                ("q_m", c.c_double),        # NaN: see the particle constants
                ("deposit_weight", c.c_double)]  # NaN: see the particle constants


class psum_opt_drift_desc(c.Structure):     # free flight (x += v dt); deposit (and its gate) only with a field
    _fields_ = [("species", c.c_char_p),
                ("dt", c.c_double),
                ("e_id", c.c_int),          # deposit mapping
                ("deposit_field", c.c_char_p),  # NULL: plain drift, no gate
                ("deposit_weight", c.c_double)]  # NaN: see the particle constants


class psum_opt_deposit_desc(c.Structure):   # standalone deposit of a whole species onto a scalar field
    _fields_ = [("species", c.c_char_p), ("field", c.c_char_p),   # a device field, by name
                ("e_id", c.c_int),
                ("weight", c.c_double),    # what one particle lays; NaN: by kind, off the species' own
                ("kind", c.c_int)]          # PSUM_DEPOSIT_CHARGE or PSUM_DEPOSIT_COUNT: the weight x charge, or the weight alone


class psum_particles_export(c.Structure):   # read-back arrays; NULL: the shape only, or a property the universe does not carry
    _fields_ = [("count", c.c_size_t),      # filled by the runtime
                ("dim", c.c_int),           # filled by the runtime
                ("pos", P(c.c_double)),     # dim*count doubles, or NULL
                ("vel", P(c.c_double)),     # dim*count doubles, or NULL
                ("mass", P(c.c_double)),    # count doubles, or NULL
                ("charge", P(c.c_double)),  # count doubles, or NULL
                ("weight", P(c.c_double)),  # count doubles, or NULL
                ("random_seed", P(c.c_uint32))]   # count values, or NULL


class psum_opt_stl_geometry(c.Structure):     # an STL geometry
    _fields_ = [("file", c.c_char_p),       # STL file, ascii or binary
                ("scale", c.c_double),      # vertex multiplier, 0 or 1 = as is
                ("translate", P(c.c_double))]  # 3 doubles, or NULL


class psum_opt_stl_geometries(c.Structure):     # stl geometries as a list, referred to by index: by a poisson body, by a material
    _fields_ = [("items", P(psum_opt_stl_geometry)),  # count entries, or NULL
                ("count", c.c_int)]


class psum_opt_poisson_conductor_body_desc(c.Structure):
    _fields_ = [("body", c.c_int),          # index into psum_opt_poisson_desc.bodies
                ("name", c.c_char_p),       # names the managed double holding the value
                ("value", c.c_double)]      # potential the body is held at, to start with; NaN: the double of that name as it is


class psum_opt_poisson_dielectric_body_desc(c.Structure):
    _fields_ = [("body", c.c_int),          # index into psum_opt_poisson_desc.bodies
                ("epsilon", c.c_double)]    # permittivity inside it


class psum_opt_poisson_desc(c.Structure):   # a poisson slot setup
    _fields_ = [("solver_kind", c.c_int),   # PSUM_POISSON_1D / 2D_CARTESIAN / ...
                ("bc_kinds", P(c.c_int)),   # 2*dim entries, PSUM_BC_*
                ("robin_center", P(c.c_double)),  # dim doubles, Robin only
                ("grid", c.c_char_p),
                ("backend", c.c_char_p),    # NULL/"" = native
                ("options", c.c_char_p),    # NULL/"" = defaults
                ("epsilon", c.c_double),    # permittivity outside the dielectric bodies
                ("bodies", psum_opt_stl_geometries),  # the geometries; conductor and dielectric bodies refer to them by index
                ("conductor_bodies", P(psum_opt_poisson_conductor_body_desc)),  # conductor_body_count entries, or NULL
                ("conductor_body_count", c.c_int),
                ("dielectric_bodies", P(psum_opt_poisson_dielectric_body_desc)),  # dielectric_body_count entries, or NULL
                ("dielectric_body_count", c.c_int),
                ("body_mapping", c.c_int),  # PSUM_BODY_*
                ("body_slice_z", c.c_double)]


class psum_opt_material_desc(c.Structure):     # one material: a kind with its parameters, on one stl file (its index into the set's stls)
    _fields_ = [("kind", c.c_int),          # PSUM_MATERIAL_*
                ("diffuse_policy", c.c_int),  # PSUM_DIFFUSE_*: how an atom leaves it
                ("wall_temperature_name", c.c_char_p),
                ("wall_temperature", c.c_double),
                ("voltage_threshold_name", c.c_char_p),
                ("voltage_threshold", c.c_double),
                ("stl", c.c_int),            # index into psum_opt_particle_boundary_set_desc.stls: the file that is this material
                ("record_vector", c.c_char_p),  # a record's: the particle vector what met it is put in
                ("charge_field", c.c_char_p)]   # a dielectric's: the field the charge it takes is laid on


class psum_opt_particle_boundary_set_desc(c.Structure):   # the engine's one particle boundary: the stl files and the materials on them.
    _fields_ = [("stls", psum_opt_stl_geometries),  # the surfaces: a file each; the materials refer to them by index
                ("materials", P(psum_opt_material_desc)),  # material_count entries, each on one of the files
                ("material_count", c.c_int)]


class psum_material_collected(c.Structure):   # what one (material, population) has collected
    _fields_ = [("count", c.c_double),      # particles
                ("charge", c.c_double),     # sum of weight x charge
                ("mass", c.c_double),       # sum of weight x mass
                ("momentum", c.c_double * 3),  # sum of weight x mass x velocity
                ("energy", c.c_double)]     # sum of weight x 1/2 m v^2


class psum_field_shape(c.Structure):        # shape of one field, filled by the runtime
    _fields_ = [("dim", c.c_int),
                ("node_counts", c.c_int * 3),  # NODES per axis
                ("quantity_size", c.c_int),
                ("scalar_kind", c.c_int)]   # PSUM_SCALAR_DOUBLE or PSUM_SCALAR_FLOAT


STRUCTURES = (psum_obj_scalar_desc, psum_scalar_value, psum_obj_grid_desc, psum_obj_field_desc, psum_obj_species_desc,
              psum_obj_particle_vector_desc, psum_error, psum_failure, psum_universe_info, psum_queue_info,
              psum_opt_leapfrog_desc, psum_opt_boris_desc,
              psum_opt_drift_desc, psum_opt_deposit_desc, psum_particles_export, psum_opt_stl_geometry,
              psum_opt_stl_geometries, psum_opt_poisson_conductor_body_desc, psum_opt_poisson_dielectric_body_desc,
              psum_opt_poisson_desc, psum_field_shape, psum_opt_material_desc, psum_opt_particle_boundary_set_desc,
              psum_material_collected)

CONSTANTS = (              "PSUM_OK", "PSUM_ERR_ARG", "PSUM_ERR_NOT_FOUND", "PSUM_ERR_EXISTS", "PSUM_ERR_UNSUPPORTED",
               "PSUM_ERR_BACKEND", "PSUM_ERR_OVERFLOW", "PSUM_ERR_IO", "PSUM_ERR_CONFLICT_TYPE",
               "PSUM_ERR_CONFLICT_VALUE", "PSUM_ERR_EXCEPTION", "PSUM_ERROR_MESSAGE_MAX", "PSUM_SCALAR_DOUBLE", "PSUM_SCALAR_FLOAT",
              "PSUM_SCALAR_INT", "PSUM_SCALAR_INT64", "PSUM_SCALAR_UINT64", "PSUM_SCALAR_UINT32",
              "PSUM_SCALAR_INT16", "PSUM_SCALAR_UINT16", "PSUM_SCALAR_INT8", "PSUM_SCALAR_UINT8", "PSUM_SCALAR_BOOL",
              "PSUM_SCALAR_CHAR", "PSUM_E_GRADIENT_CARTESIAN", "PSUM_E_GRADIENT_AXISYM", "PSUM_E_DIRECT_CARTESIAN",
              "PSUM_E_DIRECT_AXISYM", "PSUM_B_CARTESIAN", "PSUM_B_AXISYM", "PSUM_POISSON_1D",
              "PSUM_POISSON_2D_CARTESIAN", "PSUM_POISSON_2D_AXISYMMETRIC", "PSUM_POISSON_3D", "PSUM_BC_PERIODIC",
              "PSUM_BC_DIRICHLET", "PSUM_BC_ROBIN", "PSUM_BC_NEUMANN", "PSUM_GEOMETRY_CARTESIAN",
              "PSUM_GEOMETRY_AXISYMMETRIC", "PSUM_BOUNDARY_FULL_VOLUME", "PSUM_BOUNDARY_HALF_VOLUME", "PSUM_BODY_SLICE",
              "PSUM_REDUCE_SUM", "PSUM_REDUCE_MAX", "PSUM_REDUCE_MIN", "PSUM_BODY_PROJECT", "PSUM_STRATEGY_AXISYMMETRIC",
              "PSUM_STRATEGY_DIRECT", "PSUM_E_ORDER", "PSUM_B_ORDER", "PSUM_DIM_MASK", "PSUM_AUTO_WRAP",
              "PSUM_ENABLE_FLOAT_FIELDS", "PSUM_BIND_MASS", "PSUM_BIND_CHARGE", "PSUM_BIND_WEIGHT", "PSUM_BIND_SEED",
              "PSUM_MATERIAL_CONDUCTOR", "PSUM_MATERIAL_DIELECTRIC", "PSUM_MATERIAL_DOWNSTREAM", "PSUM_MATERIAL_COUNT",
              "PSUM_MATERIAL_TRANSPARENT_COUNT", "PSUM_MATERIAL_RECORD", "PSUM_MATERIAL_TRANSPARENT_RECORD", "PSUM_N_MATERIAL",
              "PSUM_POPULATION_ELECTRON", "PSUM_POPULATION_ION",
               "PSUM_POPULATION_ATOM", "PSUM_N_POPULATION", "PSUM_DIFFUSE_KEEP_SPEED", "PSUM_DIFFUSE_WALL_TEMPERATURE",
               "PSUM_DEPOSIT_CHARGE", "PSUM_DEPOSIT_COUNT")

# ---- the ports: name -> (what it returns, what it takes) -----------------------------
_E, _i, _d, _n, _s = psum_engine_t, c.c_int, c.c_double, c.c_size_t, text
_pi, _pd, _pn = P(c.c_int), P(c.c_double), P(c.c_size_t)
# an object as the ports that address one take it: its descriptor
_C, _G, _F, _S, _V = (P(t) for t in (psum_obj_scalar_desc, psum_obj_grid_desc, psum_obj_field_desc, psum_obj_species_desc,
                                 psum_obj_particle_vector_desc))

SIGNATURES = {
    "psum_engine_create": (_E, ()),          # NULL when no engine can be made
    "psum_engine_destroy": (_i, (_E,)),
    "psum_engine_universe_info": (_i, (_E, P(psum_universe_info))),
    "psum_engine_queue_info": (_i, (_E, P(psum_queue_info))),
    "psum_engine_last_error": (_i, (_E, P(psum_error))),
    "psum_engine_last_error_take": (_i, (_E, P(psum_failure))),
    "psum_engine_last_error_release": (_i, (_E, P(psum_failure))),

    # ---- grids
    "psum_engine_grid_create": (_i, (_E, _G)),
    "psum_engine_grid_desc_get": (_i, (_E, _s, _G)),

    # ---- fields: device and host, told by the descriptor
    "psum_engine_field_create": (_i, (_E, _F, _G)),
    "psum_engine_field_desc_get": (_i, (_E, _s, _F)),
    "psum_engine_field_fill": (_i, (_E, _F, _d)),
    "psum_engine_field_set_zero": (_i, (_E, _F)),
    "psum_engine_field_add": (_i, (_E, _F, _d)),
    "psum_engine_field_axpby": (_i, (_E, _d, _F, _d, _F)),   # y = a * x + b * y node by node: a, x, b, y
    "psum_engine_field_copy": (_i, (_E, _F, _F)),
    "psum_engine_field_get_node": (_i, (_E, _F, _pi, _pd)),
    "psum_engine_field_interp": (_i, (_E, _F, _i, _pd, _n, _pd)),   # the values at points: the order, the points (count x dim), count, out (count x quantity_size)
    "psum_engine_field_shape": (_i, (_E, _F, P(psum_field_shape))),
    "psum_engine_deposit_to_density": (_i, (_E, _F, _i, _i, _d)),   # the geometry, the boundary measure, the scale
    "psum_engine_field_save_mas": (_i, (_E, _F, _s)),
    "psum_engine_field_get_block": (_i, (_E, _F, _pd)),
    "psum_engine_field_set_block": (_i, (_E, _F, _pd)),
    "psum_engine_field_fill_vector": (_i, (_E, _F, _pd)),
    "psum_engine_field_reduce": (_i, (_E, _F, _i, _pd)),
    "psum_engine_field_integral": (_i, (_E, _F, _i, _i, _pd)),
    "psum_engine_field_load_mas": (_i, (_E, _F, _s)),
    "psum_engine_field_plot": (_i, (_E, _F, _s, _s, _d)),

    # ---- species
    "psum_engine_particles_create": (_i, (_E, _S)),
    "psum_engine_species_desc_get": (_i, (_E, _s, _S)),
    "psum_engine_particles_append": (_i, (_E, _S, _pd, _pd)),
    "psum_engine_particles_append_n": (_i, (_E, _S, _n, _pd, _pd)),
    "psum_engine_particles_append_deposit": (_i, (_E, _S, _n, _pd, _pd, _F, _i, _d, _pn)),
    "psum_engine_particles_count": (_i, (_E, _S, _pn)),
    "psum_engine_particles_size": (_i, (_E, _S, _pn, _pi)),
    "psum_engine_particles_compress": (_i, (_E, _S)),
    "psum_engine_particles_get": (_i, (_E, _S, _n, _pd, _pd)),
    "psum_engine_particles_get_all": (_i, (_E, _S, P(psum_particles_export))),
    "psum_engine_leave_buffer_get": (_i, (_E, _S, P(psum_particles_export))),
    "psum_engine_species_save_mas": (_i, (_E, _S, _s)),
    "psum_engine_species_load_mas": (_i, (_E, _S, _s)),

    # ---- the material set: the surfaces a push deals every particle that meets one as the material on it has it
    "psum_engine_particle_boundary_init": (_i, (_E, P(psum_opt_particle_boundary_set_desc))),   # builds it: one per engine
    "psum_engine_population_register": (_i, (_E, _S, P(c.c_int), _i)),  # species, count entries; their populations, as many
    "psum_engine_material_collected_get": (_i, (_E, _i, _i, P(psum_material_collected))),   # material, population (-1: every one)
    "psum_engine_material_collected_reset": (_i, (_E, _i, _i)),

    # ---- scalars
    "psum_engine_scalar_create": (_i, (_E, _C)),
    "psum_engine_scalar_desc_get": (_i, (_E, _s, _C)),
    "psum_engine_scalar_get_int": (_i, (_E, _C, _pi)),
    "psum_engine_scalar_get_double": (_i, (_E, _C, _pd)),
    "psum_engine_scalar_set_int": (_i, (_E, _C, _i)),
    "psum_engine_scalar_set_double": (_i, (_E, _C, _d)),
    "psum_engine_scalar_get": (_i, (_E, _C, P(psum_scalar_value))),
    "psum_engine_scalar_set": (_i, (_E, _C, P(psum_scalar_value))),

    # ---- particle vectors
    "psum_engine_particle_vector_create": (_i, (_E, _V)),
    "psum_engine_particle_vector_desc_get": (_i, (_E, _s, _V)),
    "psum_engine_particle_vector_count": (_i, (_E, _V, _pn)),
    "psum_engine_particle_vector_get_all": (_i, (_E, _V, P(psum_particles_export))),
    "psum_engine_particle_vector_load_mas": (_i, (_E, _V, _s)),
    "psum_engine_particle_vector_save_mas": (_i, (_E, _V, _s)),
    "psum_engine_particle_vector_clear": (_i, (_E, _V)),      # the vector holds nothing after
    "psum_engine_species_insert": (_i, (_E, _S, _V)),

    # ---- poisson
    "psum_engine_poisson_init": (_i, (_E, P(psum_opt_poisson_desc))),
    "psum_engine_poisson_set_bc_value": (_i, (_E, _i, _i, _d)),
    "psum_engine_poisson_set_body_value": (_i, (_E, _C, _d)),
    "psum_engine_poisson_solve": (_i, (_E, _i, _F, _F)),

    # ---- particle operations: the fields are device fields
    "psum_engine_drift": (_i, (_E, P(psum_opt_drift_desc))),
    "psum_engine_leapfrog": (_i, (_E, P(psum_opt_leapfrog_desc))),
    "psum_engine_boris": (_i, (_E, P(psum_opt_boris_desc))),
    "psum_engine_deposit": (_i, (_E, P(psum_opt_deposit_desc))),

    # ---- an engine as a file, and back; the models of the particle files
    "psum_engine_save": (_i, (_E, _s)),
    "psum_engine_restore": (_E, (_s,)),
    "psum_engine_particle_mas_prototype": (_i, (_E, _i, _s)),
    "psum_engine_particle_vector_mas_prototype": (_i, (_E, _i, _s)),
}

# ---- the library -------------------------------------------------------------------
_lib = None
library_path = None


def _load():
    """Finds and loads psumrt.so. Local to this process: nothing of it is offered to another module."""
    global _lib, library_path
    runtime = os.environ.get("PSUM_RUNTIME_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runtime")
    path = os.environ.get("PSUM_PSUMRT") or os.path.join(runtime, "bin", "psumrt.so")
    try:
        _lib = c.CDLL(os.path.abspath(path))
    except OSError as e:
        raise ImportError("Cannot load the runtime library %s (%s). Build it (`make` in runtime/) and load the "
                          "environment (source env_load.sh) first." % (path, e)) from e
    library_path = os.path.abspath(path)
    return _lib


def __getattr__(name):
    """A port, the first time it is named: the library's function with its signature."""
    signature = SIGNATURES.get(name)
    if signature is None:
        raise AttributeError("module 'pypsum.capi' has no attribute %r" % name)
    function = getattr(_lib or _load(), name)
    function.restype, function.argtypes = signature[0], list(signature[1])
    globals()[name] = function
    return function
