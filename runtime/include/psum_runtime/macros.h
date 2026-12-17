#ifndef PSUM_RUNTIME_MACROS_H
#define PSUM_RUNTIME_MACROS_H

/* Every PSUM_* constant and macro of the runtime, in one place: the C interface and whatever
 * inside uses the values include this, so no file assumes what a value means. */

/* how much room psum_error.message has; the whole of a longer text is had with
 * psum_engine_last_error_take */
#define PSUM_ERROR_MESSAGE_MAX 1024

/* scalar kinds: the scalar types a mas file holds */
enum { PSUM_SCALAR_DOUBLE = 0, PSUM_SCALAR_FLOAT = 1, PSUM_SCALAR_INT = 2,
       PSUM_SCALAR_INT64 = 3, PSUM_SCALAR_UINT64 = 4, PSUM_SCALAR_UINT32 = 5,
       PSUM_SCALAR_INT16 = 6, PSUM_SCALAR_UINT16 = 7, PSUM_SCALAR_INT8 = 8,
       PSUM_SCALAR_UINT8 = 9, PSUM_SCALAR_BOOL = 10, PSUM_SCALAR_CHAR = 11 };

/* E strategy ids: bit 2 = direct (else gradient), bit 1 = axisymmetric (else cartesian) */
enum { PSUM_E_GRADIENT_CARTESIAN = 0, PSUM_E_GRADIENT_AXISYM = 1, PSUM_E_DIRECT_CARTESIAN = 2, PSUM_E_DIRECT_AXISYM = 3 };
/* B strategy ids: bit 1 = axisymmetric (else cartesian) */
enum { PSUM_B_CARTESIAN = 0, PSUM_B_AXISYM = 1 };
/* the bits a strategy id is read by */
enum { PSUM_STRATEGY_AXISYMMETRIC = 1, PSUM_STRATEGY_DIRECT = 2 };

/* solver kinds: one slot per dimension; the 2d slot is cartesian or axisymmetric */
enum { PSUM_POISSON_1D = 0, PSUM_POISSON_2D_CARTESIAN, PSUM_POISSON_2D_AXISYMMETRIC, PSUM_POISSON_3D };
/* per-face condition kinds; periodic faces stay unset inside the solvers */
enum { PSUM_BC_PERIODIC = 0, PSUM_BC_DIRICHLET = 1, PSUM_BC_ROBIN = 2, PSUM_BC_NEUMANN = 3 };
/* poisson boundary face indices for bc_kinds and boundary_index, per dimension */
enum { PSUM_FACE_1D_L = 0, PSUM_FACE_1D_R = 1 };
enum { PSUM_FACE_2D_N = 0, PSUM_FACE_2D_S = 1, PSUM_FACE_2D_E = 2, PSUM_FACE_2D_W = 3 };
enum { PSUM_FACE_3D_XPOS = 0, PSUM_FACE_3D_XNEG = 1,
       PSUM_FACE_3D_YPOS = 2, PSUM_FACE_3D_YNEG = 3,
       PSUM_FACE_3D_ZPOS = 4, PSUM_FACE_3D_ZNEG = 5 };

/* geometry kinds for the density conversion */
enum { PSUM_GEOMETRY_CARTESIAN = 0, PSUM_GEOMETRY_AXISYMMETRIC = 1 };
/* consider the incomplete volume of element on the edge or not  */
enum { PSUM_BOUNDARY_FULL_VOLUME = 0, PSUM_BOUNDARY_HALF_VOLUME = 1 };
/* per-face boundary handling for potential-to-E-field central difference (indexed by PSUM_FACE_*) */
enum { PSUM_DIFF_ONE_SIDED_1ST = 0, PSUM_DIFF_ONE_SIDED_2ND = 1, PSUM_DIFF_PERIODIC = 2, PSUM_DIFF_SYMMETRIC = 3 };
/* how a field reduce folds its nodes: one number per component */
enum { PSUM_REDUCE_SUM = 0, PSUM_REDUCE_MAX = 1, PSUM_REDUCE_MIN = 2 };

/* what a particle deposit: its weight x charge or its weight alone */
enum { PSUM_DEPOSIT_CHARGE = 0, PSUM_DEPOSIT_COUNT = 1 };

/* how a 2d cartesian grid reads a body: cut it at z = body_slice_z, or keep every (x, y) whose
 * vertical line meets it */
enum { PSUM_BODY_SLICE = 0, PSUM_BODY_PROJECT = 1 };

enum { PSUM_MATERIAL_CONDUCTOR = 0, PSUM_MATERIAL_DIELECTRIC = 1, PSUM_MATERIAL_DOWNSTREAM = 2,
       PSUM_MATERIAL_COUNT = 3, PSUM_MATERIAL_TRANSPARENT_COUNT = 4, PSUM_MATERIAL_RECORD = 5,
       PSUM_MATERIAL_TRANSPARENT_RECORD = 6, PSUM_N_MATERIAL = 7 };
/* what a species is for material set */
enum { PSUM_POPULATION_ELECTRON = 0, PSUM_POPULATION_ION = 1, PSUM_POPULATION_ATOM = 2, PSUM_N_POPULATION = 3 };
/* how an atom leaves a wall */
enum { PSUM_DIFFUSE_KEEP_SPEED = 0, PSUM_DIFFUSE_WALL_TEMPERATURE = 1 };

/* The universe of a build is configured by compile-time definitions; a definition given on the
 * compiler's command line wins, otherwise the default here applies. */
#ifndef PSUM_POS_SCALAR
#define PSUM_POS_SCALAR double
#endif
#ifndef PSUM_VEL_SCALAR
#define PSUM_VEL_SCALAR double
#endif
#ifndef PSUM_E_ORDER
#define PSUM_E_ORDER 1
#endif
#ifndef PSUM_B_ORDER
#define PSUM_B_ORDER 1
#endif
#ifndef PSUM_DIM_MASK
#define PSUM_DIM_MASK 8
#endif
#ifndef PSUM_AUTO_WRAP
#define PSUM_AUTO_WRAP 0
#endif
#ifndef PSUM_ENABLE_FLOAT_FIELDS
#define PSUM_ENABLE_FLOAT_FIELDS 0
#endif
/* the properties a particle of this build carries beyond pos/vel */
#ifndef PSUM_BIND_MASS
#define PSUM_BIND_MASS 0
#endif
#ifndef PSUM_BIND_CHARGE
#define PSUM_BIND_CHARGE 0
#endif
#ifndef PSUM_BIND_WEIGHT
#define PSUM_BIND_WEIGHT 0
#endif
#ifndef PSUM_BIND_SEED
#define PSUM_BIND_SEED 0
#endif

#endif /* PSUM_RUNTIME_MACROS_H */
