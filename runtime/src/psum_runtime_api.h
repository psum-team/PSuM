#ifndef PSUM_RUNTIME_API_H
#define PSUM_RUNTIME_API_H

#include <stddef.h>   /* size_t */

/* The code of every int-returning port: one system from the managers to here,
 * with the functions that decode it. */
#include "status.hpp"

/* Object descriptors: one header per descriptor family. Each is valid C.
 * Included here so that this remains the single entry point of the C
 * interface. */
#include "desc/scalar_desc.hpp"
#include "desc/grid_desc.hpp"
#include "desc/field_desc.hpp"
#include "desc/species_desc.hpp"
#include "desc/particle_vector_desc.hpp"

/* C interface of the PSuM runtime. Including object-manager, I/O and PIC algorithm calls.
 * The universe (a series of compile configuration, see universe.hpp) will determine the ability closure but will not effect the runtime API. */

typedef struct psum_engine_handle* psum_engine_t;

/* The most recent failed call on an engine, in more than its code. Filled by
 * psum_engine_last_error; meaningful once a port has returned a non-zero code. */
typedef struct psum_error {
    int status;                /* the code of the most recent call that failed; PSUM_OK once the failure is taken */
    char message[PSUM_ERROR_MESSAGE_MAX];   /* the failure in words: what was wrong and to what  */
} psum_error;

/* runtime universe introspection (out): scalars as 0=double / 1=float, the switches as 0/1 */
typedef struct psum_universe_info {
    int dim_mask;
    int pos_scalar;
    int vel_scalar;
    int e_order;
    int b_order;
    int auto_wrap;               /* 1: positions wrap automatically (see AutoWrap) */
    int enable_float_fields;
} psum_universe_info;

/* the queue the engine works on, told in plain values (out) */
typedef struct psum_queue_info {
    char device[256];       /* the device's name, "" when it tells none */
    char vendor[256];       /* the device's vendor, "" when it tells none */
    char platform[256];     /* the platform's name, "" when it tells none */
    int kind;               /* the device's kind: 0 host, 1 CPU, 2 GPU, 3 accelerator */
    int in_order;           /* 1: kernels on the queue run in order; 0: they may run out of order */
} psum_queue_info;

#ifdef __cplusplus
extern "C" {
#endif

int psum_engine_universe_info(psum_engine_t engine, psum_universe_info* info);
int psum_engine_queue_info(psum_engine_t engine, psum_queue_info* info);

/* E strategy ids: bit 2 = direct (else gradient), bit 1 = axisymmetric (else cartesian). */
enum { PSUM_E_GRADIENT_CARTESIAN = 0, PSUM_E_GRADIENT_AXISYM = 1, PSUM_E_DIRECT_CARTESIAN = 2, PSUM_E_DIRECT_AXISYM = 3 };
/* B strategy ids: bit 1 = axisymmetric (else cartesian). */
enum { PSUM_B_CARTESIAN = 0, PSUM_B_AXISYM = 1 };

/* solver kinds: one slot per dimension; the 2d slot is cartesian or axisymmetric */
enum { PSUM_POISSON_1D = 0, PSUM_POISSON_2D_CARTESIAN, PSUM_POISSON_2D_AXISYMMETRIC, PSUM_POISSON_3D };
/* per-edge condition kinds; periodic edges stay unset inside the solvers */
enum { PSUM_BC_PERIODIC = 0, PSUM_BC_DIRICHLET = 1, PSUM_BC_ROBIN = 2, PSUM_BC_NEUMANN = 3 };

/* geometry kinds for the density conversion */
enum { PSUM_GEOMETRY_CARTESIAN = 0, PSUM_GEOMETRY_AXISYMMETRIC = 1 };

/* NULL when no engine can be made */
psum_engine_t psum_engine_create(void);

/* out = the failure as the engine still holds it, all zeroes when it holds none. Changes nothing */
int psum_engine_last_error(psum_engine_t engine, psum_error* out);

typedef struct psum_failure {
    int status;          /* the code of the most recent call that failed */
    int count;           /* how many notes: lengths has that many entries, notes that many strings */
    int* lengths;        /* the length of each note, its terminator not counted */
    char** notes;        /* each note, terminated */
} psum_failure;

/* out = the failure and all its notes, and the engine forgets both. status = PSUM_OK if nothing to take. 
 * The notes are memory the runtime made: give it back with psum_engine_last_error_release. */
int psum_engine_last_error_take(psum_engine_t engine, psum_failure* out);

int psum_engine_last_error_release(psum_engine_t engine, psum_failure* failure);

// ---------- operator descriptors and query structs -------------------

/* one leapfrog step (E-only kick + drift), runtime-fused deposit */
typedef struct psum_opt_leapfrog_desc {
    const char* species;
    const char* e_field;
    int e_id;                    /* strategy id, see PSUM_E_* */
    double dt;
    const char* deposit_field;   /* NULL: no deposit (gate uses e_field grid) */
    double q_m;                  /* charge-to-mass ratio; NaN: see the particle constants */
    double deposit_weight;       /* weight x charge per particle; NaN: see the particle constants */
} psum_opt_leapfrog_desc;

/* one boris step (E + B rotation), runtime-fused deposit */
typedef struct psum_opt_boris_desc {
    const char* species;
    const char* e_field;
    const char* b_field;
    int e_id;
    int b_id;
    double dt;
    const char* deposit_field;   /* NULL: no deposit (gate uses e_field grid) */
    double q_m;                  /* charge-to-mass ratio; NaN: see the particle constants */
    double deposit_weight;       /* weight x charge per particle; NaN: see the particle constants */
} psum_opt_boris_desc;

/* free flight (x += v dt); deposit (and its gate) only with a field */
typedef struct psum_opt_drift_desc {
    const char* species;
    double dt;
    int e_id;                    /* deposit mapping */
    const char* deposit_field;   /* NULL: plain drift, no gate */
    double deposit_weight;       /* weight x charge per particle; NaN: see the particle constants */
} psum_opt_drift_desc;

/* standalone deposit of a whole species onto a scalar field */
typedef struct psum_opt_deposit_desc {
    const char* species;
    const char* field;
    int e_id;
    double weight;               /* weight x charge per particle; NaN: see the particle constants */
} psum_opt_deposit_desc;

/* read-back arrays; pass pos/vel NULL to query shapes only */
typedef struct psum_readback {
    size_t count;                /* filled by the runtime */
    int dim;                     /* filled by the runtime */
    double* pos;                 /* dim*count doubles, or NULL */
    double* vel;                 /* dim*count doubles, or NULL */
} psum_readback;

typedef struct psum_opt_poisson_body_desc {
    const char* file;            /* STL file, ascii or binary */
    double scale;                /* vertex multiplier, 0 or 1 = as is */
    const double* translate;     /* 3 doubles, or NULL */
} psum_opt_poisson_body_desc;

typedef struct psum_opt_poisson_conductor_body_desc {
    int body;                    /* index into psum_opt_poisson_desc.bodies */
    const char* name;            /* names the managed double holding the value */
    double value;                /* potential the body is held at, to start with */
} psum_opt_poisson_conductor_body_desc;

typedef struct psum_opt_poisson_dielectric_body_desc {
    int body;                    /* index into psum_opt_poisson_desc.bodies */
    double epsilon;              /* permittivity inside it */
} psum_opt_poisson_dielectric_body_desc;

/* how a 2d cartesian grid reads a body: cut it at z = body_slice_z, or keep
 * every (x, y) whose vertical line meets it */
enum { PSUM_BODY_SLICE = 0, PSUM_BODY_PROJECT = 1 };

/* a poisson slot setup */
typedef struct psum_opt_poisson_desc {
    int solver_kind;             /* PSUM_POISSON_1D / 2D_CARTESIAN / ... */
    const int* bc_kinds;         /* 2*dim entries, PSUM_BC_* */
    const double* robin_center;  /* dim doubles, Robin only */
    const char* grid;
    const char* backend;         /* NULL/"" = native */
    const char* options;         /* NULL/"" = defaults */
    double epsilon;              /* permittivity outside the dielectric bodies */
    /* bodies are for the 2d and 3d slots. The 1d slot takes none */
    const psum_opt_poisson_body_desc* bodies;                       /* body_count entries, or NULL */
    int body_count;
    const psum_opt_poisson_conductor_body_desc* conductor_bodies;   /* conductor_body_count entries, or NULL */
    int conductor_body_count;
    const psum_opt_poisson_dielectric_body_desc* dielectric_bodies; /* dielectric_body_count entries, or NULL */
    int dielectric_body_count;
    int body_mapping;
    double body_slice_z;
} psum_opt_poisson_desc;

/* shape of one field, filled by the runtime */
typedef struct psum_field_shape {
    int dim;
    int node_counts[3];          /* NODES per axis */
    int quantity_size;
    int scalar_kind;             /* PSUM_SCALAR_DOUBLE or PSUM_SCALAR_FLOAT */
} psum_field_shape;


int psum_engine_destroy(psum_engine_t engine);

int psum_engine_grid_create(psum_engine_t engine, psum_obj_grid_desc* grid);

int psum_engine_field_create(psum_engine_t engine, psum_obj_field_desc* field,
                             const char* grid_name);

int psum_engine_field_fill(psum_engine_t engine, const char* name, double value);

int psum_engine_particles_create(psum_engine_t engine, psum_obj_species_desc* species);

int psum_engine_scalar_create(psum_engine_t engine, psum_obj_scalar_desc* scalar);

int psum_engine_scalar_desc_get(psum_engine_t engine, const char* name, psum_obj_scalar_desc* out);

/* the value of a scalar. return or PSUM_ERR_CONFLICT_TYPE in failure. never makes new one */
int psum_engine_scalar_get_int(psum_engine_t engine, const char* name, int* out);
int psum_engine_scalar_get_double(psum_engine_t engine, const char* name, double* out);
int psum_engine_scalar_set_int(psum_engine_t engine, const char* name, int value);
int psum_engine_scalar_set_double(psum_engine_t engine, const char* name, double value);

/* pick up value by psum_scalar_value, suitable for any scalar kind. */
int psum_engine_scalar_get(psum_engine_t engine, const char* name, psum_scalar_value* out);
int psum_engine_scalar_set(psum_engine_t engine, const char* name, const psum_scalar_value* value);

/* create from name + necessary parameters and RETURN an authentic desc */
int psum_engine_field_create_on_grid(psum_engine_t engine,
                                     const char* field_name, const char* grid_name,
                                     int quantity_size, int scalar_kind, int on_device,
                                     psum_obj_field_desc* out);
/* typed desc query: decide existence and fill invariants of the named
 * object; NOT_FOUND, said by the family, when absent. */
int psum_engine_grid_desc_get(psum_engine_t engine, const char* name, psum_obj_grid_desc* out);

/* report { name + invariant } of a created object back into its descriptor
 * (python-side object model: create -> query -> identical). */
int psum_engine_species_desc_get(psum_engine_t engine, const char* name, psum_obj_species_desc* out);
int psum_engine_field_desc_get(psum_engine_t engine, const char* name, psum_obj_field_desc* out);

int psum_engine_particle_vector_create(psum_engine_t engine, psum_obj_particle_vector_desc* vector);

int psum_engine_particle_vector_desc_get(psum_engine_t engine, const char* name, psum_obj_particle_vector_desc* out);

int psum_engine_particle_vector_count(psum_engine_t engine, const char* name, size_t* count);

int psum_engine_species_insert(psum_engine_t engine, const char* species, const psum_obj_particle_vector_desc* particles);

/* pos/vel point to `dim` doubles each (dim as given at creation). 
 * Return PSUM_ERR_UNSUPPORTED in a universe where particles carry more property than vel and pos.*/
int psum_engine_particles_append(psum_engine_t engine, const char* name, const double* pos, const double* vel);

/* batch append: pos/vel each hold dim*count doubles, one upload + insert */
int psum_engine_particles_append_n(psum_engine_t engine, const char* name,
                                   size_t count, const double* pos, const double* vel);

/* batch append + deposit in one shot */
int psum_engine_particles_append_deposit(psum_engine_t engine, const char* name,
                                         size_t count, const double* pos, const double* vel,
                                         const char* deposit_field, int e_id, double weight,
                                         size_t* accepted);

int psum_engine_particles_count(psum_engine_t engine, const char* name, size_t* count);

/* compacts the species: lazily deleted (invalid) slots are removed */
int psum_engine_particles_compress(psum_engine_t engine, const char* name);

int psum_engine_leave_buffer_get(psum_engine_t engine, const char* species, psum_readback* out);

/* shape queries so callers can size buffers exactly */
int psum_engine_particles_size(psum_engine_t engine, const char* name, size_t* count, int* dim);
/* node_counts needs room for 3 ints (only `dim` written) */
int psum_engine_field_shape(psum_engine_t engine, const char* name, psum_field_shape* shape);
int psum_engine_host_field_shape(psum_engine_t engine, const char* name, psum_field_shape* shape);

int psum_engine_particles_get(psum_engine_t engine, const char* name, size_t index, double* pos, double* vel);

/* bulk read-back: pos/vel each hold dim*valid_count doubles;
 * valid particles packed in order */
int psum_engine_particles_get_all(psum_engine_t engine, const char* name, double* pos, double* vel);

/* in-place += value on every node (background charge & friends) */
int psum_engine_field_add(psum_engine_t engine, const char* name, double value);
int psum_engine_host_field_add(psum_engine_t engine, const char* name, double value);
/* dst += src element-wise (matching dims/QS) */
int psum_engine_field_add_field(psum_engine_t engine, const char* dst, const char* src);
int psum_engine_host_field_add_field(psum_engine_t engine, const char* dst, const char* src);

int psum_engine_poisson_init(psum_engine_t engine, const psum_opt_poisson_desc* poisson);

int psum_engine_poisson_set_bc_value(psum_engine_t engine, int solver_kind, int boundary_index, double value);

/* sets the value of a conductor body: every solver holding it reads the
 * value at each solve, no re-init. PSUM_OK / PSUM_ERR_ARG no name /
 * PSUM_ERR_NOT_FOUND no conductor of that name */
int psum_engine_poisson_set_body_value(psum_engine_t engine, const char* name, double value);

/* solves rho -> phi; device flavor takes device scalar fields (data
 * pointers straight into the solver) */
int psum_engine_poisson_solve_d(psum_engine_t engine, int solver_kind, const char* rho_name, const char* phi_name);

/* host flavor takes HOST scalar fields (needs a host backend) */
int psum_engine_poisson_solve_h(psum_engine_t engine, int solver_kind, const char* rho_name, const char* phi_name);

/* host scalar fields (QS=1) for the host solve flavor */
/* host fields mirror the device window (qs per dimension, scalar kind) */
int psum_engine_host_field_fill(psum_engine_t engine, const char* name, double value);
int psum_engine_host_field_get_node(psum_engine_t engine, const char* name, const int* node_indices, double* value);

/* drift: the free-flight operator (x += v dt) for every particle */
int psum_engine_drift(psum_engine_t engine, const psum_opt_drift_desc* drift);

/* one leapfrog step (E-only kick + drift) for every particle in the chosen species. */
int psum_engine_leapfrog(psum_engine_t engine, const psum_opt_leapfrog_desc* push);

/* one Boris step (rotation + drift); deposit parameters as above */
int psum_engine_boris(psum_engine_t engine, const psum_opt_boris_desc* boris);

/* adds weight x charge of every particle onto the scalar field. */
int psum_engine_deposit(psum_engine_t engine, const psum_opt_deposit_desc* deposit);

/* one node value of a field; indices has one entry per grid dimension, range-checked */
int psum_engine_field_get_node(psum_engine_t engine, const char* name, const int* node_indices, double* value);

/* zeroes a field (device and host variants) */
int psum_engine_field_set_zero(psum_engine_t engine, const char* name);
int psum_engine_host_field_set_zero(psum_engine_t engine, const char* name);

/* deposited charge -> density: v *= scale / cell measure */
int psum_engine_deposit_to_density(psum_engine_t engine, const char* name, int geometry, double scale);

/* same grid dim, same QS: copies with double<->float conversion
 * (either direction; identical scalars also fine) */
int psum_engine_field_copy(psum_engine_t engine, const char* dst_name, const char* src_name);
int psum_engine_host_field_copy(psum_engine_t engine, const char* dst_name, const char* src_name);

/* save one object (species / device field / host field) into a named .mas
 * archive (replace mode) */
int psum_engine_species_save_mas(psum_engine_t engine, const char* species, const char* file);
int psum_engine_field_save_mas(psum_engine_t engine, const char* field, const char* file);
int psum_engine_host_field_save_mas(psum_engine_t engine, const char* field, const char* file);

int psum_engine_particle_vector_load_mas(psum_engine_t engine, const char* name, const char* file);
int psum_engine_particle_vector_save_mas(psum_engine_t engine, const char* name, const char* file);

int psum_engine_particle_mas_prototype(psum_engine_t engine, int dim, const char* file);
int psum_engine_particle_vector_mas_prototype(psum_engine_t engine, int dim, const char* file);

#ifdef __cplusplus
}
#endif

#endif /* PSUM_RUNTIME_API_H */
