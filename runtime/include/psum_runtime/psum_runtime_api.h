#ifndef PSUM_RUNTIME_API_H
#define PSUM_RUNTIME_API_H

#include <stddef.h>   /* size_t */
#include <stdint.h>   /* uint32_t */

/* Every PSUM_* constant and macro of the runtime */
#include "macros.h"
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
    int particle_has_mass;                /* the particles carry the property: psum_particles_export takes an array for it */
    int particle_has_charge;
    int particle_has_weight;
    int particle_has_random_seed;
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

/* an engine as a mas file: store every serializable object it holds (grids, fields, species, scalars, etc.) */
int psum_engine_save(psum_engine_t engine, const char* file);

/* an engine made from what psum_engine_save wrote, the other way than psum_engine_create.
 * NULL when no engine can be made: the file is not there, or cannot be read */
psum_engine_t psum_engine_restore(const char* file);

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

/* free flight (x += v dt); deposit (and its gate) only with a field, a device field */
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
    double weight;               /* The value contributed by a single particle on the field */
    int kind;                    /* when weight is NaN: use weight x charge if PSUM_DEPOSIT_CHARGE, and use weight alone if PSUM_DEPOSIT_COUNT */
} psum_opt_deposit_desc;

/* read-back struct of arrays. Count and dim are always filled, an array when it is not NULL (all NULL: the
 * shape only). The last four are only for a universe that binds those properties; NULL otherwise */
typedef struct psum_particles_export {
    size_t count;                /* filled by the runtime */
    int dim;                     /* filled by the runtime */
    double* pos;                 /* dim*count doubles, or NULL */
    double* vel;                 /* dim*count doubles, or NULL */
    double* mass;                /* count doubles, or NULL */
    double* charge;              /* count doubles, or NULL */
    double* weight;              /* count doubles, or NULL */
    uint32_t* random_seed;       /* count values, or NULL */
} psum_particles_export;

/* an STL geometry*/
typedef struct psum_opt_stl_geometry {
    const char* file;            /* STL file, ascii or binary */
    double scale;                /* vertex multiplier, 0 or 1 = as is */
    const double* translate;     /* 3 doubles, or NULL */
} psum_opt_stl_geometry;

/* stl geometries as a list, referred to by index: by a poisson body, by a material */
typedef struct psum_opt_stl_geometries {
    const psum_opt_stl_geometry* items;   /* count entries, or NULL */
    int count;
} psum_opt_stl_geometries;

typedef struct psum_opt_poisson_conductor_body_desc {
    int body;                    /* index into psum_opt_poisson_desc.bodies */
    const char* name;            /* names the managed double holding the value */
    double value;                /* potential the body is held at, to start with; NaN: the double of that name is taken as it is */
} psum_opt_poisson_conductor_body_desc;

typedef struct psum_opt_poisson_dielectric_body_desc {
    int body;                    /* index into psum_opt_poisson_desc.bodies */
    double epsilon;              /* permittivity inside it */
} psum_opt_poisson_dielectric_body_desc;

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
    psum_opt_stl_geometries bodies;           /* the geometries; conductor and dielectric bodies refer to them by index */
    const psum_opt_poisson_conductor_body_desc* conductor_bodies;   /* conductor_body_count entries, or NULL */
    int conductor_body_count;
    const psum_opt_poisson_dielectric_body_desc* dielectric_bodies; /* dielectric_body_count entries, or NULL */
    int dielectric_body_count;
    int body_mapping;
    double body_slice_z;
} psum_opt_poisson_desc;

/* one material: a kind with its parameters, on one stl file (its index into the set's stls) */
typedef struct psum_opt_material_desc {
    int kind;                    /* PSUM_MATERIAL_* */
    int diffuse_policy;          /* PSUM_DIFFUSE_*: how an atom leaves it */
    const char* wall_temperature_name;
    double wall_temperature;
    const char* voltage_threshold_name;
    double voltage_threshold;
    int stl;                     /* index into psum_opt_particle_boundary_set_desc.stls: the file that is this material */
    const char* record_vector;
    const char* charge_field;
} psum_opt_material_desc;

/* the engine's one particle boundary: the stl files and the materials on them. */
typedef struct psum_opt_particle_boundary_set_desc {
    psum_opt_stl_geometries stls;               /* the surfaces: a file each; the materials refer to them by index */
    const psum_opt_material_desc* materials;    /* material_count entries, each on one of the files */
    int material_count;
} psum_opt_particle_boundary_set_desc;

/* what one (material, population) has collected */
typedef struct psum_material_collected {
    double count;                /* particles */
    double charge;               /* sum of weight x charge */
    double mass;                 /* sum of weight x mass */
    double momentum[3];          /* sum of weight x mass x velocity */
    double energy;               /* sum of weight x ½ m v² */
} psum_material_collected;

/* builds the material set: one per engine. */
int psum_engine_particle_boundary_init(psum_engine_t engine, const psum_opt_particle_boundary_set_desc* set);

/* those species will work with particle boundary in push. */
int psum_engine_population_register(psum_engine_t engine, const psum_obj_species_desc* species, const int* populations, int count);

int psum_engine_material_collected_get(psum_engine_t engine, int material, int population, psum_material_collected* out);
int psum_engine_material_collected_reset(psum_engine_t engine, int material, int population);

/* shape of one field, filled by the runtime */
typedef struct psum_field_shape {
    int dim;
    int node_counts[3];          /* NODES per axis */
    int quantity_size;
    int scalar_kind;             /* PSUM_SCALAR_DOUBLE or PSUM_SCALAR_FLOAT */
} psum_field_shape;


int psum_engine_destroy(psum_engine_t engine);

int psum_engine_grid_create(psum_engine_t engine, psum_obj_grid_desc* grid);

int psum_engine_field_create(psum_engine_t engine, psum_obj_field_desc* field, const psum_obj_grid_desc* grid);

int psum_engine_field_fill(psum_engine_t engine, const psum_obj_field_desc* field, double value);
/* every node to the same quantity_size values */
int psum_engine_field_fill_vector(psum_engine_t engine, const psum_obj_field_desc* field, const double* values);

int psum_engine_particles_create(psum_engine_t engine, psum_obj_species_desc* species);

int psum_engine_scalar_create(psum_engine_t engine, psum_obj_scalar_desc* scalar);

int psum_engine_scalar_desc_get(psum_engine_t engine, const char* name, psum_obj_scalar_desc* out);

/* the value of a scalar. return or PSUM_ERR_CONFLICT_TYPE in failure. never makes new one */
int psum_engine_scalar_get_int(psum_engine_t engine, const psum_obj_scalar_desc* scalar, int* out);
int psum_engine_scalar_get_double(psum_engine_t engine, const psum_obj_scalar_desc* scalar, double* out);
int psum_engine_scalar_set_int(psum_engine_t engine, const psum_obj_scalar_desc* scalar, int value);
int psum_engine_scalar_set_double(psum_engine_t engine, const psum_obj_scalar_desc* scalar, double value);

/* pick up value by psum_scalar_value, suitable for any scalar kind. */
int psum_engine_scalar_get(psum_engine_t engine, const psum_obj_scalar_desc* scalar, psum_scalar_value* out);
int psum_engine_scalar_set(psum_engine_t engine, const psum_obj_scalar_desc* scalar, const psum_scalar_value* value);

/* typed desc query: decide existence and fill invariants of the named
 * object; NOT_FOUND, said by the family, when absent. */
int psum_engine_grid_desc_get(psum_engine_t engine, const char* name, psum_obj_grid_desc* out);

/* report { name + invariant } of a created object back into its descriptor
 * (python-side object model: create -> query -> identical). */
int psum_engine_species_desc_get(psum_engine_t engine, const char* name, psum_obj_species_desc* out);
int psum_engine_field_desc_get(psum_engine_t engine, const char* name, psum_obj_field_desc* out);

int psum_engine_particle_vector_create(psum_engine_t engine, psum_obj_particle_vector_desc* vector);

int psum_engine_particle_vector_desc_get(psum_engine_t engine, const char* name, psum_obj_particle_vector_desc* out);

int psum_engine_particle_vector_count(psum_engine_t engine, const psum_obj_particle_vector_desc* vector, size_t* count);

int psum_engine_particle_vector_clear(psum_engine_t engine, const psum_obj_particle_vector_desc* vector);

int psum_engine_particle_vector_get_all(psum_engine_t engine, const psum_obj_particle_vector_desc* vector, psum_particles_export* data);

int psum_engine_species_insert(psum_engine_t engine, const psum_obj_species_desc* species, const psum_obj_particle_vector_desc* particles);

/* pos/vel point to `dim` doubles each (dim as given at creation). 
 * Return PSUM_ERR_UNSUPPORTED in a universe where particles carry more property than vel and pos.*/
int psum_engine_particles_append(psum_engine_t engine, const psum_obj_species_desc* species, const double* pos, const double* vel);

/* batch append: pos/vel each hold dim*count doubles, one upload + insert */
int psum_engine_particles_append_n(psum_engine_t engine, const psum_obj_species_desc* species,
                                   size_t count, const double* pos, const double* vel);

/* batch append + deposit in one shot */
int psum_engine_particles_append_deposit(psum_engine_t engine, const psum_obj_species_desc* species,
                                         size_t count, const double* pos, const double* vel,
                                         const psum_obj_field_desc* deposit_field, int e_id, double weight,
                                         size_t* accepted);

int psum_engine_particles_count(psum_engine_t engine, const psum_obj_species_desc* species, size_t* count);

/* compacts the species: lazily deleted (invalid) slots are removed */
int psum_engine_particles_compress(psum_engine_t engine, const psum_obj_species_desc* species);

int psum_engine_leave_buffer_get(psum_engine_t engine, const psum_obj_species_desc* species, psum_particles_export* out);

/* shape queries so callers can size buffers exactly */
int psum_engine_particles_size(psum_engine_t engine, const psum_obj_species_desc* species, size_t* count, int* dim);
/* the shape of one field, filled by the runtime */
int psum_engine_field_shape(psum_engine_t engine, const psum_obj_field_desc* field, psum_field_shape* shape);

int psum_engine_particles_get(psum_engine_t engine, const psum_obj_species_desc* species, size_t index, double* pos, double* vel);

/* bulk read-back of the species' valid particles, packed in order */
int psum_engine_particles_get_all(psum_engine_t engine, const psum_obj_species_desc* species, psum_particles_export* data);

/* in-place += value on every node (background charge & friends) */
int psum_engine_field_add(psum_engine_t engine, const psum_obj_field_desc* field, double value);
/* y = a * x + b * y element-wise. The two fields must agree in dims, QS and node count */
int psum_engine_field_axpby(psum_engine_t engine, double a, const psum_obj_field_desc* x, double b, const psum_obj_field_desc* y);

/* points[i * dim + d] = p_i[d]; out[i * QS + j] = result_i[j]. order <= 4 */
int psum_engine_field_interp(psum_engine_t engine, const psum_obj_field_desc* field, int order, const double* points, size_t count, double* out);

int psum_engine_poisson_init(psum_engine_t engine, const psum_opt_poisson_desc* poisson);

int psum_engine_poisson_set_bc_value(psum_engine_t engine, int solver_kind, int boundary_index, double value);

/* sets the value of a conductor body: every solver holding it reads the
 * value at each solve, no re-init. PSUM_ERR_ARG a null descriptor /
 * PSUM_ERR_NOT_FOUND no conductor of that name */
int psum_engine_poisson_set_body_value(psum_engine_t engine, const psum_obj_scalar_desc* conductor, double value);

/* solves rho -> phi; two double scalar fields of one side (device fields: data
 * pointers straight into the solver; host fields: needs a host backend) */
int psum_engine_poisson_solve(psum_engine_t engine, int solver_kind,
                                const psum_obj_field_desc* rho, const psum_obj_field_desc* phi);

/* drift: the free-flight operator (x += v dt) for every particle */
int psum_engine_drift(psum_engine_t engine, const psum_opt_drift_desc* drift);

/* one leapfrog step (E-only kick + drift) for every particle in the chosen species; e_field is a device field. */
int psum_engine_leapfrog(psum_engine_t engine, const psum_opt_leapfrog_desc* push);

/* one Boris step (rotation + drift); e_field and b_field are device fields, deposit parameters as above */
int psum_engine_boris(psum_engine_t engine, const psum_opt_boris_desc* boris);

/* adds weight x charge of every particle onto the scalar field, a device field. A deposit reads the particles only: one
 * outside the field's grid is left out, and left as it is, different with push operators. */
int psum_engine_deposit(psum_engine_t engine, const psum_opt_deposit_desc* deposit);

/* one node value of a field; indices has one entry per grid dimension, range-checked.
 * value has room for quantity_size doubles */
int psum_engine_field_get_node(psum_engine_t engine, const psum_obj_field_desc* field, const int* node_indices, double* value);

/* zeroes a field */
int psum_engine_field_set_zero(psum_engine_t engine, const psum_obj_field_desc* field);

/* the field as one block: nodes x quantity_size doubles, the nodes in C order (the last axis fastest),
 * quantity_size values per node (the content block of a .mas file). The shape is the field's own */
int psum_engine_field_get_block(psum_engine_t engine, const psum_obj_field_desc* field, double* out);
int psum_engine_field_set_block(psum_engine_t engine, const psum_obj_field_desc* field, const double* in);

/* per component into out (quantity_size values): op is a PSUM_REDUCE_* kind */
int psum_engine_field_reduce(psum_engine_t engine, const psum_obj_field_desc* field, int op, double* out);

/* deposited charge -> density: v *= scale / cell measure. geometry: PSUM_GEOMETRY_*; boundary: PSUM_BOUNDARY_* */
int psum_engine_deposit_to_density(psum_engine_t engine, const psum_obj_field_desc* field, int geometry, int boundary, double scale);
/* volume integral per component, same node volume like psum_engine_deposit_to_density */
int psum_engine_field_integral(psum_engine_t engine, const psum_obj_field_desc* field, int geometry, int boundary, double* out);

/* same grid dim, same QS: copies with double<->float conversion
 * (either direction; identical scalars also fine) */
int psum_engine_field_copy(psum_engine_t engine, const psum_obj_field_desc* dst, const psum_obj_field_desc* src);

/* save one object (species / field) into a named .mas archive (replace mode) */
int psum_engine_species_save_mas(psum_engine_t engine, const psum_obj_species_desc* species, const char* file);
int psum_engine_species_load_mas(psum_engine_t engine, const psum_obj_species_desc* species, const char* file);
int psum_engine_field_save_mas(psum_engine_t engine, const psum_obj_field_desc* field, const char* file);
int psum_engine_field_load_mas(psum_engine_t engine, const psum_obj_field_desc* field, const char* file);

int psum_engine_field_plot(psum_engine_t engine, const psum_obj_field_desc* field, const char* file, const char* variable_names, double time);

int psum_engine_particle_vector_load_mas(psum_engine_t engine, const psum_obj_particle_vector_desc* vector, const char* file);
int psum_engine_particle_vector_save_mas(psum_engine_t engine, const psum_obj_particle_vector_desc* vector, const char* file);

int psum_engine_particle_mas_prototype(psum_engine_t engine, int dim, const char* file);
int psum_engine_particle_vector_mas_prototype(psum_engine_t engine, int dim, const char* file);

#ifdef __cplusplus
}
#endif

#endif /* PSUM_RUNTIME_API_H */
