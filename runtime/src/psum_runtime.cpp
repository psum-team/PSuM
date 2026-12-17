#include <filesystem>
#include "psum_runtime/psum_runtime_api.h"
#include "engine/psum_engine.hpp"

using psum_runtime::psum_engine;
using psum_runtime::configured_universe;
using engine_t = psum_engine<configured_universe>;

struct psum_engine_handle { engine_t engine; };

extern "C" {

psum_engine_t psum_engine_create(void) {
    try {
        return new psum_engine_handle{};
    } catch (...) {
        return nullptr;   // no engine was made, and there is none to tell of it
    }
}

/* NULL when no engine can be made: there is no such file (and none is made), or it is not a mas file */
psum_engine_t psum_engine_restore(const char* file) {
    std::error_code ec;
    if (!file || !std::filesystem::exists(file, ec) || std::filesystem::is_directory(file, ec)) return nullptr;
    try {
        psum::serialization::mas_file probe(file);   // read here: a file that is not a mas file is refused
        (void)probe.getHeads();
        return new psum_engine_handle{engine_t(file)};
    } catch (...) {
        return nullptr;
    }
}

int psum_engine_destroy(psum_engine_t engine) {
    if (!engine) return PSUM_ERR_ARG;
    delete engine;
    return 0;
}

#define PSUM_ENG engine->engine

/* out = the most recent failure of this engine; all zeroes when none failed */
int psum_engine_last_error(psum_engine_t engine, psum_error* out) {
    if (!engine || !out) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.last_error(out); }, false);
}

int psum_engine_last_error_take(psum_engine_t engine, psum_failure* out) {
    if (!engine) return PSUM_ERR_ARG;
    if (!out) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("out"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.last_error_take(out); }, false);
}

int psum_engine_last_error_release(psum_engine_t engine, psum_failure* failure) {
    if (!engine) return PSUM_ERR_ARG;
    if (failure) psum_runtime::release_failure(*failure);
    return PSUM_OK;
}

int psum_engine_grid_create(psum_engine_t engine, psum_obj_grid_desc* grid) {
    if (!engine) return PSUM_ERR_ARG;
    if (!grid) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("grid"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.create_grid(*grid); });
}

int psum_engine_field_create(psum_engine_t engine, psum_obj_field_desc* field, const psum_obj_grid_desc* grid) {
    if (!engine) return PSUM_ERR_ARG;
    if (!field) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("field"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.create_field(field, grid); });
}

int psum_engine_field_fill(psum_engine_t engine, const psum_obj_field_desc* field, double value) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.fill_field(field, value); });
}

int psum_engine_field_set_zero(psum_engine_t engine, const psum_obj_field_desc* field) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.zero_field(field); });
}

int psum_engine_field_get_block(psum_engine_t engine, const psum_obj_field_desc* field, double* out) {
    if (!engine) return PSUM_ERR_ARG;
    if (!out) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("out"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.field_get_block(field, out); });
}

int psum_engine_field_set_block(psum_engine_t engine, const psum_obj_field_desc* field, const double* in) {
    if (!engine) return PSUM_ERR_ARG;
    if (!in) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("in"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.field_set_block(field, in); });
}

int psum_engine_field_fill_vector(psum_engine_t engine, const psum_obj_field_desc* field, const double* values) {
    if (!engine) return PSUM_ERR_ARG;
    if (!values) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("values"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.field_fill_vector(field, values); });
}

int psum_engine_field_reduce(psum_engine_t engine, const psum_obj_field_desc* field, int op, double* out) {
    if (!engine) return PSUM_ERR_ARG;
    if (!out) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("out"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.field_reduce(field, op, out); });
}

int psum_engine_field_integral(psum_engine_t engine, const psum_obj_field_desc* field, int geometry, int boundary, double* out) {
    if (!engine) return PSUM_ERR_ARG;
    if (!out) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("out"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.field_integral(field, geometry, boundary, out); });
}

int psum_engine_field_deposit_to_density(psum_engine_t engine, const psum_obj_field_desc* field, int geometry, int boundary, double scale) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.field_deposit_to_density(field, geometry, boundary, scale); });
}

int psum_engine_field_potential_to_e(psum_engine_t engine, const psum_obj_field_desc* phi,
                                     const psum_obj_field_desc* e_field, const int* boundary_kinds) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.field_potential_to_e(phi, e_field, boundary_kinds); });
}

int psum_engine_particle_boundary_init(psum_engine_t engine, const psum_opt_particle_boundary_set_desc* set) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.material_init(set); });
}

int psum_engine_population_register(psum_engine_t engine, const psum_obj_species_desc* species, const int* populations, int count) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.population_register(species, populations, count); });
}

int psum_engine_material_collected_get(psum_engine_t engine, int kind, int population, psum_material_collected* out) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.material_collected_get(kind, population, out); });
}

int psum_engine_material_collected_reset(psum_engine_t engine, int kind, int population) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.material_collected_reset(kind, population); });
}

int psum_engine_species_save_mas(psum_engine_t engine, const psum_obj_species_desc* species, const char* file) {
    if (!engine) return PSUM_ERR_ARG;
    if (!species || !file) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("species or file"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.species_save(species, file); });
}

int psum_engine_field_save_mas(psum_engine_t engine, const psum_obj_field_desc* field, const char* file) {
    if (!engine) return PSUM_ERR_ARG;
    if (!field || !file) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("field or file"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.field_save(field, file); });
}

int psum_engine_species_load_mas(psum_engine_t engine, const psum_obj_species_desc* species, const char* file) {
    if (!engine) return PSUM_ERR_ARG;
    if (!species || !file) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("species or file"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.species_load(species, file); });
}

int psum_engine_field_load_mas(psum_engine_t engine, const psum_obj_field_desc* field, const char* file) {
    if (!engine) return PSUM_ERR_ARG;
    if (!field || !file) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("field or file"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.field_load(field, file); });
}

int psum_engine_field_plot(psum_engine_t engine, const psum_obj_field_desc* field, const char* file, const char* variable_names, double time) {
    if (!engine) return PSUM_ERR_ARG;
    if (!field || !file) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("field or file"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.field_plot(field, file, variable_names, time); });
}

int psum_engine_field_copy(psum_engine_t engine, const psum_obj_field_desc* dst, const psum_obj_field_desc* src) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.field_copy(dst, src); });
}

int psum_engine_field_get_node(psum_engine_t engine, const psum_obj_field_desc* field,
                               const int* node_indices, double* value) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.field_get_node(field, node_indices, value); });
}

int psum_engine_field_shape(psum_engine_t engine, const psum_obj_field_desc* field, psum_field_shape* shape) {
    if (!engine) return PSUM_ERR_ARG;
    if (!field || !shape) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("field or shape"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.field_shape(field, shape); });
}

int psum_engine_species_create(psum_engine_t engine, psum_obj_species_desc* species) {
    if (!engine) return PSUM_ERR_ARG;
    if (!species || !species->name) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("species or species->name"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.create_species(*species); });
}

int psum_engine_scalar_create(psum_engine_t engine, psum_obj_scalar_desc* scalar) {
    if (!engine) return PSUM_ERR_ARG;
    if (!scalar) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("scalar"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.create_scalar(*scalar); });
}

int psum_engine_scalar_get_int(psum_engine_t engine, const psum_obj_scalar_desc* scalar, int* out) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.scalar_get_int(scalar, out); });
}

int psum_engine_scalar_get_double(psum_engine_t engine, const psum_obj_scalar_desc* scalar, double* out) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.scalar_get_double(scalar, out); });
}

int psum_engine_scalar_set_int(psum_engine_t engine, const psum_obj_scalar_desc* scalar, int value) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.scalar_set_int(scalar, value); });
}

int psum_engine_scalar_set_double(psum_engine_t engine, const psum_obj_scalar_desc* scalar, double value) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.scalar_set_double(scalar, value); });
}

int psum_engine_scalar_get(psum_engine_t engine, const psum_obj_scalar_desc* scalar, psum_scalar_value* out) {
    if (!engine) return PSUM_ERR_ARG;
    if (!scalar || !out) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("scalar or out"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.scalar_get(scalar, out); });
}

int psum_engine_scalar_set(psum_engine_t engine, const psum_obj_scalar_desc* scalar, const psum_scalar_value* value) {
    if (!engine) return PSUM_ERR_ARG;
    if (!scalar || !value) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("scalar or value"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.scalar_set(scalar, value); });
}

int psum_engine_scalar_desc_get(psum_engine_t engine, const char* name, psum_obj_scalar_desc* out) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.scalar_desc_get(name, out); });
}

int psum_engine_grid_desc_get(psum_engine_t engine, const char* name, psum_obj_grid_desc* out) {
    if (!engine) return PSUM_ERR_ARG;
    if (!name || !out) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("name or out"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.grid_desc_get(name, out); });
}

int psum_engine_species_desc_get(psum_engine_t engine, const char* name, psum_obj_species_desc* out) {
    if (!engine) return PSUM_ERR_ARG;
    if (!name || !out) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("name or out"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.species_desc_get(name, out); });
}

int psum_engine_field_desc_get(psum_engine_t engine, const char* name, psum_obj_field_desc* out) {
    if (!engine) return PSUM_ERR_ARG;
    if (!name || !out) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("name or out"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.field_desc_get(name, out); });
}

int psum_engine_particle_vector_create(psum_engine_t engine, psum_obj_particle_vector_desc* vector) {
    if (!engine) return PSUM_ERR_ARG;
    if (!vector) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("vector"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.create_particle_vector(*vector); });
}

int psum_engine_particle_vector_desc_get(psum_engine_t engine, const char* name, psum_obj_particle_vector_desc* out) {
    if (!engine) return PSUM_ERR_ARG;
    if (!name || !out) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("name or out"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.particle_vector_desc_get(name, out); });
}

int psum_engine_particle_vector_count(psum_engine_t engine, const psum_obj_particle_vector_desc* vector, size_t* count) {
    if (!engine) return PSUM_ERR_ARG;
    if (!vector || !count) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("vector or count"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.particle_vector_count(vector, count); });
}

int psum_engine_particle_vector_clear(psum_engine_t engine, const psum_obj_particle_vector_desc* vector) {
    if (!engine) return PSUM_ERR_ARG;
    if (!vector) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("vector"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.particle_vector_clear(vector); });
}

int psum_engine_particle_vector_export(psum_engine_t engine, const psum_obj_particle_vector_desc* vector, psum_particles_export* data) {
    if (!engine) return PSUM_ERR_ARG;
    if (!vector || !data) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("vector or data"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.particle_vector_export(vector, data); });
}

int psum_engine_particle_vector_import(psum_engine_t engine, const psum_obj_particle_vector_desc* vector, const psum_particles_import* data) {
    if (!engine) return PSUM_ERR_ARG;
    if (!vector || !data) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("vector or data"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.particle_vector_import(vector, data); });
}

int psum_engine_species_insert(psum_engine_t engine, const psum_obj_species_desc* species,
                               const psum_obj_particle_vector_desc* particles,
                               const psum_opt_deposit_desc* deposit, size_t* accepted) {
    if (!engine) return PSUM_ERR_ARG;
    if (!species || !particles) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("species or particles"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.species_insert(species, particles, deposit, accepted); });
}

int psum_engine_species_import(psum_engine_t engine, const psum_obj_species_desc* species,
                               const psum_particles_import* data,
                               const psum_opt_deposit_desc* deposit, size_t* accepted) {
    if (!engine) return PSUM_ERR_ARG;
    if (!species || !data) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("species or data"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.species_import(species, data, deposit, accepted); });
}

int psum_engine_particle_vector_load_mas(psum_engine_t engine, const psum_obj_particle_vector_desc* vector, const char* file) {
    if (!engine) return PSUM_ERR_ARG;
    if (!vector || !file) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("vector or file"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.particle_vector_load_mas(vector, file); });
}

int psum_engine_particle_vector_save_mas(psum_engine_t engine, const psum_obj_particle_vector_desc* vector, const char* file) {
    if (!engine) return PSUM_ERR_ARG;
    if (!vector || !file) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("vector or file"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.particle_vector_save_mas(vector, file); });
}

int psum_engine_particle_mas_prototype(psum_engine_t engine, int dim, const char* file) {
    if (!engine) return PSUM_ERR_ARG;
    if (!file) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("file"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.particle_mas_template(dim, file); });
}

int psum_engine_particle_vector_mas_prototype(psum_engine_t engine, int dim, const char* file) {
    if (!engine) return PSUM_ERR_ARG;
    if (!file) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("file"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.particle_vector_mas_template(dim, file); });
}

int psum_engine_species_append(psum_engine_t engine, const psum_obj_species_desc* species,
                               size_t count, const double* pos, const double* vel,
                               const psum_opt_deposit_desc* deposit, size_t* accepted) {
    if (!engine) return PSUM_ERR_ARG;
    if (!species) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("species"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.species_append(species, count, pos, vel, deposit, accepted); });
}

int psum_engine_species_count(psum_engine_t engine, const psum_obj_species_desc* species, size_t* count) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.species_count(species, count); });
}

int psum_engine_species_size(psum_engine_t engine, const psum_obj_species_desc* species, size_t* count, int* dim) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.species_size(species, count, dim); });
}

int psum_engine_species_compress(psum_engine_t engine, const psum_obj_species_desc* species) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.species_compress(species); });
}

int psum_engine_species_export(psum_engine_t engine, const psum_obj_species_desc* species, psum_particles_export* data) {
    if (!engine) return PSUM_ERR_ARG;
    if (!species || !data) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("species or data"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.species_export(species, data); });
}

int psum_engine_leave_buffer_get(psum_engine_t engine, const psum_obj_species_desc* species, psum_particles_export* out) {
    if (!engine) return PSUM_ERR_ARG;
    if (!species || !out) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("species or out"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.leave_buffer_get(species, out); });
}

int psum_engine_universe_info(psum_engine_t engine, psum_universe_info* info) {
    if (!engine) return PSUM_ERR_ARG;
    if (!info) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("info"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.universe_info(info); });
}

int psum_engine_queue_info(psum_engine_t engine, psum_queue_info* info) {
    if (!engine) return PSUM_ERR_ARG;
    if (!info) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("info"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.queue_info(info); });
}

int psum_engine_field_add(psum_engine_t engine, const psum_obj_field_desc* field, double value) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.field_add(field, value); });
}

int psum_engine_field_axpby(psum_engine_t engine, double a, const psum_obj_field_desc* x, double b, const psum_obj_field_desc* y) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.field_axpby(a, x, b, y); });
}

int psum_engine_field_interp(psum_engine_t engine, const psum_obj_field_desc* field, int order, const double* points, size_t count, double* out) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.field_interp(field, order, points, count, out); });
}

int psum_engine_deposit(psum_engine_t engine, const psum_opt_deposit_desc* deposit) {
    if (!engine) return PSUM_ERR_ARG;
    if (!deposit) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("deposit"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.deposit_step(*deposit); });
}

int psum_engine_drift(psum_engine_t engine, const psum_opt_drift_desc* drift) {
    if (!engine) return PSUM_ERR_ARG;
    if (!drift) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("drift"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.drift_step(*drift); });
}

int psum_engine_leapfrog(psum_engine_t engine, const psum_opt_leapfrog_desc* push) {
    if (!engine) return PSUM_ERR_ARG;
    if (!push) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("push"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.leapfrog_step(*push); });
}

int psum_engine_boris(psum_engine_t engine, const psum_opt_boris_desc* boris) {
    if (!engine) return PSUM_ERR_ARG;
    if (!boris) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("boris"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.boris_step(*boris); });
}

int psum_engine_poisson_init(psum_engine_t engine, const psum_opt_poisson_desc* poisson) {
    if (!engine) return PSUM_ERR_ARG;
    if (!poisson) return PSUM_ENG.checked([&] { return PSUM_ENG.null_argument("poisson"); });
    return PSUM_ENG.checked([&] { return PSUM_ENG.poisson_init(*poisson); });
}

int psum_engine_poisson_set_bc_value(psum_engine_t engine, int solver_kind,
                                 int boundary_index, double value) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.poisson_set_bc_value(solver_kind, boundary_index, value); });
}

int psum_engine_poisson_set_body_value(psum_engine_t engine, const psum_obj_scalar_desc* conductor, double value) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.poisson_set_body_value(conductor, value); });
}

int psum_engine_poisson_solve(psum_engine_t engine, int solver_kind,
                                const psum_obj_field_desc* rho, const psum_obj_field_desc* phi) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.poisson_solve(solver_kind, rho, phi); });
}

int psum_engine_save(psum_engine_t engine, const char* file) {
    if (!engine) return PSUM_ERR_ARG;
    return PSUM_ENG.checked([&] { return PSUM_ENG.save_all(file); });
}

} // extern "C"
