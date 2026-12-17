#ifndef PSUM_RUNTIME_PSUM_ENGINE_HPP
#define PSUM_RUNTIME_PSUM_ENGINE_HPP

// psum_engine<Universe>: one engine under a certain universe configuration.
// engine = object_manager + PIC algorithm interface. 
// psum_engine is designed as the implementation layer of low-level API in psum runtime.

#include <psum/psum.hpp>
#include <algorithm>
#include <array>
#include <filesystem>
#include <memory>
#include <cstdio>
#include <cstring>
#include <system_error>
#include <string>
#include <type_traits>
#include "psum_runtime/psum_runtime_api.h"
#include "engine/failure.hpp"
#include "engine/universe.hpp"
#include "push/particle_operation.hpp"
#include "push/particle_operation_dispatch.hpp"
#include "managers/grid_manager.hpp"
#include "managers/field_manager.hpp"
#include "managers/field_operation.hpp"
#include "managers/species_manager.hpp"
#include "managers/scalar_manager.hpp"
#include "managers/particle_vector_manager.hpp"
#include "poisson/poisson.hpp"
#include "poisson/poisson_body.hpp"
#include "material/material_manager.hpp"

namespace psum_runtime {

    using namespace psum::prelude;
    namespace pt = psum::property;   // this header stands on its own

    void release_failure(psum_failure& failure) noexcept;

    template <typename Universe>
    class psum_engine {
    public:

        psum_engine()
            : mng_("", q_), grid_manager_(mng_), field_manager_(mng_, q_, grid_manager_),
              field_operation_(field_manager_), particle_vector_manager_(mng_, q_), species_manager_(mng_, particle_vector_manager_),
              scalar_manager_(mng_) {}
        // an engine bound to a file psum_engine_save wrote: object_manager loads an object from it
        // when the object is first asked for. A poisson slot is not an object: it is initialized again
        psum_engine(const char* from)
            : mng_(from, q_), bound_(from), grid_manager_(mng_), field_manager_(mng_, q_, grid_manager_),
              field_operation_(field_manager_), particle_vector_manager_(mng_, q_), species_manager_(mng_, particle_vector_manager_),
              scalar_manager_(mng_) {}

        void begin() {
            if (fail_.code != PSUM_OK)
                fail_.note(std::string("+ error code ") + psum_status_name(fail_.code) + " was not taken");
            fail_.code = PSUM_OK;
        }
        int checked(int code) {
            if (code != PSUM_OK) last_code_ = psum_status(code);
            return code;
        }
        int null_argument(const std::string& which) {
            return fail_.report(PSUM_ERR_ARG, std::string("a pointer argument that must not be null is: ") + which);
        }
        template <typename Call, typename = std::enable_if_t<std::is_invocable_v<Call&>>>
        int checked(Call&& call, bool starts_a_call = true) {
            if (starts_a_call) begin();
            try {
                return checked(call());
            } catch (const std::overflow_error& e) {   // a device_vector whose capacity was exceeded
                return checked(fail_.report(PSUM_ERR_OVERFLOW, e.what()));
            } catch (const psum::field_solver::backend_error& e) {
                return checked(fail_.report(PSUM_ERR_BACKEND, e.what()));
            } catch (const std::exception& e) {
                return checked(fail_.report(PSUM_ERR_EXCEPTION, e.what()));
            } catch (...) {
                return checked(fail_.report(PSUM_ERR_EXCEPTION, "an exception the library did not describe"));
            }
        }
        int last_error(psum_error* out) const {
            if (!out) return PSUM_ERR_ARG;
            *out = psum_error{};
            out->status = last_code_;
            snprintf(out->message, sizeof out->message, "%s", fail_.text().c_str());
            return PSUM_OK;
        }
        int last_error_take(psum_failure* out) {
            if (!out) return PSUM_ERR_ARG;
            psum_failure taken{};
            struct Give_back {                 // what was had is given back unless it was handed over
                psum_failure& failure; bool handed = false;
                ~Give_back() { if (!handed) release_failure(failure); }
            } give_back{taken};
            taken.status = last_code_;
            taken.count = int(fail_.notes.size());
            taken.lengths = taken.count ? new int[taken.count]() : nullptr;
            taken.notes = taken.count ? new char*[taken.count]() : nullptr;
            for (int i = 0; i < taken.count; i++) {
                const std::string& note = fail_.notes[size_t(i)];
                taken.lengths[i] = int(note.size());
                taken.notes[i] = new char[note.size() + 1];
                note.copy(taken.notes[i], note.size());
                taken.notes[i][note.size()] = 0;
            }
            give_back.handed = true;
            *out = taken;
            fail_.clear();
            last_code_ = PSUM_OK;
            return PSUM_OK;
        }

        serialization::object_manager& manager() { return mng_; }
        sycl::queue& queue() { return q_; }

        // ---------- grid / field ----------
        int grid_desc_get(const char* name, psum_obj_grid_desc* out) {
            if (!name || !out) return null_argument("name or out");
            return grid_manager_.desc_get(name, out) ? PSUM_OK : grid_manager_.report(fail_, PSUM_ERR_NOT_FOUND, name);
        }
        int create_grid(psum_obj_grid_desc& d) {
            if (!d.name) return null_argument("grid->name");
            if (d.dim < 1 || d.dim > 3) return fail_.report(PSUM_ERR_ARG, "dim is not 1, 2 or 3");
            // what the library would throw on: said here, as a code, with the grid's name
            for (int i = 0; i < d.dim; i++)
                if (d.cell_count[i] < 1 || !(d.lower[i] < d.upper[i])) {
                    return fail_.report(PSUM_ERR_ARG, std::string("the grid '") + d.name
                        + "' needs at least one cell on every axis, and a lower bound below its upper bound");
                }
            return grid_manager_.create(fail_, &d);
        }
        int create_field(psum_obj_field_desc* d, const psum_obj_grid_desc* grid) {
            return field_manager_.create(fail_, d, grid);
        }
        int field_desc_get(const char* name, psum_obj_field_desc* out) {
            if (!name || !out) return null_argument("name or out");
            return field_manager_.desc_get(name, out) ? PSUM_OK : field_manager_.report(fail_, PSUM_ERR_NOT_FOUND, name);
        }
        int fill_field(const psum_obj_field_desc* d, double v) { return judged(d, [&] { return field_operation_.fill(fail_, d->name, v); }); }
        int field_get_node(const psum_obj_field_desc* d, const int* i, double* v) { return judged(d, [&] { return field_operation_.get_node(fail_, d->name, i, v); }); }
        int field_shape(const psum_obj_field_desc* d, psum_field_shape* s) {
            if (!s) return null_argument("shape");
            return judged(d, [&] { return field_operation_.shape(fail_, d->name, &s->dim, s->node_counts, &s->quantity_size, &s->scalar_kind); });
        }
        int field_copy(const psum_obj_field_desc* dst, const psum_obj_field_desc* src) {
            int r = judge(dst);
            if (!r) r = judge(src);
            return r ? r : field_operation_.copy(fail_, dst->name, src->name);
        }
        int zero_field(const psum_obj_field_desc* d) { return judged(d, [&] { return field_operation_.zero(fail_, d->name); }); }
        int field_deposit_to_density(const psum_obj_field_desc* d, int geometry, int boundary, double scale) {
            if ((geometry != PSUM_GEOMETRY_CARTESIAN && geometry != PSUM_GEOMETRY_AXISYMMETRIC)
                || (boundary != PSUM_BOUNDARY_FULL_VOLUME && boundary != PSUM_BOUNDARY_HALF_VOLUME))
                return fail_.report(PSUM_ERR_ARG, "geometry has to be a PSUM_GEOMETRY_* kind and boundary a PSUM_BOUNDARY_* kind");
            return judged(d, [&] { return field_operation_.deposit_to_density(fail_, d->name, geometry == PSUM_GEOMETRY_AXISYMMETRIC, boundary == PSUM_BOUNDARY_HALF_VOLUME, scale); });
        }
        int field_potential_to_e(const psum_obj_field_desc* phi, const psum_obj_field_desc* e_field, const int* boundary_kinds) {
            int r = judge(phi);
            if (!r) r = judge(e_field);
            if (r) return r;
            if (std::strcmp(phi->name, e_field->name) == 0)
                return fail_.report(PSUM_ERR_ARG, "phi and e_field must be distinct fields");
            if (phi->quantity_size != 1)
                return fail_.report(PSUM_ERR_ARG, "phi has to be a scalar field (quantity_size == 1)");
            if (e_field->dim != phi->dim)
                return fail_.report(PSUM_ERR_ARG, "phi and e_field must have the same dimension");
            if (e_field->quantity_size < phi->dim)
                return fail_.report(PSUM_ERR_ARG, "e_field quantity_size must be at least phi's dimension");
            for (int d = 0; d < phi->dim; d++) {
                if (phi->node_counts[d] != e_field->node_counts[d]
                    || phi->lower[d] != e_field->lower[d]
                    || phi->upper[d] != e_field->upper[d])
                    return fail_.report(PSUM_ERR_ARG, "phi and e_field must share the same grid geometry");
            }
            std::array<int, 3> lo_bc{ PSUM_DIFF_ONE_SIDED_1ST, PSUM_DIFF_ONE_SIDED_1ST, PSUM_DIFF_ONE_SIDED_1ST };
            std::array<int, 3> hi_bc{ PSUM_DIFF_ONE_SIDED_1ST, PSUM_DIFF_ONE_SIDED_1ST, PSUM_DIFF_ONE_SIDED_1ST };
            if (boundary_kinds) {
                for (int b = 0; b < 2 * phi->dim; b++) {
                    if (boundary_kinds[b] < PSUM_DIFF_ONE_SIDED_1ST || boundary_kinds[b] > PSUM_DIFF_SYMMETRIC)
                        return fail_.report(PSUM_ERR_ARG, "boundary_kinds entries must be PSUM_DIFF_* values");
                }
                if (phi->dim == 1) {
                    lo_bc[0] = boundary_kinds[PSUM_FACE_1D_L];
                    hi_bc[0] = boundary_kinds[PSUM_FACE_1D_R];
                } else if (phi->dim == 2) {
                    lo_bc[0] = boundary_kinds[PSUM_FACE_2D_W];
                    hi_bc[0] = boundary_kinds[PSUM_FACE_2D_E];
                    lo_bc[1] = boundary_kinds[PSUM_FACE_2D_S];
                    hi_bc[1] = boundary_kinds[PSUM_FACE_2D_N];
                } else {
                    lo_bc[0] = boundary_kinds[PSUM_FACE_3D_XNEG];
                    hi_bc[0] = boundary_kinds[PSUM_FACE_3D_XPOS];
                    lo_bc[1] = boundary_kinds[PSUM_FACE_3D_YNEG];
                    hi_bc[1] = boundary_kinds[PSUM_FACE_3D_YPOS];
                    lo_bc[2] = boundary_kinds[PSUM_FACE_3D_ZNEG];
                    hi_bc[2] = boundary_kinds[PSUM_FACE_3D_ZPOS];
                }
                for (int d = 0; d < phi->dim; d++) {
                    if ((lo_bc[d] == PSUM_DIFF_PERIODIC) != (hi_bc[d] == PSUM_DIFF_PERIODIC))
                        return fail_.report(PSUM_ERR_ARG, "PSUM_DIFF_PERIODIC must be set on both faces of an axis");
                }
            }
            return field_operation_.potential_to_e(fail_, phi->name, e_field->name, lo_bc, hi_bc);
        }

        // the field as one block (nodes x quantity_size doubles, nodes in C order)
        int field_get_block(const psum_obj_field_desc* d, double* out) {
            if (!out) return null_argument("out");
            return judged(d, [&] { return field_operation_.block_get(fail_, d->name, out); });
        }
        int field_set_block(const psum_obj_field_desc* d, const double* in) {
            if (!in) return null_argument("in");
            return judged(d, [&] { return field_operation_.block_set(fail_, d->name, in); });
        }
        int field_fill_vector(const psum_obj_field_desc* d, const double* values) {
            if (!values) return null_argument("values");
            return judged(d, [&] { return field_operation_.fill_vector(fail_, d->name, values); });
        }
        int field_reduce(const psum_obj_field_desc* d, int op, double* out) {
            if (op != PSUM_REDUCE_SUM && op != PSUM_REDUCE_MAX && op != PSUM_REDUCE_MIN)
                return fail_.report(PSUM_ERR_ARG, "op has to be a PSUM_REDUCE_* kind");
            if (!out) return null_argument("out");
            return judged(d, [&] { return field_operation_.reduce(fail_, d->name, op, out); });
        }
        int field_integral(const psum_obj_field_desc* d, int geometry, int boundary, double* out) {
            if ((geometry != PSUM_GEOMETRY_CARTESIAN && geometry != PSUM_GEOMETRY_AXISYMMETRIC)
                || (boundary != PSUM_BOUNDARY_FULL_VOLUME && boundary != PSUM_BOUNDARY_HALF_VOLUME))
                return fail_.report(PSUM_ERR_ARG, "geometry has to be a PSUM_GEOMETRY_* kind and boundary a PSUM_BOUNDARY_* kind");
            if (!out) return null_argument("out");
            return judged(d, [&] { return field_operation_.integral(fail_, d->name, geometry == PSUM_GEOMETRY_AXISYMMETRIC, boundary == PSUM_BOUNDARY_HALF_VOLUME, out); });
        }

        // ---------- poisson solve ----------
        int poisson_init(const psum_opt_poisson_desc& p) {
            if (!p.bc_kinds || !p.grid) return null_argument("bc_kinds or grid");
            if (p.bodies.count < 0 || p.conductor_body_count < 0 || p.dielectric_body_count < 0)
                return fail_.report(PSUM_ERR_ARG, "body_count, conductor_body_count and dielectric_body_count cannot be negative");
            // the 1d slot takes no body: said here, before any file is read
            if (p.solver_kind == PSUM_POISSON_1D
                && (p.bodies.count || p.conductor_body_count || p.dielectric_body_count)) {
                return fail_.report(PSUM_ERR_UNSUPPORTED, "the 1d slot takes no body: bodies are for the 2d and 3d slots");
            }
            // the bodies are read here; conductor and dielectric bodies refer to them by index
            poisson::body_cond bodyc;
            bodyc.mapping = p.body_mapping;
            bodyc.slice_z = p.body_slice_z;
            for (int i = 0; i < p.bodies.count; i++) {
                if (!p.bodies.items || !p.bodies.items[i].file) return null_argument("bodies.items or bodies.items[i].file");
                const psum_opt_stl_geometry& b = p.bodies.items[i];
                // the failure is about the file of this body, and says why
                auto failed = [&](int code, const char* why) { return fail_.report(psum_status(code), std::string("the file '") + b.file + "': " + why); };
                std::array<double, 3> translate = {0.0, 0.0, 0.0};
                if (b.translate)
                    for (int c = 0; c < 3; c++) translate[c] = b.translate[c];
                poisson_body body;
                try {
                    body.load(b.file, b.scale, translate);
                } catch (const std::exception&) {
                    return failed(PSUM_ERR_IO, "cannot be opened, read or parsed");
                }
                if (body.size() == 0 || !body.closed()) return failed(PSUM_ERR_ARG, "empty, or not a closed surface");
                bodyc.bodies.push_back(std::move(body));
            }
            for (int i = 0; i < p.conductor_body_count; i++) {
                if (!p.conductor_bodies || !p.conductor_bodies[i].name) return null_argument("conductor_bodies or conductor_bodies[i].name");
                const psum_opt_poisson_conductor_body_desc& c = p.conductor_bodies[i];
                bodyc.conductor_bodies.push_back({size_t(c.body), c.name, c.value});
            }
            for (int i = 0; i < p.dielectric_body_count; i++) {
                if (!p.dielectric_bodies) return null_argument("dielectric_bodies");
                bodyc.dielectric_bodies.push_back({size_t(p.dielectric_bodies[i].body),
                                                    p.dielectric_bodies[i].epsilon});
            }
            const auto claim = [&](failure& f, const std::vector<std::string>& names) { return claim_doubles(names, f); };
            psum_obj_grid_desc in_memory{};
            grid_manager_.desc_get(p.grid, &in_memory);
            return poisson::init(fail_, mng_, poisson_slots_, p.solver_kind, p.bc_kinds, p.robin_center,
                                p.grid, p.backend, p.options, p.epsilon, bodyc, claim);
        }
        int poisson_set_bc_value(int solver_kind, int boundary_index, double value) {
            return poisson::bc_value(fail_, mng_, poisson_slots_, solver_kind, boundary_index, value);
        }
        // the value of a conductor body is the managed double of its name,
        // bound when the solver was initialized
        int poisson_set_body_value(const psum_obj_scalar_desc* conductor, double value) {
            const int r = judge(conductor);
            if (r) return r;
            if (!poisson::is_conductor_name(poisson_slots_, conductor->name))
                return fail_.report(PSUM_ERR_NOT_FOUND, std::string("'") + conductor->name + "' is not the name of a conductor body of this engine");
            return scalar_manager_.set(fail_, conductor->name, value);
        }
        // rho -> phi: two double scalar fields of one dimension, on one side
        int poisson_solve(int solver_kind, const psum_obj_field_desc* rho, const psum_obj_field_desc* phi) {
            int r = judge(rho);
            if (!r) r = judge(phi);
            if (r) return r;
            if (!is_double_scalar(rho) || !is_double_scalar(phi))
                return fail_.report(PSUM_ERR_ARG, "rho and phi have to be double scalar fields");
            if (rho->dim != phi->dim || (rho->on_device != 0) != (phi->on_device != 0))
                return fail_.report(PSUM_ERR_ARG, "rho and phi have to be of one dimension and on one side");
            const bool on_device = rho->on_device != 0;
            return on_device ? poisson::solve_d(fail_, mng_, poisson_slots_, solver_kind, rho->name, phi->name)
                             : poisson::solve_h(fail_, mng_, poisson_slots_, solver_kind, rho->name, phi->name);
        }

        // ---------- species & particles ----------
        int create_species(psum_obj_species_desc& d) {
            if (!d.name) return null_argument("species->name");
            return species_manager_.create(fail_, &d);
        }
        int create_scalar(psum_obj_scalar_desc& d) {
            if (!d.name) return null_argument("scalar->name");
            return scalar_manager_.create(fail_, &d);
        }
        // the value of the int / the double under `name`
        int scalar_get_int(const psum_obj_scalar_desc* d, int* out) {
            if (!out) return null_argument("out");
            return judged(d, [&] { return scalar_manager_.get(fail_, d->name, *out); });
        }
        int scalar_get_double(const psum_obj_scalar_desc* d, double* out) {
            if (!out) return null_argument("out");
            return judged(d, [&] { return scalar_manager_.get(fail_, d->name, *out); });
        }
        int scalar_set_int(const psum_obj_scalar_desc* d, int value) {
            return judged(d, [&] { return scalar_manager_.set(fail_, d->name, value); });
        }
        int scalar_set_double(const psum_obj_scalar_desc* d, double value) {
            return judged(d, [&] { return scalar_manager_.set(fail_, d->name, value); });
        }
        int scalar_desc_get(const char* name, psum_obj_scalar_desc* out) {
            if (!name || !out) return null_argument("name or out");
            return scalar_manager_.desc_get(name, out) ? PSUM_OK : scalar_manager_.report(fail_, PSUM_ERR_NOT_FOUND, name);
        }
        // the value of a scalar of any kind, in the member of psum_scalar_value that goes with it
        int scalar_get(const psum_obj_scalar_desc* d, psum_scalar_value* out) {
            if (!out) return null_argument("out");
            return judged(d, [&] { return scalar_manager_.get_any(fail_, d->name, *out); });
        }
        int scalar_set(const psum_obj_scalar_desc* d, const psum_scalar_value* value) {
            if (!value) return null_argument("value");
            return judged(d, [&] { return scalar_manager_.set_any(fail_, d->name, *value); });
        }
        int species_desc_get(const char* name, psum_obj_species_desc* out) {
            if (!name || !out) return null_argument("name or out");
            return species_manager_.desc_get(name, out) ? PSUM_OK : species_manager_.report(fail_, PSUM_ERR_NOT_FOUND, name);
        }
        // particles made of pos/vel alone. Where this build's particles carry
        // more, this refuses: what it would make is not a particle of this
        // build (pos_vel_only says so)
        int species_append(const psum_obj_species_desc* species, size_t count, const double* pos, const double* vel, const psum_opt_deposit_desc* deposit, size_t* accepted) {
            if (accepted) *accepted = 0;
            if ((!pos && count) || (!vel && count)) return null_argument("pos or vel");
            int r = judge(species);
            if (!r) r = pos_vel_only(species->name);
            if (r) return r;
            const psum_particles_import imp{ count, species->dim, pos, vel, nullptr, nullptr, nullptr, nullptr };
            return species_import(species, &imp, deposit, accepted);
        }
        int species_count(const psum_obj_species_desc* d, size_t* count) {
            if (!count) return null_argument("count");
            return judged(d, [&] { return species_manager_.count(fail_, d->name, count); });
        }
        int species_size(const psum_obj_species_desc* d, size_t* count, int* dim) {
            if (!(count && dim)) return null_argument("count or dim");
            return judged(d, [&] { return species_manager_.size(fail_, d->name, count, dim); });
        }
        int species_compress(const psum_obj_species_desc* d) { return judged(d, [&] { return species_manager_.compress(fail_, d->name); }); }
        int species_export(const psum_obj_species_desc* d, psum_particles_export* out) {
            if (!out) return null_argument("out");
            return judged(d, [&] {
                if (const int asked = asked_the_unbound(out)) return asked;
                return int(species_manager_.export_all(fail_, d->name, out));
            });
        }

        // ---------- particle vectors ----------
        int create_particle_vector(psum_obj_particle_vector_desc& d) {
            if (!d.name) return null_argument("vector->name");
            return particle_vector_manager_.create(fail_, &d);
        }
        int particle_vector_desc_get(const char* name, psum_obj_particle_vector_desc* out) {
            if (!name || !out) return null_argument("name or out");
            return particle_vector_manager_.desc_get(name, out) ? PSUM_OK : particle_vector_manager_.report(fail_, PSUM_ERR_NOT_FOUND, name);
        }
        int particle_vector_count(const psum_obj_particle_vector_desc* d, size_t* count) {
            if (!count) return null_argument("count");
            return judged(d, [&] { return particle_vector_manager_.count(fail_, d->name, count); });
        }
        int particle_vector_clear(const psum_obj_particle_vector_desc* d) {
            try {
                return judged(d, [&] { return particle_vector_manager_.clear(fail_, d->name); });
            } catch (const std::overflow_error&) {   // a device vector that overflowed: the library lets nothing at it any more
                return fail_.report(PSUM_ERR_OVERFLOW, "the particle vector overflowed: it cannot be emptied");
            }
        }
        int particle_vector_export(const psum_obj_particle_vector_desc* d, psum_particles_export* out) {
            if (!out) return null_argument("out");
            return judged(d, [&] {
                if (const int asked = asked_the_unbound(out)) return asked;
                return int(particle_vector_manager_.export_all(fail_, d->name, out));
            });
        }
        int particle_vector_import(const psum_obj_particle_vector_desc* d, const psum_particles_import* data) {
            if (!data) return null_argument("data");
            return judged(d, [&] {
                if (const int bad = check_import_data(data, d->dim)) return bad;
                return int(particle_vector_manager_.import_particles(fail_, d->name, *data));
            });
        }
        int particle_vector_load_mas(const psum_obj_particle_vector_desc* d, const char* file) {
            if (!file) return null_argument("file");
            return judged(d, [&] { return particle_vector_manager_.load_mas(fail_, d->name, file); });
        }
        int particle_vector_save_mas(const psum_obj_particle_vector_desc* d, const char* file) {
            if (!file) return null_argument("file");
            int r = judge(d);
            if (!r && !file) r = null_argument("file");
            if (!r) r = refuse_bound_file(file);
            return r ? r : int(particle_vector_manager_.save_mas(fail_, d->name, file));
        }
        // the mas templates of this build's particles, in the two forms a file takes
        int particle_mas_template(int dim, const char* file) {
            if (!file) return null_argument("file");
            int r = refuse_bound_file(file);
            if (!r && (dim < 1 || dim > 3)) r = fail_.report(PSUM_ERR_ARG, "dim is not 1, 2 or 3");
            return r ? r : int(particle_vector_manager_.template_particle(fail_, dim, file));
        }
        int particle_vector_mas_template(int dim, const char* file) {
            if (!file) return null_argument("file");
            int r = refuse_bound_file(file);
            if (!r && (dim < 1 || dim > 3)) r = fail_.report(PSUM_ERR_ARG, "dim is not 1, 2 or 3");
            return r ? r : int(particle_vector_manager_.template_vector(fail_, dim, file));
        }

        // inserts particles from a particle vector into a species, with optional grid-gated fused deposit
        int species_insert(const psum_obj_species_desc* species, const psum_obj_particle_vector_desc* particles,
                           const psum_opt_deposit_desc* deposit, size_t* accepted) {
            if (accepted) *accepted = 0;
            int r = judge(species);
            if (!r) r = judge(particles);
            if (r) return r;
            if (species->dim != particles->dim)
                return fail_.report(PSUM_ERR_CONFLICT_TYPE, std::string("the species '") + species->name
                    + "' and the particle vector '" + particles->name + "' are not of one dimension");
            if (!deposit) return species_manager_.insert(fail_, species->name, particles->name, accepted);
            psum_obj_field_desc dep_field{};
            if ((r = validate_inject_deposit(species->name, *deposit, &dep_field))) return r;
            return through_species_field(species->name, deposit->field, [&](auto dc, auto& grp, auto& f, failure& why) -> int {
                constexpr int D = decltype(dc)::value;
                using part_t = typename Universe::template particle<D>;
                particle_operation_dispatch::constants<part_t> k;
                if (const int need = resolve_inject_constants(k, grp, species->name, *deposit, why)) return need;
                return particle_vector_manager_.dispatch(particles->name, why, [&](auto vdim, auto& v) -> int {
                    if constexpr (decltype(vdim)::value != D) return PSUM_ERR_CONFLICT_TYPE;
                    else if constexpr (is_device_vector<std::remove_cvref_t<decltype(v)>>::value)
                        return particle_operation_dispatch::inject_device_vector<Universe, D>(
                            mng_, species->name, grp, f, k, deposit->e_id, v, accepted);
                    else
                        return particle_operation_dispatch::inject_host_vector<Universe, D>(
                            mng_, species->name, grp, f, k, deposit->e_id, v, accepted);
                });
            });
        }

        // imports particles from host SoA arrays into a species, with optional grid-gated fused deposit
        int species_import(const psum_obj_species_desc* species, const psum_particles_import* data,
                           const psum_opt_deposit_desc* deposit, size_t* accepted) {
            if (accepted) *accepted = 0;
            if (!data) return null_argument("data");
            int r = judge(species);
            if (!r) r = check_import_data(data, species->dim);
            if (r) return r;
            if (!deposit) {
                r = species_manager_.import_particles(fail_, species->name, *data);
                if (!r && accepted) *accepted = data->count;
                return r;
            }
            psum_obj_field_desc dep_field{};
            if ((r = validate_inject_deposit(species->name, *deposit, &dep_field))) return r;
            return through_species_field(species->name, deposit->field, [&](auto dc, auto& grp, auto& f, failure& why) -> int {
                constexpr int D = decltype(dc)::value;
                using part_t = typename Universe::template particle<D>;
                particle_operation_dispatch::constants<part_t> k;
                if (const int need = resolve_inject_constants(k, grp, species->name, *deposit, why)) return need;
                std::vector<part_t> cand = build_particles<part_t>(*data);
                return particle_operation_dispatch::inject_host_vector<Universe, D>(
                    mng_, species->name, grp, f, k, deposit->e_id, cand, accepted);
            });
        }

        // ---------- particle operations ----------

        // adds weight_charge of every particle onto the scalar field named
        // (grid dim as the electric field, mapping/order per e_id)
        int deposit_step(const psum_opt_deposit_desc& d) {
            psum_obj_species_desc species{};
            psum_obj_field_desc field{};
            int r = lookup(d.species, "species", &species);
            if (!r) r = lookup(d.field, "field", &field);
            if (!r) r = judge_read(&field);
            if (r) return r;
            if (d.kind != PSUM_DEPOSIT_CHARGE && d.kind != PSUM_DEPOSIT_COUNT) return fail_.report(PSUM_ERR_ARG, "kind: a PSUM_DEPOSIT_* value");
            return through_species_field(d.species, d.field, [&](auto dc, auto& grp, auto& f, failure& why) -> int {
                constexpr int D = decltype(dc)::value;
                using namespace particle_operation_dispatch;
                constants<typename Universe::template particle<D>> k;
                k.count_only = d.kind == PSUM_DEPOSIT_COUNT;
                const bool have = k.count_only ? resolve_weight(k, grp, d.weight) : resolve_weight_charge(k, grp, d.weight);
                return have ? deposit_one<Universe, D>(mng_, d.species, grp, f, k, d.e_id) : species_manager_.report(why, PSUM_ERR_ARG, d.species);
            });
        }

        // free flight: the drift operator for every particle (no strategy)
        int drift_step(const psum_opt_drift_desc& d) {
            psum_obj_species_desc species{};
            psum_obj_field_desc deposit{};
            int r = lookup(d.species, "species", &species);
            if (!r) r = judge_deposit(d.deposit_field, &deposit);
            if (r) return r;
            return through_species(d.species, d.deposit_field, [&](failure& why) {
                return species_manager_.dispatch_species(d.species, why, [&](auto dc, auto& grp) -> int {
                    constexpr int D = decltype(dc)::value;
                    particle_operation_dispatch::constants<typename Universe::template particle<D>> k;
                    const int need = push_constants(k, grp, d.species, 0.0, d.deposit_field != nullptr, d.deposit_weight, why);
                    if (need) return need;
                    return push_of<D>(d.species, grp.size(), why,
                        [&](auto& router) { return particle_operation_dispatch::drift_one<Universe, D>(mng_, d.species, grp, k, d.e_id, d.dt,
                                                                                                    d.deposit_field, router); },
                        [&] { return particle_operation_dispatch::drift_one<Universe, D>(mng_, d.species, grp, k, d.e_id, d.dt, d.deposit_field); });
                });
            });
        }

        int leapfrog_step(const psum_opt_leapfrog_desc& d) {
            psum_obj_species_desc species{};
            psum_obj_field_desc e_field{}, deposit{};
            int r = lookup(d.species, "species", &species);
            if (!r) r = lookup(d.e_field, "e_field", &e_field);
            if (!r) r = judge_read(&e_field);
            if (!r) r = judge_deposit(d.deposit_field, &deposit);
            if (r) return r;
            return through_species_field(d.species, d.e_field, [&](auto dc, auto& grp, auto& f, failure& why) -> int {
                constexpr int Dim = decltype(dc)::value;
                particle_operation_dispatch::constants<typename Universe::template particle<Dim>> k;
                const int need = push_constants(k, grp, d.species, d.q_m, d.deposit_field != nullptr, d.deposit_weight, why);
                if (need) return need;
                return push_of<Dim>(d.species, grp.size(), why,
                    [&](auto& router) { return particle_operation_dispatch::leapfrog_one<Universe, Dim>(mng_, d.species, grp, f, k, d.e_id, d.dt,
                                                                                                d.deposit_field, router); },
                    [&] { return particle_operation_dispatch::leapfrog_one<Universe, Dim>(mng_, d.species, grp, f, k, d.e_id, d.dt, d.deposit_field); });
            });
        }

        int boris_step(const psum_opt_boris_desc& d) {
            psum_obj_species_desc species{};
            psum_obj_field_desc e_field{}, b_field{}, deposit{};
            int r = lookup(d.species, "species", &species);
            if (!r) r = lookup(d.e_field, "e_field", &e_field);
            if (!r) r = lookup(d.b_field, "b_field", &b_field);
            if (!r) r = judge_read(&e_field);
            if (!r) r = judge_read(&b_field);
            if (!r) r = judge_deposit(d.deposit_field, &deposit);
            if (r) return r;
            // the E and B fields are looked up one after the other; the species dim fixes the particle type
            return through_species_field(d.species, d.e_field, [&](auto dc, auto& grp, auto& ef, failure& why) -> int {
                constexpr int Dim = decltype(dc)::value;
                particle_operation_dispatch::constants<typename Universe::template particle<Dim>> k;
                const int need = push_constants(k, grp, d.species, d.q_m, d.deposit_field != nullptr, d.deposit_weight, why);
                if (need) return need;
                // B was looked up above: its dispatch speaks into why with the rest
                return field_manager_.dispatch_field(d.b_field, why, [&](auto& bf) {
                    return push_of<Dim>(d.species, grp.size(), why,
                        [&](auto& router) { return particle_operation_dispatch::boris_one<Universe, Dim>(mng_, d.species, grp, ef, bf, k, d.e_id, d.b_id,
                                                                                                   d.dt, d.deposit_field, router); },
                        [&] { return particle_operation_dispatch::boris_one<Universe, Dim>(mng_, d.species, grp, ef, bf, k, d.e_id, d.b_id, d.dt, d.deposit_field); });
                });
            });
        }

        // save one object (one species / one field) into a named .mas, and load it back
        int species_save(const psum_obj_species_desc* d, const char* path) {
            int r = judge(d);
            if (!r && !path) r = null_argument("path");
            if (!r) r = refuse_bound_file(path);
            return r ? r : int(species_manager_.save_mas(fail_, d, path));
        }
        int field_save(const psum_obj_field_desc* d, const char* path) {
            int r = judge(d);
            if (!r && !path) r = null_argument("path");
            if (!r) r = refuse_bound_file(path);
            return r ? r : int(field_manager_.save_mas(fail_, d, path));
        }
        // load one object back from the file its save wrote: the file's content and invariants become the object's;
        // when they differ from the descriptor's the code is CONFLICT_* (the object is the file's now, the descriptor stale)
        int species_load(const psum_obj_species_desc* d, const char* path) {
            int r = judge(d);
            if (!r && !path) r = null_argument("path");
            return r ? r : int(species_manager_.load_mas(fail_, d, path));
        }
        int field_load(const psum_obj_field_desc* d, const char* path) {
            int r = judge(d);
            if (!r && !path) r = null_argument("path");
            return r ? r : int(field_manager_.load_mas(fail_, d, path));
        }
        int field_plot(const psum_obj_field_desc* d, const char* path, const char* variable_names, double time) {
            int r = judge(d);
            if (!r && !path) r = null_argument("path");
            return r ? r : int(field_manager_.plot(fail_, d->name, path, variable_names, time));
        }
        int leave_buffer_get(const psum_obj_species_desc* d, psum_particles_export* out) {
            if (!out) return null_argument("out");
            return judged(d, [&] {
                if (const int r = asked_the_unbound(out)) return r;
                return int(species_manager_.leave_buffer(fail_, d->name, out));
            });
        }
        // an array of `io` asks for a property this universe's particles do not carry: ARG, or 0
        template <typename Io>
        int asked_the_unbound(const Io* io) {
            const char* which = unbound_property<typename Universe::template particle<1>>(*io);
            return which ? fail_.report(PSUM_ERR_ARG, std::string("this universe's particles carry no ") + which) : PSUM_OK;
        }
        int check_import_data(const psum_particles_import* data, int expected_dim) {
            if (data->dim != 0 && data->dim != expected_dim)
                return fail_.report(PSUM_ERR_ARG, "import dim does not match the target's dimension");
            if (const int r = asked_the_unbound(data)) return r;
            const char* missing = missing_import_property<typename Universe::template particle<1>>(*data);
            if (missing)
                return fail_.report(PSUM_ERR_ARG, std::string("import is missing required particle property: ") + missing);
            return PSUM_OK;
        }
        int validate_inject_deposit(const char* target_species, const psum_opt_deposit_desc& dep, psum_obj_field_desc* field_out) {
            if (dep.species && dep.species[0] != '\0' && std::strcmp(dep.species, target_species) != 0)
                return fail_.report(PSUM_ERR_ARG, std::string("deposit->species '") + dep.species
                    + "' does not match target species '" + target_species + "'");
            if (!dep.field) return null_argument("deposit->field");
            int r = lookup(dep.field, "deposit->field", field_out);
            if (!r) r = judge_deposit(field_out);
            if (r) return r;
            if (dep.kind != PSUM_DEPOSIT_CHARGE && dep.kind != PSUM_DEPOSIT_COUNT)
                return fail_.report(PSUM_ERR_ARG, "kind: a PSUM_DEPOSIT_* value");
            return PSUM_OK;
        }
        template <typename Particle, typename Group>
        int resolve_inject_constants(particle_operation_dispatch::constants<Particle>& k, const Group& grp,
                                     const char* species_name, const psum_opt_deposit_desc& dep, failure& f) {
            using namespace particle_operation_dispatch;
            k.count_only = dep.kind == PSUM_DEPOSIT_COUNT;
            const bool have = k.count_only ? resolve_weight(k, grp, dep.weight) : resolve_weight_charge(k, grp, dep.weight);
            return have ? PSUM_OK : int(species_manager_.report(f, PSUM_ERR_ARG, species_name));
        }

        // runtime introspection of the engine's universe
        int universe_info(psum_universe_info* info) {
            using P1 = typename Universe::template particle<1>;
            using PosV = std::remove_cvref_t<decltype(psum::tag::get<pt::position>(std::declval<P1&>()))>;
            using VelV = std::remove_cvref_t<decltype(psum::tag::get<pt::velocity>(std::declval<P1&>()))>;
            info->dim_mask = Universe::dim_mask;
            info->pos_scalar = std::is_same_v<typename PosV::Scalar, float> ? PSUM_SCALAR_FLOAT : PSUM_SCALAR_DOUBLE;
            info->vel_scalar = std::is_same_v<typename VelV::Scalar, float> ? PSUM_SCALAR_FLOAT : PSUM_SCALAR_DOUBLE;
            info->e_order = Universe::e_order;
            info->b_order = Universe::b_order;
            info->auto_wrap = Universe::auto_wrap ? 1 : 0;
            info->enable_float_fields = Universe::enable_float_fields ? 1 : 0;
            info->particle_has_mass = P1::template contains<pt::mass>() ? 1 : 0;
            info->particle_has_charge = P1::template contains<pt::charge>() ? 1 : 0;
            info->particle_has_weight = P1::template contains<pt::weight>() ? 1 : 0;
            info->particle_has_random_seed = P1::template contains<pt::random_seed>() ? 1 : 0;
            return PSUM_OK;
        }

        // the queue the engine works on, told in plain values
        int queue_info(psum_queue_info* info) {
            if (!info) return PSUM_ERR_ARG;
            *info = psum_queue_info{};
            const sycl::device device = q_.get_device();
            snprintf(info->device, sizeof info->device, "%s", device.get_info<sycl::info::device::name>().c_str());
            snprintf(info->vendor, sizeof info->vendor, "%s", device.get_info<sycl::info::device::vendor>().c_str());
            snprintf(info->platform, sizeof info->platform, "%s", device.get_platform().get_info<sycl::info::platform::name>().c_str());
            info->kind = device.is_host() ? 0 : device.is_cpu() ? 1 : device.is_gpu() ? 2 : 3;
            info->in_order = q_.has_property<sycl::property::queue::in_order>() ? 1 : 0;
            return PSUM_OK;
        }

        int field_add(const psum_obj_field_desc* d, double v) { return judged(d, [&] { return field_operation_.add(fail_, d->name, v); }); }
        // y = a * x + b * y on every node
        int field_axpby(double a, const psum_obj_field_desc* x, double b, const psum_obj_field_desc* y) {
            if (!x || !y) return null_argument("x or y");
            int r = judge(y);
            if (!r) r = judge(x);
            return r ? r : field_operation_.axpby(fail_, a, x->name, b, y->name);
        }
        int field_interp(const psum_obj_field_desc* field, int order, const double* points, size_t count, double* out) {
            if (!points || !out) return null_argument("points or out");
            if (order < 0 || order > 4) return fail_.report(PSUM_ERR_ARG, "order: 0 to 4");
            return judged(field, [&] { return field_operation_.interp(fail_, field->name, order, points, count, out); });
        }

        // ---------------- the material set: one per engine ----------------
        int material_init(const psum_opt_particle_boundary_set_desc* d) {
            if (!d) return null_argument("set");
            if (materials_.built()) return fail_.report(PSUM_ERR_EXISTS, "the engine has a material set already: one per engine");
            const material::claim_fn claim = [&](failure& f, const std::vector<std::string>& names) { return claim_doubles(names, f); };
            return materials_.init(fail_, *d, scalar_manager_, field_manager_, particle_vector_manager_, q_, claim);
        }
        // the species pushed as populations of the material set's boundaries, each with its population
        int population_register(const psum_obj_species_desc* species, const int* populations, int count) {
            if (!species || !populations) return null_argument("species or populations");
            return materials_.register_populations(fail_, species, populations, count, species_manager_);
        }
        int material_collected_get(int material, int population, psum_material_collected* out) {
            if (!out) return null_argument("out");
            if (!materials_.built()) return fail_.report(PSUM_ERR_NOT_FOUND, "the engine has no material set");
            return materials_.collected(material, population, out, fail_);
        }
        int material_collected_reset(int material, int population) {
            if (!materials_.built()) return fail_.report(PSUM_ERR_NOT_FOUND, "the engine has no material set");
            return materials_.reset_collected(material, population, fail_);
        }

        int claim_leave_buffer(const char* species, int dim, failure& f) {
            const std::string lb_name = std::string(species) + "_leave_buffer";
            psum_obj_particle_vector_desc d{};
            d.name = lb_name.c_str();
            d.dim = dim;
            d.on_device = 1;
            const auto verdict = particle_vector_manager_.check(d);
            if (verdict == PSUM_ERR_EXISTS) return PSUM_OK;
            if (verdict == PSUM_ERR_NOT_FOUND) return particle_vector_manager_.create(f, &d);
            return particle_vector_manager_.report(f, verdict, lb_name.c_str());
        }

        template <int Dim, typename WithBoundary, typename Free>
        int push_of(const char* species, size_t count, failure& f, WithBoundary&& with_boundary, Free&& free) {
            if (const int lb = claim_leave_buffer(species, Dim, f)) return lb;
            if constexpr (Dim < 2) return free();   // a material set takes 2d and 3d species only
            else {
                if (!materials_.before_push(species, count, scalar_manager_, field_manager_)) return free();
                const int done = with_boundary(materials_.template router<Dim>());
                const int after = material_after_push<Dim>(species, f);
                return after ? after : done;
            }
        }
        
        template <int Dim>
        int material_after_push(const char* species, failure& f) {
            if (const char* const atom = materials_.atom_species(Dim)) {   // none: no atom species takes them
                const int handed = species_manager_.dispatch_species(atom, f, [&](auto dc, auto& atoms_group) -> int {
                    // the atom species is of the ions' dimension (so it was registered): the other dimensions are not it
                    if constexpr (decltype(dc)::value == Dim)
                        materials_.template after_push<Dim>(species, [&](auto& atoms) { atoms_group.template insert<false>(atoms); });
                    return PSUM_OK;
                });
                if (handed) return handed;
            }
            return materials_.records_after_push(f, particle_vector_manager_);
        }

        // ---------------- an engine as a file, and back ----------------
        // one mas file with every object the families hold, each under object_manager's key
        int save_all(const char* path) {
            if (!path) return null_argument("path");
            try {
                mng_.save(path);
            } catch (const std::exception& e) {
                return fail_.report(PSUM_ERR_IO, std::string("the file '") + path + "': the engine could not be saved: " + e.what());
            }
            return PSUM_OK;
        }

    private:
        
        // PSUM_OK when the object is there and as the descriptor says; else the family's word about it
        template <typename Manager, typename Desc>
        int judged_by(const Manager& family, const Desc& d) {
            const int verdict = family.check(d);
            return verdict == PSUM_ERR_EXISTS ? PSUM_OK : family.report(fail_, verdict, d.name);
        }
        // the descriptor pointer, then the name in it: a null one is said by the argument's name
        template <typename Desc>
        int present(const Desc* d, const char* argument) {
            if (!d) return null_argument(argument);
            if (!d->name) return null_argument(std::string(argument) + "->name");
            return PSUM_OK;
        }
        int judge(const psum_obj_grid_desc* d) { const int r = present(d, "grid"); return r ? r : judged_by(grid_manager_, *d); }
        int judge(const psum_obj_field_desc* d) { const int r = present(d, "field"); return r ? r : judged_by(field_manager_, *d); }
        int judge(const psum_obj_species_desc* d) { const int r = present(d, "species"); return r ? r : judged_by(species_manager_, *d); }
        int judge(const psum_obj_scalar_desc* d) { const int r = present(d, "scalar"); return r ? r : judged_by(scalar_manager_, *d); }
        int judge(const psum_obj_particle_vector_desc* d) { const int r = present(d, "particles"); return r ? r : judged_by(particle_vector_manager_, *d); }
        
        template <typename Desc, typename Work>
        int judged(const Desc* d, Work&& work) {
            const int r = judge(d);
            return r ? r : work();
        }
        // the descriptor of the object a name stands for, judged against it: a name of no object is NOT_FOUND
        int lookup(const char* name, const char* argument, psum_obj_species_desc* d) {
            if (!name) return null_argument(argument);
            if (!species_manager_.desc_get(name, d)) return species_manager_.report(fail_, PSUM_ERR_NOT_FOUND, name);
            return judge(d);
        }
        int lookup(const char* name, const char* argument, psum_obj_field_desc* d) {
            if (!name) return null_argument(argument);
            if (!field_manager_.desc_get(name, d)) return field_manager_.report(fail_, PSUM_ERR_NOT_FOUND, name);
            return judge(d);
        }
        // the optional descriptor of an operator: absent is fine
        template <typename Desc>
        int judge_or_none(const Desc* d) { return d ? judge(d) : PSUM_OK; }
        // a field a push reads: on the device
        int judge_read(const psum_obj_field_desc* d) {
            const int r = judge(d);
            if (r || d->on_device) return r;
            return fail_.report(PSUM_ERR_ARG, std::string("the field '") + d->name + "' is a host field: a push reads a device field");
        }
        // a field a push deposits onto as it goes: on the device, a double scalar field
        int judge_deposit(const psum_obj_field_desc* d) {
            const int r = judge_or_none(d);
            if (r || !d) return r;
            if (!d->on_device || !is_double_scalar(d))
                return fail_.report(PSUM_ERR_ARG, std::string("the field '") + d->name + "' is not a device field of double scalars: a push deposits onto one");
            return PSUM_OK;
        }
        // the same by name; no name is no deposit
        int judge_deposit(const char* name, psum_obj_field_desc* d) {
            if (!name) return PSUM_OK;
            const int r = lookup(name, "deposit_field", d);
            return r ? r : judge_deposit(d);
        }
        static bool is_double_scalar(const psum_obj_field_desc* d) { return d->scalar_kind == PSUM_SCALAR_DOUBLE && d->quantity_size == 1; }

        sycl::queue q_{sycl::default_selector()};
        serialization::object_manager mng_;
        std::string bound_;                 // the file an engine was restored from is the engine's to read: an object saved into it would cut the objects of it that are not in memory yet
        int refuse_bound_file(const char* path) {
            std::error_code ec;
            if (bound_.empty() || !std::filesystem::exists(path, ec)) return PSUM_OK;
            const bool same = std::filesystem::equivalent(path, bound_, ec);
            if (!same || ec) return PSUM_OK;
            return fail_.report(PSUM_ERR_IO, std::string("the file '") + path + "': the engine was restored from it, so nothing of it is saved there");
        }
        failure fail_;                          // handed down to whatever fails in the call: its notes stay until taken, its code is one call's
        psum_status last_code_ = PSUM_OK;       // the code of the most recent call that failed; PSUM_OK once the notes are taken
        grid_manager<Universe> grid_manager_;          // declared before field_manager_: that one refers to it
        field_manager<Universe> field_manager_;
        field_operation<Universe> field_operation_;   // numerical work on fields
        particle_vector_manager<Universe> particle_vector_manager_;   // vector<P> and device_vector<P> objects: the form particles are inserted in
        species_manager<Universe> species_manager_;
        material::material_manager<Universe> materials_;   // the particle boundaries, once material_init built them
        scalar_manager scalar_manager_;           // named int / double values
        poisson::slots poisson_slots_;

        // the constants a push or a deposit needs.
        // From the three channels: the call, or the species, or the particle
        template <typename Particle, typename Group>
        int push_constants(particle_operation_dispatch::constants<Particle>& k, const Group& grp,
                           const char* species_name, double q_m, bool deposit, double deposit_weight, failure& f) {
            using namespace particle_operation_dispatch;
            if (!resolve_q_m(k, grp, q_m) || (deposit && !resolve_weight_charge(k, grp, deposit_weight))) {
                return species_manager_.report(f, PSUM_ERR_ARG, species_name);
            }
            return PSUM_OK;
        }

        int pos_vel_only(const char* species) {
            if constexpr (Universe::has_bindings) {
                return fail_.report(PSUM_ERR_UNSUPPORTED, std::string("species '") + species
                    + "': this build's particles carry more than position and velocity: use species_import or a particle vector");
            }
            return PSUM_OK;
        }
        
        int claim_doubles(const std::vector<std::string>& names, failure& f) {
            psum_obj_scalar_desc d{};
            d.kind = PSUM_SCALAR_DOUBLE;
            for (const std::string& name : names) {                 // looked at first, all of them
                d.name = name.c_str();
                const auto verdict = scalar_manager_.check(d);       // reads only: reports nothing
                if (verdict != PSUM_ERR_NOT_FOUND && verdict != PSUM_ERR_EXISTS) return scalar_manager_.create(f, &d);
            }
            for (const std::string& name : names) {                 // then made, the free ones
                d.name = name.c_str();
                if (scalar_manager_.check(d) == PSUM_ERR_NOT_FOUND) {
                    const int r = scalar_manager_.create(f, &d);
                    if (r) return r;
                }
            }
            return PSUM_OK;
        }
        template <typename F>
        int through_species(const char* species_name, const char* deposit_name, F&& fn) {
            failure why;
            const int r = fn(why);
            if (r != PSUM_ERR_NOT_FOUND) {
                if (r) {                      // said after whatever this call has said already
                    if (fail_.code == PSUM_OK) fail_.code = why.code;
                    fail_.notes.insert(fail_.notes.end(), why.notes.begin(), why.notes.end());
                }
                return r;
            }
            std::string said = std::string("the species '") + species_name + "'";
            if (deposit_name) said += std::string(" and the field '") + deposit_name + "'";
            return fail_.report(PSUM_ERR_ARG, said + ": the strategy has no arm for them");
        }
        template <typename F>
        int through_species_field(const char* species_name, const char* field_name, F&& fn) {
            failure why;                      // what fn and the two dispatches say: the kernel's word first, the notes after it
            const int r = species_manager_.dispatch_species(species_name, why, [&](auto dc, auto& grp) -> int {
                return field_manager_.dispatch_field(field_name, why, [&](auto& f) -> int { return fn(dc, grp, f, why); });
            });
            if (r != PSUM_ERR_NOT_FOUND) {
                if (r) {                      // said after whatever this call has said already
                    if (fail_.code == PSUM_OK) fail_.code = why.code;
                    fail_.notes.insert(fail_.notes.end(), why.notes.begin(), why.notes.end());
                }
                return r;
            }
            return fail_.report(PSUM_ERR_ARG, std::string("the species '") + species_name + "' and the field '" + field_name
                                + "': the strategy has no arm for them");
        }

    };

    // gives back what psum_engine_last_error_take handed out; a failure that never was taken is fine
    inline void release_failure(psum_failure& failure) noexcept {
        if (failure.notes) {
            for (int i = 0; i < failure.count; i++) delete[] failure.notes[i];
            delete[] failure.notes;
        }
        delete[] failure.lengths;
        failure = psum_failure{};
    }

} // namespace psum_runtime

#endif
