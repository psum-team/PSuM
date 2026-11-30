#ifndef PSUM_RUNTIME_PSUM_ENGINE_HPP
#define PSUM_RUNTIME_PSUM_ENGINE_HPP

// psum_engine<Universe>: one engine under a certain universe configuration.
// engine = object_manager + PIC algorithm interface. 
// psum_engine is designed as the implementation layer of low-level API in psum runtime.

#include <psum/psum.hpp>
#include <array>
#include <cstdio>
#include <string>
#include <type_traits>
#include "psum_runtime_api.h"
#include "failure.hpp"
#include "universe.hpp"
#include "particle_operation.hpp"
#include "particle_operation_dispatch.hpp"
#include "grid_manager.hpp"
#include "field_manager.hpp"
#include "field_operation.hpp"
#include "species_manager.hpp"
#include "scalar_manager.hpp"
#include "particle_vector_manager.hpp"
#include "poisson.hpp"
#include "poisson_body.hpp"

namespace psum_runtime {

    using namespace psum::prelude;
    namespace pt = psum::property;   // this header stands on its own

    void release_failure(psum_failure& failure) noexcept;

    template <typename Universe>
    class psum_engine {
    public:

        psum_engine()
            : mng_("", q_), grid_manager_(mng_), field_manager_(mng_, q_, grid_manager_),
              field_operation_(field_manager_), species_manager_(mng_), scalar_manager_(mng_), particle_vector_manager_(mng_) {}

        void begin() {
            if (fail_.code != PSUM_OK)
                fail_.note(std::string("+ error code ") + psum_status_name(fail_.code) + " was not taken");
            fail_.code = PSUM_OK;
        }
        int checked(int code) {
            if (code != PSUM_OK) last_code_ = psum_status(code);
            return code;
        }
        int null_argument(const char* which) {
            return fail_.report(PSUM_ERR_ARG, std::string("a pointer argument that must not be null is: ") + which);
        }
        template <typename Call, typename = std::enable_if_t<std::is_invocable_v<Call&>>>
        int checked(Call&& call, bool starts_a_call = true) {
            if (starts_a_call) begin();
            try {
                return checked(call());
            } catch (const std::exception& e) {
                return checked(fail_.report(PSUM_ERR_BACKEND, e.what()));
            } catch (...) {
                return checked(fail_.report(PSUM_ERR_BACKEND, "an exception the library did not describe"));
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
                if (d.node_count[i] < 1 || !(d.lower[i] < d.upper[i])) {
                    return fail_.report(PSUM_ERR_ARG, std::string("the grid '") + d.name
                        + "' needs at least one cell on every axis, and a lower bound below its upper bound");
                }
            return grid_manager_.create(fail_, &d);
        }
        int create_field(psum_obj_field_desc& d, const char* grid_name) {
            return field_manager_.create(fail_, &d, grid_name);
        }
        // create from name + necessary parameters, RETURN an authentic desc
        int create_field_from_params(const char* name, const char* grid_name,
                                     int quantity_size, int scalar_kind, int on_device,
                                     psum_obj_field_desc* out) {
            if (!name || !grid_name || !out) return null_argument("name or grid_name or out");
            psum_obj_field_desc d = {};
            d.name = name;
            d.on_device = on_device;
            d.quantity_size = quantity_size;
            d.scalar_kind = scalar_kind;
            int r = create_field(d, grid_name);
            if (r == PSUM_OK || r == PSUM_ERR_EXISTS) *out = d;
            return r;
        }
        int field_desc_get(const char* name, psum_obj_field_desc* out) {
            if (!name || !out) return null_argument("name or out");
            return field_manager_.desc_get(name, out) ? PSUM_OK : field_manager_.report(fail_, PSUM_ERR_NOT_FOUND, name);
        }
        int fill_field(const char* n, double v) { return field_operation_.fill_field(fail_, n, v); }
        int field_get_node(const char* n, const int* i, double* v) { return field_operation_.field_get_node(fail_, n, i, v); }
        int field_shape(const char* n, psum_field_shape* s) {
            return field_operation_.field_shape(fail_, n, &s->dim, s->node_counts, &s->quantity_size, &s->scalar_kind);
        }
        int host_field_fill(const char* n, double v) { return field_operation_.host_field_fill(fail_, n, v); }
        int host_field_get_node(const char* n, const int* i, double* v) { return field_operation_.host_field_get_node(fail_, n, i, v); }
        int host_field_shape(const char* n, psum_field_shape* s) {
            return field_operation_.host_field_shape(fail_, n, &s->dim, s->node_counts, &s->quantity_size, &s->scalar_kind);
        }
        int field_copy(const char* d, const char* s) { return field_operation_.field_copy(fail_, d, s); }
        int zero_field(const char* n) { return field_operation_.zero_field(fail_, n); }
        int host_zero_field(const char* n) { return field_operation_.host_zero_field(fail_, n); }
        int deposit_to_density(const char* n, int axi, double scale) { return field_operation_.deposit_to_density(fail_, n, axi, scale); }
        int host_field_copy(const char* d, const char* s) { return field_operation_.host_field_copy(fail_, d, s); }

        // ---------- poisson solve ----------
        int poisson_init(const psum_opt_poisson_desc& p) {
            if (!p.bc_kinds || !p.grid) return null_argument("bc_kinds or grid");
            if (p.body_count < 0 || p.conductor_body_count < 0 || p.dielectric_body_count < 0)
                return fail_.report(PSUM_ERR_ARG, "body_count, conductor_body_count and dielectric_body_count cannot be negative");
            // the 1d slot takes no body: said here, before any file is read
            if (p.solver_kind == PSUM_POISSON_1D
                && (p.body_count || p.conductor_body_count || p.dielectric_body_count)) {
                return fail_.report(PSUM_ERR_UNSUPPORTED, "the 1d slot takes no body: bodies are for the 2d and 3d slots");
            }
            // the bodies are read here; conductor and dielectric bodies refer to them by index
            poisson::body_cond bodyc;
            bodyc.mapping = p.body_mapping;
            bodyc.slice_z = p.body_slice_z;
            for (int i = 0; i < p.body_count; i++) {
                if (!p.bodies || !p.bodies[i].file) return null_argument("bodies or bodies[i].file");
                const psum_opt_poisson_body_desc& b = p.bodies[i];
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
            return poisson::init(fail_, mng_, poisson_slots_, p.solver_kind, p.bc_kinds, p.robin_center,
                                p.grid, p.backend, p.options, p.epsilon, bodyc, claim);
        }
        int poisson_set_bc_value(int solver_kind, int boundary_index, double value) {
            return poisson::bc_value(fail_, mng_, poisson_slots_, solver_kind, boundary_index, value);
        }
        // the value of a conductor body is the managed double of its name,
        // bound when the solver was initialized
        int poisson_set_body_value(const char* name, double value) {
            if (!name) return null_argument("name");
            if (!poisson::is_conductor_name(poisson_slots_, name))
                return fail_.report(PSUM_ERR_NOT_FOUND, std::string("'") + name + "' is not the name of a conductor body of this engine");
            return scalar_manager_.set(fail_, name, value);
        }
        int poisson_solve_d(int solver_kind, const char* rho_name, const char* phi_name) {
            if (!rho_name || !phi_name) return null_argument("rho_name or phi_name");
            return poisson::solve_d(fail_, mng_, poisson_slots_, solver_kind, rho_name, phi_name);
        }
        int poisson_solve_h(int solver_kind, const char* rho_name, const char* phi_name) {
            if (!rho_name || !phi_name) return null_argument("rho_name or phi_name");
            return poisson::solve_h(fail_, mng_, poisson_slots_, solver_kind, rho_name, phi_name);
        }

        // ---------- particles ----------
        int create_particles(psum_obj_species_desc& d) {
            if (!d.name) return null_argument("species->name");
            return species_manager_.create(fail_, &d);
        }
        int create_scalar(psum_obj_scalar_desc& d) {
            if (!d.name) return null_argument("scalar->name");
            return scalar_manager_.create(fail_, &d);
        }
        // the value of the int / the double under `name`
        int scalar_get_int(const char* name, int* out) {
            if (!name || !out) return null_argument("name or out");
            return scalar_manager_.get(fail_, name, *out);
        }
        int scalar_get_double(const char* name, double* out) {
            if (!name || !out) return null_argument("name or out");
            return scalar_manager_.get(fail_, name, *out);
        }
        int scalar_set_int(const char* name, int value) {
            if (!name) return null_argument("name");
            return scalar_manager_.set(fail_, name, value);
        }
        int scalar_set_double(const char* name, double value) {
            if (!name) return null_argument("name");
            return scalar_manager_.set(fail_, name, value);
        }
        int scalar_desc_get(const char* name, psum_obj_scalar_desc* out) {
            if (!name || !out) return null_argument("name or out");
            return scalar_manager_.desc_get(name, out) ? PSUM_OK : scalar_manager_.report(fail_, PSUM_ERR_NOT_FOUND, name);
        }
        // the value of a scalar of any kind, in the member of psum_scalar_value that goes with it
        int scalar_get(const char* name, psum_scalar_value* out) {
            if (!name || !out) return null_argument("name or out");
            return scalar_manager_.get_any(fail_, name, *out);
        }
        int scalar_set(const char* name, const psum_scalar_value* value) {
            if (!name || !value) return null_argument("name or value");
            return scalar_manager_.set_any(fail_, name, *value);
        }
        int species_desc_get(const char* name, psum_obj_species_desc* out) {
            if (!name || !out) return null_argument("name or out");
            return species_manager_.desc_get(name, out) ? PSUM_OK : species_manager_.report(fail_, PSUM_ERR_NOT_FOUND, name);
        }
        // particles made of pos/vel alone. Where this build's particles carry
        // more, these refuse: what they would make is not a particle of this
        // build (pos_vel_only says so)
        int append_particle(const char* name, const double* pos, const double* vel) {
            if (!name || !pos || !vel) return null_argument("name or pos or vel");
            const int refused = pos_vel_only(name);
            if (refused) return refused;
            return species_manager_.append(fail_, name, pos, vel);
        }
        int append_particles(const char* name, size_t count, const double* pos, const double* vel) {
            if (!name || (!pos && count) || (!vel && count)) return null_argument("name or pos or vel");
            const int refused = pos_vel_only(name);
            if (refused) return refused;
            return species_manager_.append_n(fail_, name, count, pos, vel);
        }
        int particles_count(const char* name, size_t* count) { return species_manager_.count(fail_, name, count); }
        int particles_size(const char* name, size_t* count, int* dim) { return species_manager_.size(fail_, name, count, dim); }
        int particles_compress(const char* name) { return species_manager_.compress(fail_, name); }
        int particles_get_all(const char* name, double* pos, double* vel) { return species_manager_.get_all_pv(fail_, name, pos, vel); }
        int particles_get(const char* name, size_t index, double* pos, double* vel) { return species_manager_.get(fail_, name, index, pos, vel); }

        // ---------- particle vectors ----------
        int create_particle_vector(psum_obj_particle_vector_desc& d) {
            if (!d.name) return null_argument("vector->name");
            return particle_vector_manager_.create(fail_, &d);
        }
        int particle_vector_desc_get(const char* name, psum_obj_particle_vector_desc* out) {
            return particle_vector_manager_.desc_get(name, out) ? PSUM_OK : particle_vector_manager_.report(fail_, PSUM_ERR_NOT_FOUND, name);
        }
        int particle_vector_count(const char* name, size_t* count) { return particle_vector_manager_.count(fail_, name, count); }
        int particle_vector_load_mas(const char* name, const char* file) { return particle_vector_manager_.load_mas(fail_, name, file); }
        int particle_vector_save_mas(const char* name, const char* file) { return particle_vector_manager_.save_mas(fail_, name, file); }
        // the mas templates of this build's particles, in the two forms a file takes
        int particle_mas_template(int dim, const char* file) {
            if (dim < 1 || dim > 3) return fail_.report(PSUM_ERR_ARG, "dim is not 1, 2 or 3");
            return particle_vector_manager_.template_particle(fail_, dim, file);
        }
        int particle_vector_mas_template(int dim, const char* file) {
            if (dim < 1 || dim > 3) return fail_.report(PSUM_ERR_ARG, "dim is not 1, 2 or 3");
            return particle_vector_manager_.template_vector(fail_, dim, file);
        }

        // the one way particles enter a species: the vector its descriptor
        // names is inserted (species_manager::insert_into)
        int species_insert(const char* species, const psum_obj_particle_vector_desc* particles) {
            if (!species || !particles || !particles->name) return null_argument("species or particles or particles->name");
            return dispatch_particle_vector(*particles, [&](auto vector_dim, auto& v) {
                return species_manager_.dispatch_species(species, fail_, [&](auto species_dim, auto& grp) -> int {
                    if constexpr (decltype(species_dim)::value != decltype(vector_dim)::value) {
                        return particle_vector_manager_.report(fail_, PSUM_ERR_CONFLICT_TYPE, particles->name);
                    } else {
                        return species_manager_.insert_into(grp, v, nullptr);
                    }
                });
            });
        }
        // ---------- particle operations ----------

        // adds weight_charge of every particle onto the scalar field named
        // field_name (grid dim as the electric field, mapping/order per e_id)
        int deposit_step(const psum_opt_deposit_desc& d) {
            if (!d.species || !d.field) return null_argument("species or field");
            return dispatch_species_field(d.species, d.field, [&](auto dc, auto& grp, auto& f) -> int {
                constexpr int D = decltype(dc)::value;
                particle_operation_dispatch::constants<typename Universe::template particle<D>> k;
                const int need = push_constants(k, grp, d.species, 0.0, true, d.weight);
                if (need) return need;
                return particle_operation_dispatch::deposit_one<Universe, D>(mng_, d.species, grp, f, k, d.e_id);
            });
        }

        // free flight: the drift operator for every particle (no strategy)
        int drift_step(const psum_opt_drift_desc& d) {
            if (!d.species) return null_argument("species");
            return species_manager_.dispatch_species(d.species, fail_, [&](auto dc, auto& grp) -> int {
                constexpr int D = decltype(dc)::value;
                particle_operation_dispatch::constants<typename Universe::template particle<D>> k;
                const int need = push_constants(k, grp, d.species, 0.0, d.deposit_field != nullptr, d.deposit_weight);
                if (need) return need;
                return particle_operation_dispatch::drift_one<Universe, D>(mng_, d.species, grp, k, d.e_id, d.dt,
                                                                  d.deposit_field);
            });
        }

        int leapfrog_step(const psum_opt_leapfrog_desc& d) {
            if (!d.species || !d.e_field) return null_argument("species or e_field");
            return dispatch_species_field(d.species, d.e_field, [&](auto dc, auto& grp, auto& f) -> int {
                constexpr int Dim = decltype(dc)::value;
                particle_operation_dispatch::constants<typename Universe::template particle<Dim>> k;
                const int need = push_constants(k, grp, d.species, d.q_m,
                                                     d.deposit_field != nullptr, d.deposit_weight);
                if (need) return need;
                return particle_operation_dispatch::leapfrog_one<Universe, Dim>(mng_, d.species, grp, f, k,
                                                                                       d.e_id, d.dt, d.deposit_field);
            });
        }

        int boris_step(const psum_opt_boris_desc& d) {
            if (!d.species || !d.e_field || !d.b_field) return null_argument("species or e_field or b_field");
            // the E and B fields are looked up one after the other over the
            // window; the species dim fixes the particle type
            return dispatch_species_field(d.species, d.e_field, [&](auto dc, auto& grp, auto& ef) -> int {
                constexpr int Dim = decltype(dc)::value;
                particle_operation_dispatch::constants<typename Universe::template particle<Dim>> k;
                const int need = push_constants(k, grp, d.species, d.q_m,
                                                     d.deposit_field != nullptr, d.deposit_weight);
                if (need) return need;
                // a code of the field family when B is missing, the push's own otherwise
                return field_manager_.dispatch_field(d.b_field, fail_, [&](auto& bf) {
                    return particle_operation_dispatch::boris_one<Universe, Dim>(mng_, d.species, grp, ef, bf, k,
                                                                                        d.e_id, d.b_id, d.dt,
                                                                                        d.deposit_field);
                });
            });
        }

        // save a single object (one species / one field) into a named .mas
        // archive (replace mode)
        int species_save(const char* name, const char* path) {
            if (!name || !path) return null_argument("name or path");
            return species_manager_.dispatch_species(name, fail_, [&](auto dc, auto& grp) {
                return write_mas(fail_, path, [&] {
                    serialization::mas_file fp(path, serialization::mas_file::replaceMode);
                    save(fp, std::string(name), grp);
                });
            });
        }
        int field_save(const char* name, const char* path) {
            if (!name || !path) return null_argument("name or path");
            return field_manager_.dispatch_field(name, fail_, [&](auto& f) {
                return write_mas(fail_, path, [&] {
                    serialization::mas_file fp(path, serialization::mas_file::replaceMode);
                    save(fp, std::string(name), f);
                });
            });
        }
        int host_field_save(const char* name, const char* path) {
            if (!name || !path) return null_argument("name or path");
            return field_manager_.dispatch_host_field(name, fail_, [&](auto& f) {
                return write_mas(fail_, path, [&] {
                    serialization::mas_file fp(path, serialization::mas_file::replaceMode);
                    save(fp, std::string(name), f);
                });
            });
        }
        int leave_buffer_get(const char* name, psum_readback* out) {
            if (!out) return null_argument("out");
            return species_manager_.leave_buffer(fail_, name, &out->count, &out->dim, out->pos, out->vel);
        }

        // runtime introspection of the engine's universe
        int universe_info(psum_universe_info* info) {
            using P1 = typename Universe::template particle<1>;
            using PosV = std::remove_cvref_t<decltype(psum::tag::get<pt::position>(std::declval<P1&>()))>;
            using VelV = std::remove_cvref_t<decltype(psum::tag::get<pt::velocity>(std::declval<P1&>()))>;
            info->dim_mask = Universe::dim_mask;
            info->pos_scalar = std::is_same_v<typename PosV::Scalar, double> ? 0 : 1;
            info->vel_scalar = std::is_same_v<typename VelV::Scalar, double> ? 0 : 1;
            info->e_order = Universe::e_order;
            info->b_order = Universe::b_order;
            info->auto_wrap = Universe::auto_wrap ? 1 : 0;
            info->enable_float_fields = Universe::enable_float_fields ? 1 : 0;
            return 0;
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

        int field_add(const char* n, double v) { return field_operation_.add_field(fail_, n, v); }
        int field_add_field(const char* d, const char* s) { return field_operation_.add_field_from(fail_, d, s); }
        int host_field_add_field(const char* d, const char* s) { return field_operation_.host_add_field_from(fail_, d, s); }
        int host_field_add(const char* n, double v) { return field_operation_.host_add_field(fail_, n, v); }

        // batch append + deposit
        int particles_append_deposit(const char* name, size_t count, const double* pos, const double* vel, const char* field_name, int e_id, double weight, size_t* accepted) {
            if (!name || !field_name || (!pos && count) || (!vel && count)) return null_argument("name or field_name or pos or vel");
            if (accepted) *accepted = 0;          // nothing went in unless the port says otherwise
            const int refused = pos_vel_only(name);
            if (refused) return refused;
            return dispatch_species_field(name, field_name, [&](auto dc, auto& grp, auto& f) -> int {
                constexpr int D = decltype(dc)::value;
                particle_operation_dispatch::constants<typename Universe::template particle<D>> k;
                const int need = push_constants(k, grp, name, 0.0, true, weight);
                if (need) return need;
                return particle_operation_dispatch::inject_batch<Universe, D>(
                    mng_, name, grp, f, k, e_id, count, pos, vel, accepted);
            });
        }

    private:
        sycl::queue q_{sycl::default_selector()};
        serialization::object_manager mng_;
        failure fail_;                          // handed down to whatever fails in the call: its notes stay until taken, its code is one call's
        psum_status last_code_ = PSUM_OK;       // the code of the most recent call that failed; PSUM_OK once the notes are taken
        grid_manager<Universe> grid_manager_;          // declared before field_manager_: that one refers to it
        field_manager<Universe> field_manager_;
        field_operation<Universe> field_operation_;   // numerical work on fields
        species_manager<Universe> species_manager_;
        scalar_manager scalar_manager_;           // named int / double values
        particle_vector_manager<Universe> particle_vector_manager_;   // vector<P> objects: the form particles are inserted in
        poisson::slots poisson_slots_;

        // a save. The library reports a file it cannot write by an exception;
        // it stops here and becomes PSUM_ERR_IO, said with the file's name
        int write_mas(failure& f, const char* path, auto&& write) {
            try {
                write();
            } catch (const std::exception&) {
                return f.report(PSUM_ERR_IO, std::string("the file '") + path + "': the file cannot be written");
            }
            return 0;
        }
        // the constants a push or a deposit needs.
        // From the three channels: the call, or the species, or the particle
        template <typename Particle, typename Group>
        int push_constants(particle_operation_dispatch::constants<Particle>& k, const Group& grp,
                           const char* species_name, double q_m, bool deposit, double deposit_weight) {
            using namespace particle_operation_dispatch;
            if (!resolve_q_m(k, grp, q_m) || (deposit && !resolve_weight_charge(k, grp, deposit_weight))) {
                return species_manager_.report(fail_, PSUM_ERR_ARG, species_name);
            }
            return 0;
        }
        // fn(dim_constant, vector) on the particle vector a descriptor names,
        // once the descriptor has been judged against it
        template <typename F>
        int dispatch_particle_vector(const psum_obj_particle_vector_desc& d, F&& fn) {
            return particle_vector_manager_.dispatch(d.name, fail_, [&](auto dim, auto& v) -> int {
                psum_obj_particle_vector_desc real{};
                if (!particle_vector_manager_.desc_get(d.name, &real) || real.dim != d.dim) return PSUM_ERR_CONFLICT_TYPE;
                return fn(dim, v);
            });
        }

        int pos_vel_only(const char* species) {
            if constexpr (Universe::has_bindings) {
                return fail_.report(PSUM_ERR_UNSUPPORTED, std::string("species '") + species
                    + "': this build's particles carry more than position and velocity: they enter by a particle vector");
            }
            return 0;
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
        int dispatch_species_field(const char* species_name, const char* field_name, F&& fn) {
            return species_manager_.dispatch_species(species_name, fail_, [&](auto dc, auto& grp) {
                return field_manager_.dispatch_field(field_name, fail_, [&](auto& f) {
                    return fn(dc, grp, f);
                });
            });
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
