#ifndef PSUM_RUNTIME_SPECIES_MANAGER_HPP
#define PSUM_RUNTIME_SPECIES_MANAGER_HPP

#include <psum/psum.hpp>
#include "engine/family_manager.hpp"
#include "managers/particle_vector_manager.hpp"
#include "engine/families.hpp"
#include "managers/species.hpp"
#include "psum_runtime/desc/species_desc.hpp"
#include <vector>
#include <memory>
#include <cstring>
#include <unordered_map>
#include <optional>
#include <string>

namespace psum_runtime {

    using namespace psum::prelude;
    namespace pt = psum::property;   // this header stands on its own

    // species_manager is parameterized by the universe
    // the particle type (position/velocity scalars and bindings) comes from it.
    template <typename Universe>
    class species_manager {
    public:
        using status = psum_status;

        // the species family: one species<Universe, Dim> per enabled dim.
        // Every query / access / create below goes through it.
        template <int Dim>
        using particle_t = typename Universe::template particle<Dim>;
        template <int Dim>
        using species_t = species<Universe, Dim>;
        using family = species_family<Universe>;

        species_manager(serialization::object_manager& mng, particle_vector_manager<Universe>& vectors)
            : species_(mng, "species"), vectors_(vectors) {}

        status report(failure& f, int code, const char* name) const { return species_.report(f, code, name); }
        
        // ---------------- query / access ----------------

        bool exists(const char* name) const { return species_.exists(name); }

        // ---------------- descriptor interface ----------------

        bool desc_get(const char* name, psum_obj_species_desc* out) const { return species_.desc_get(name, out); }
        status check(const psum_obj_species_desc& d) const { return species_.check(d); }
        status create(failure& f, psum_obj_species_desc* d) const { return species_.create(f, d); }

        template <typename F>
        status dispatch_species(const char* name, failure& f, F&& fn) {
            return species_.dispatch(name, f, [&](auto& grp) {
                using G = std::remove_cvref_t<decltype(grp)>;
                return fn(std::integral_constant<int, G::dim_value>{}, grp);
            });
        }

        // appends particles from a psum_particles_import directly into the species
        status import_particles(failure& f, const char* name, const psum_particles_import& in) {
            if (!name) return report(f, PSUM_ERR_ARG, "name");
            return dispatch_species(name, f, [&](auto dim_constant, auto& grp) {
                if (in.count == 0) return PSUM_OK;
                constexpr int Dim = decltype(dim_constant)::value;
                grp.insert(build_particles<particle_t<Dim>>(in));
                return PSUM_OK;
            });
        }

        template <typename Group, typename Vector>
        static status insert_into(Group& grp, const Vector& particles) {
            grp.insert(particles);
            return PSUM_OK;
        }

        // the particles of the named particle vector join the species
        status insert(failure& f, const char* species_name, const char* vector_name, size_t* accepted = nullptr) {
            return vectors_.dispatch(vector_name, f, [&](auto vdim, auto& v) -> int {
                return dispatch_species(species_name, f, [&](auto sdim, auto& grp) -> int {
                    // the dimensions agree (judged by the caller)
                    if constexpr (decltype(sdim)::value != decltype(vdim)::value) return PSUM_ERR_CONFLICT_TYPE;
                    else {
                        const size_t n = v.size();
                        if (n > 0) insert_into(grp, v);
                        if (accepted) *accepted = n;
                        return PSUM_OK;
                    }
                });
            });
        }

        // size() is the VALID count
        status count(failure& f, const char* name, size_t* count_out) {
            if (!name || !count_out) return report(f, PSUM_ERR_ARG, "name or count_out");
            return dispatch_species(name, f, [&](auto, auto& grp) { *count_out = grp.size(); return PSUM_OK; });
        }

        status size(failure& f, const char* name, size_t* count_out, int* dim) {
            if (!name || !count_out || !dim) return report(f, PSUM_ERR_ARG, "name, count_out or dim");
            return dispatch_species(name, f, [&](auto dim_constant, auto& grp) {
                *count_out = grp.size();
                *dim = decltype(dim_constant)::value;
                return PSUM_OK;
            });
        }

        status compress(failure& f, const char* name) {
            if (!name) return report(f, PSUM_ERR_ARG, "name");
            return dispatch_species(name, f, [&](auto, auto& grp) { grp.compress(); return PSUM_OK; });
        }

        // the species into the file, under its own name
        status save_mas(failure& f, const psum_obj_species_desc* d, const char* path) {
            return dispatch_species(d->name, f, [&](auto, auto& grp) -> int {
                try {
                    serialization::mas_file fp(path, serialization::mas_file::replaceMode);
                    save(fp, d->name, grp);
                    return PSUM_OK;
                } catch (const std::exception&) {
                    return int(f.report(PSUM_ERR_IO, std::string("the file '") + path + "': the file cannot be written"));
                }
            });
        }
        status load_mas(failure& f, const psum_obj_species_desc* d, const char* path) {
            return dispatch_species(d->name, f, [&](auto, auto& grp) -> int {
                bool replacing = false;
                try {
                    serialization::mas_file fp(path, serialization::mas_file::quickMode);   // a missing file is refused here
                    replacing = true;   // the file is open: a failure from here on may leave it damaged
                    load(fp, d->name, grp);
                } catch (const std::exception&) {
                    const std::string unreadable = std::string("the file '") + path + "': the file cannot be read";
                    return int(f.report(PSUM_ERR_IO, unreadable + (replacing ? std::string("; the data of the species '") + d->name + "' may be damaged" : "")));
                }
                using Protocol = desc_family_protocol<psum_obj_species_desc, species_family<Universe>>;
                psum_obj_species_desc real{};
                Protocol::extract(grp, real);
                const equality verdict = Protocol::equal(real, *d);
                if (verdict != equality::same) return verdict == equality::type_diff ? PSUM_ERR_CONFLICT_TYPE : PSUM_ERR_CONFLICT_VALUE;
                return PSUM_OK;
            });
        }
        // the species' valid particles into `out`, array by array (see psum_particles_export); all arrays NULL: count and dim
        status export_all(failure& f, const char* name, psum_particles_export* out) {
            return dispatch_species(name, f, [&](auto dim_constant, auto& grp) {
                using Group = std::remove_cvref_t<decltype(grp)>;
                using Particle = typename Group::value_type;
                if (!(out->pos || out->vel || out->mass || out->charge || out->weight || out->random_seed)) {
                    out->count = grp.size();
                    out->dim = decltype(dim_constant)::value;
                    return PSUM_OK;
                }
                return vectors_.export_vector(grp.get_content(), out, [](const Particle& p) { return Group::validator::is_valid(p); });
            });
        }
        // export the leave buffer of a species: the particles recorded (pre-invalidation copies) by the most recent gated kernel
        // A buffer is a device_vector<P> in the object manager, keyed "<species>_leave_buffer", read through the particle-vector family
        status leave_buffer(failure& f, const char* species_name, psum_particles_export* out) {
            failure why;
            const int r = vectors_.export_all(why, (std::string(species_name) + "_leave_buffer").c_str(), out);
            if (r) return report(f, r, species_name);
            return PSUM_OK;
        }

    private:
        family_manager<family> species_;
        particle_vector_manager<Universe>& vectors_;   // the form particles come and go in

    };

    // species  <->  the species<Universe, Dim> family
    template <typename Universe>
    struct desc_family_protocol<psum_obj_species_desc, species_family<Universe>> {
        using protocol = void;

        // the descriptor's TYPE invariant (dim) IS the family key
        static constexpr int key(const psum_obj_species_desc& d) { return d.dim; }

        template <typename Obj>
        static void extract(const Obj& s, psum_obj_species_desc& d) {
            d.dim = Obj::dim_value;
            d.has_global_mass = s.global_mass.has_value();
            d.global_mass = s.global_mass.value_or(0.0);
            d.has_global_charge = s.global_charge.has_value();
            d.global_charge = s.global_charge.value_or(0.0);
            d.has_global_weight = s.global_weight.has_value();
            d.global_weight = s.global_weight.value_or(0.0);
        }

        static equality equal(const psum_obj_species_desc& real, const psum_obj_species_desc& d) {
            if (real.dim != d.dim) return equality::type_diff;
            if (real.has_global_mass != d.has_global_mass || real.has_global_charge != d.has_global_charge
                || real.has_global_weight != d.has_global_weight
                || (d.has_global_mass && real.global_mass != d.global_mass)
                || (d.has_global_charge && real.global_charge != d.global_charge)
                || (d.has_global_weight && real.global_weight != d.global_weight))
                return equality::value_diff;
            return equality::same;
        }

        template <typename Obj>
        static void build(const psum_obj_species_desc& d, Obj& box) {
            if (d.has_global_mass) box.global_mass = d.global_mass;
            if (d.has_global_charge) box.global_charge = d.global_charge;
            if (d.has_global_weight) box.global_weight = d.global_weight;
        }
    };

} // namespace psum_runtime

#endif
