#ifndef PSUM_RUNTIME_SPECIES_MANAGER_HPP
#define PSUM_RUNTIME_SPECIES_MANAGER_HPP

#include <psum/psum.hpp>
#include "engine/family_manager.hpp"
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

        // the leave buffers: one device_vector per ENABLED dim, a family of
        // their own, keyed "<species>_leave_buffer"
        template <int D>
        using leave_list = std::conditional_t<Universe::has_dim(D),
            type_list<keyed_type<D, psum::particle_container::device_vector<particle_t<D>>>>, type_list<>>;
        using leave_types = typename type_list_cat<
            typename type_list_cat<leave_list<1>, leave_list<2>>::type, leave_list<3>>::type;

        species_manager(serialization::object_manager& mng)
            : species_(mng, "species"), leave_(mng, "species") {}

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

        status append(failure& f, const char* name, const double* pos, const double* vel) {
            if (!name || !pos || !vel) return report(f, PSUM_ERR_ARG, "name, pos or vel");
            return dispatch_species(name, f, [&](auto, auto& grp) { return append_one(grp, pos, vel); });
        }

        // batch append: pos/vel each hold dim*count doubles
        status append_n(failure& f, const char* name, size_t count, const double* pos, const double* vel) {
            if (!name || (!pos && count) || (!vel && count)) return report(f, PSUM_ERR_ARG, "name, or pos or vel against count");
            return dispatch_species(name, f, [&](auto dim_constant, auto& grp) {
                constexpr int Dim = decltype(dim_constant)::value;
                std::vector<particle_t<Dim>> ps(count);
                for (size_t k = 0; k < count; k++)
                    for (int i = 0; i < Dim; i++) {
                        psum::tag::get<pt::position>(ps[k])[i] = pos[k * Dim + i];
                        psum::tag::get<pt::velocity>(ps[k])[i] = vel[k * Dim + i];
                    }
                grp.insert(ps);
                return PSUM_OK;
            });
        }

        template <typename Group, typename Vector>
        static status insert_into(Group& grp, const Vector& particles, size_t* inserted) {
            const size_t before = grp.size();
            grp.insert(particles);
            if (inserted) *inserted = grp.size() - before;
            return PSUM_OK;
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

        // bulk read-back: pos/vel each hold dim*valid_count doubles (see size)
        status get_all_pv(failure& f, const char* name, double* pos, double* vel) {
            if (!name || !pos || !vel) return report(f, PSUM_ERR_ARG, "name, pos or vel");
            return dispatch_species(name, f, [&](auto, auto& grp) { return get_all_one(grp, pos, vel); });
        }

        // export the leave buffer of a species: the particles recorded (pre-invalidation copies) by the most recent gated kernel
        // The buffers are a family of their own (one device_vector per dim) keyed "<species>_leave_buffer".
        status leave_buffer(failure& f, const char* name, size_t* count, int* dim, double* pos, double* vel) {
            if (!name || !count || !dim) return report(f, PSUM_ERR_ARG, "name, count or dim");
            const std::string ln = std::string(name) + "_leave_buffer";
            status r = PSUM_OK;
            const bool found = leave_.find(ln.c_str(), [&](auto& lv, auto entry) {
                // the entry found carries its dim as the key
                constexpr int D = decltype(entry)::type::key;
                if (lv.overflowed()) {
                    // capacity exceeded: entries were dropped — report the
                    // loss as an error instead of handing back truncated data
                    *count = lv.capacity();
                    *dim = D;
                    r = PSUM_ERR_OVERFLOW;
                    return;
                }
                *count = lv.size();
                *dim = D;
                if (pos && vel) {
                    auto host = lv.to_host();
                    for (size_t k = 0; k < host.size(); k++) {
                        for (int i = 0; i < D; i++) {
                            pos[k * D + i] = psum::tag::get<pt::position>(host[k])[i];
                            vel[k * D + i] = psum::tag::get<pt::velocity>(host[k])[i];
                        }
                    }
                }
            });
            if (!found) return leave_.report(f, PSUM_ERR_NOT_FOUND, name);   // no leave buffer yet
            return leave_.report(f, r, name);   // an overflowed buffer is said here, about the species
        }

        // reads the index-th VALID particle (skips lazily deleted slots)
        status get(failure& f, const char* name, size_t index, double* pos, double* vel) {
            if (!name || !pos || !vel) return report(f, PSUM_ERR_ARG, "name, pos or vel");
            return dispatch_species(name, f, [&](auto, auto& grp) { return get_one(grp, index, pos, vel, f); });
        }

    private:
        family_manager<family> species_;
        family_manager<leave_types> leave_;

        template <int Dim>
        status append_one(species_t<Dim>& grp, const double* pos, const double* vel) {
            particle_t<Dim> p{};
            for (int i = 0; i < Dim; i++) {
                psum::tag::get<pt::position>(p)[i] = pos[i];
                psum::tag::get<pt::velocity>(p)[i] = vel[i];
            }
            std::vector<particle_t<Dim>> dv({p});
            grp.insert(dv);
            return PSUM_OK;
        }

        template <int Dim>
        status get_one(species_t<Dim>& grp, size_t index, double* pos, double* vel, failure& f) {
            auto host = grp.get_content().to_host();
            size_t valid_seen = 0;
            for (auto& p : host) {
                if (!species_t<Dim>::validator::is_valid(p)) continue;
                if (valid_seen++ == index) {
                    for (int i = 0; i < Dim; i++) {
                        pos[i] = psum::tag::get<pt::position>(p)[i];
                        vel[i] = psum::tag::get<pt::velocity>(p)[i];
                    }
                    return PSUM_OK;
                }
            }
            return report(f, PSUM_ERR_ARG, ("index " + std::to_string(index) + " beyond the valid count").c_str());
        }

        template <int Dim>
        status get_all_one(species_t<Dim>& grp, double* pos, double* vel) {
            auto host = grp.get_content().to_host();
            size_t k = 0;
            for (auto& p : host) {
                if (!species_t<Dim>::validator::is_valid(p)) continue;
                for (int i = 0; i < Dim; i++) {
                    pos[k * Dim + i] = psum::tag::get<pt::position>(p)[i];
                    vel[k * Dim + i] = psum::tag::get<pt::velocity>(p)[i];
                }
                k++;
            }
            return PSUM_OK;
        }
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
