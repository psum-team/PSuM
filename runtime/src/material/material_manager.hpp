#ifndef PSUM_RUNTIME_MATERIAL_MANAGER_HPP
#define PSUM_RUNTIME_MATERIAL_MANAGER_HPP

#include <cmath>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include "psum_runtime/psum_runtime_api.h"
#include "engine/failure.hpp"
#include "engine/universe.hpp"
#include "managers/scalar_manager.hpp"
#include "managers/species_manager.hpp"
#include "material/material_set.hpp"
#include "material/stl_load.hpp"

namespace psum_runtime {

namespace material {

    using claim_fn = std::function<int(failure&, const std::vector<std::string>&)>;

    // insert the scalars in materials settings
    inline int claim_named(failure& f, const std::vector<psum_opt_material_desc>& materials, scalar_manager& scalars, const claim_fn& claim) {
        std::vector<std::string> voltage_names, wall_names;   // per material: the double behind it, or none
        std::vector<std::string> names;
        for (const psum_opt_material_desc& m : materials) {
            const char* voltage = m.kind == PSUM_MATERIAL_DOWNSTREAM ? m.voltage_threshold_name : nullptr;
            const char* wall = m.diffuse_policy == PSUM_DIFFUSE_WALL_TEMPERATURE ? m.wall_temperature_name : nullptr;
            voltage_names.push_back(voltage ? voltage : "");
            wall_names.push_back(wall ? wall : "");
            if (voltage) names.push_back(voltage);
            if (wall) names.push_back(wall);
        }
        if (names.empty()) return PSUM_OK;
        const int r = claim(f, names);
        if (r) return r;
        for (size_t k = 0; k < materials.size(); k++) {
            if (!voltage_names[k].empty() && !std::isnan(materials[k].voltage_threshold)) {
                const int s = scalars.set(f, voltage_names[k].c_str(), materials[k].voltage_threshold);
                if (s) return s;
            }
            if (!wall_names[k].empty() && !std::isnan(materials[k].wall_temperature)) {
                const int s = scalars.set(f, wall_names[k].c_str(), materials[k].wall_temperature);
                if (s) return s;
            }
        }
        return PSUM_OK;
    }

    inline auto named_now(const scalar_manager& scalars) {
        return [&scalars](const char* name, double& value) {
            failure scratch{};
            return scalars.get(scratch, name, value) == 0;
        };
    }

    template <typename Universe>
    class population_registry {
    public:
        struct registered_species {
            std::string name;
            int population;
            int dim;
            psum_obj_species_desc desc;
        };

        // registers the species, each with the population it is pushed as. They are given as they were
        // registered with the engine, and have to agree with that; what was registered here before stays
        int register_species(failure& f, const psum_obj_species_desc* descriptors, const int* populations, int count,
                                const species_manager<Universe>& manager) {
            if (!descriptors || !populations || count < 1) return f.report(PSUM_ERR_ARG, "species and populations: count entries, at least one");
            for (int i = 0; i < count; i++) {
                const int r = populations[i];
                const psum_obj_species_desc& given = descriptors[i];
                const char* const name = given.name;
                if (!name) return f.report(PSUM_ERR_ARG, "species: a name");
                if (r < 0 || r >= PSUM_N_POPULATION) return f.report(PSUM_ERR_ARG, "population: a PSUM_POPULATION_* value");
                if (registered(name)) return f.report(PSUM_ERR_ARG, std::string("the species '") + name + "' is registered twice");
                // the electrons and the atoms are one species; the ions may be several
                if (r != PSUM_POPULATION_ION)
                    if (const registered_species* other = registered(r, 0))
                        return f.report(PSUM_ERR_ARG, std::string("the species '") + name + "' as " + population_name[r] + ": the "
                                        + population_name[r] + "s are one species, and '" + other->name + "' is registered as it");
                // the species as the engine has it, found again by name; what is given here has to agree with it
                psum_obj_species_desc s{};
                if (!manager.desc_get(name, &s)) return f.report(PSUM_ERR_NOT_FOUND, std::string("no such object in species about ") + name);
                using Protocol = desc_family_protocol<psum_obj_species_desc, species_family<Universe>>;
                const equality verdict = Protocol::equal(s, given);
                if (verdict != equality::same)
                    return f.report(verdict == equality::type_diff ? PSUM_ERR_CONFLICT_TYPE : PSUM_ERR_CONFLICT_VALUE,
                                    std::string("the species '") + name + "' as given here differs from the one registered: give it as it was registered");
                if (s.dim != 2 && s.dim != 3)
                    return f.report(PSUM_ERR_UNSUPPORTED, std::string("the species '") + name + "' as " + population_name[r] + ": a material set takes 2d and 3d species");
                const bool m = s.has_global_mass || (s.dim == 2 ? owns_mass<2>() : owns_mass<3>());
                const bool w = s.has_global_weight || (s.dim == 2 ? owns_weight<2>() : owns_weight<3>());
                const bool q = s.has_global_charge || (s.dim == 2 ? owns_charge<2>() : owns_charge<3>());
                if (!m) return f.report(PSUM_ERR_ARG, std::string("the species '") + name + "' as " + population_name[r] + ": no mass (bind one to the particles or give the species a global one)");
                if (!w) return f.report(PSUM_ERR_ARG, std::string("the species '") + name + "' as " + population_name[r] + ": no weight (bind one to the particles or give the species a global one)");
                if (r != PSUM_POPULATION_ATOM && !q) return f.report(PSUM_ERR_ARG, std::string("the species '") + name + "' as " + population_name[r] + ": no charge (bind one to the particles or give the species a global one)");
                species_.push_back(registered_species{name, r, s.dim, s});
            }
            return PSUM_OK;
        }

        // how a species was registered, else null
        const registered_species* registered(const char* name) const {
            if (!name) return nullptr;
            for (const registered_species& s : species_) if (s.name == name) return &s;
            return nullptr;
        }
        // the species of a population in a particle dimension, else null (dim 0: whichever)
        const registered_species* registered(int population, int dim) const {
            for (const registered_species& s : species_)
                if (s.population == population && (dim == 0 || s.dim == dim)) return &s;
            return nullptr;
        }

    private:
        static constexpr const char* population_name[3] = {"electron", "ion", "atom"};
        template <int Dim> static constexpr bool owns_mass() { return Universe::template particle<Dim>::template contains<psum::tag::property::mass>(); }
        template <int Dim> static constexpr bool owns_charge() { return Universe::template particle<Dim>::template contains<psum::tag::property::charge>(); }
        template <int Dim> static constexpr bool owns_weight() { return Universe::template particle<Dim>::template contains<psum::tag::property::weight>(); }

        std::vector<registered_species> species_;
    };

    template <typename Universe>
    class material_set {
    public:
        template <int Dim>
        using set_t = multi_material_set<typename Universe::template particle<Dim>, psum::particle_container::pos_x_nan_is_invalid>;
        template <int Dim>
        using router_t = psum::particle_boundary::boundary_router<set_t<Dim>, typename Universe::template particle<Dim>>;

        bool built() const { return built_; }

        template <int Dim> router_t<Dim>& router() { if constexpr (Dim == 2) return *router2_; else return *router3_; }
        template <int Dim> set_t<Dim>& set() { return this->template router<Dim>().get_material_set(); }

        // the surfaces and the materials on them, and the named doubles behind their parameters
        int init(failure& f, const psum_opt_material_set_desc& d, scalar_manager& scalars, const sycl::queue& q, const claim_fn& claim) {
            if (built_) return f.report(PSUM_ERR_EXISTS, "the engine has a material set already: one per engine");
            const std::optional<stl_with_id> stl = make_stl_with_id(f, d);
            if (!stl) return f.code;
            materials_ = stl->materials;
            const int c = claim_named(f, materials_, scalars, claim);
            if (c) return c;
            const int b = build(q, *stl);
            if (b) return f.report(PSUM_ERR_BACKEND, "the surfaces could not be given to the router");
            update_set<2>(scalars);   // a NaN parameter is its double's value, as the double stands
            update_set<3>(scalars);
            return PSUM_OK;
        }

        // the species pushed as populations of the boundaries: each with the population it is pushed as
        int register_populations(failure& f, const psum_obj_species_desc* species, const int* populations, int count, const species_manager<Universe>& manager) {
            return populations_.register_species(f, species, populations, count, manager);
        }

        int collected(int material, int population, psum_material_collected* out, failure& f) {
            if (!built_) return f.report(PSUM_ERR_NOT_FOUND, "the engine has no material set");
            if (material < 0 || size_t(material) >= materials_.size()) return f.report(PSUM_ERR_NOT_FOUND, "no material of this number");
            if (population < -1 || population >= PSUM_N_POPULATION) return f.report(PSUM_ERR_ARG, "population: a PSUM_POPULATION_* value, or -1 for every one");
            accumulator_ext::entry sum{};
            for (int r = 0; r < PSUM_N_POPULATION; r++) {
                if (population >= 0 && r != population) continue;
                const accumulator_ext::entry t2 = set<2>().collected(material, r), t3 = set<3>().collected(material, r);
                sum.count += t2.count + t3.count;
                sum.charge += t2.charge + t3.charge;
                sum.mass += t2.mass + t3.mass;
                for (int c = 0; c < 3; c++) sum.momentum[c] += t2.momentum[c] + t3.momentum[c];
                sum.energy += t2.energy + t3.energy;
            }
            *out = psum_material_collected{sum.count, sum.charge, sum.mass, {sum.momentum[0], sum.momentum[1], sum.momentum[2]}, sum.energy};
            return PSUM_OK;
        }

        int reset_collected(int material, int population, failure& f) {
            if (!built_) return f.report(PSUM_ERR_NOT_FOUND, "the engine has no material set");
            if (material < 0 || size_t(material) >= materials_.size()) return f.report(PSUM_ERR_NOT_FOUND, "no material of this number");
            if (population < -1 || population >= PSUM_N_POPULATION) return f.report(PSUM_ERR_ARG, "population: a PSUM_POPULATION_* value, or -1 for every one");
            for (int r = 0; r < PSUM_N_POPULATION; r++) {
                if (population >= 0 && r != population) continue;
                set<2>().reset_collected(material, r);
                set<3>().reset_collected(material, r);
            }
            return PSUM_OK;
        }

        bool before_push(const char* species, size_t count, const scalar_manager& scalars) {
            const typename population_registry<Universe>::registered_species* s = populations_.registered(species);
            if (!s || !built_) return false;
            if (s->dim == 2) prepare<2>(*s, count, scalars);
            else prepare<3>(*s, count, scalars);
            return true;
        }

        template <int Dim, typename Take>
        void after_push(const char* species, Take&& take) {
            const typename population_registry<Universe>::registered_species* s = populations_.registered(species);
            if (!s || !built_ || s->dim != Dim || s->population != PSUM_POPULATION_ION) return;
            auto& atoms = set<Dim>().neutral_buffer();
            if (atoms.size()) take(atoms);
            atoms.clear();
        }
        
        const char* atom_species(int dim) const {
            const typename population_registry<Universe>::registered_species* atom = populations_.registered(PSUM_POPULATION_ATOM, dim);
            return atom ? atom->name.c_str() : nullptr;
        }

    private:
        using registered_species = typename population_registry<Universe>::registered_species;

        template <int Dim>
        void prepare(const registered_species& s, size_t count, const scalar_manager& scalars) {
            set_t<Dim>& set = this->template set<Dim>();
            set.set_with_species(s.population, s.desc);
            const registered_species* atom = populations_.registered(PSUM_POPULATION_ATOM, Dim);
            const bool recombine = s.population == PSUM_POPULATION_ION && atom;
            if (recombine) set.atom_weight(atom->desc.has_global_weight ? atom->desc.global_weight : 1.0);
            set.make_atoms(recombine); // an ion recombines into atoms where the atom species is available.
            set.neutral_buffer_reserve(count);
            set.update(named_now(scalars));
        }
        template <int Dim>
        void update_set(const scalar_manager& scalars) {
            set<Dim>().update(named_now(scalars));
        }

        // two routers, one per particle dimension, over one box
        int build(const sycl::queue& q, const stl_with_id& stl) {
            const trigger_box box = box_and_cells(stl);
            router2_ = std::make_unique<router_t<2>>(q);
            router3_ = std::make_unique<router_t<3>>(q);
            const int r2 = fill<2>(q, stl.triangles, box);
            if (r2) return r2;
            const int r3 = fill<3>(q, stl.triangles, box);
            if (r3) return r3;
            built_ = true;
            return PSUM_OK;
        }
        template <int Dim>
        int fill(const sycl::queue& q, const std::vector<psum::particle_boundary::triangle_with_id<int>>& triangles, const trigger_box& box) {
            router_t<Dim>& rt = this->template router<Dim>();
            set_t<Dim>& s = rt.get_material_set();
            s.init(q);
            for (size_t k = 0; k < materials_.size(); k++)          // a material's number is its index
                if (s.add_material(to_data<Dim>(materials_[k], q)) != int(k)) return PSUM_ERR_BACKEND;
            try {
                rt.get_trigger().set(triangles, box.lo[0], box.lo[1], box.lo[2], box.hi[0], box.hi[1], box.hi[2], box.cells[0], box.cells[1], box.cells[2]);
                rt.get_trigger().set_restrict();
            } catch (const std::exception&) {
                return PSUM_ERR_BACKEND;
            }
            return PSUM_OK;
        }
        // the descriptor as the set takes it: the content of its kind, built on the queue
        template <int Dim>
        static typename set_t<Dim>::data_t to_data(const psum_opt_material_desc& m, const sycl::queue& q) {
            using Particle = typename Universe::template particle<Dim>;
            const char* wall = m.diffuse_policy == PSUM_DIFFUSE_WALL_TEMPERATURE ? m.wall_temperature_name : nullptr;
            switch (m.kind) {
                case PSUM_MATERIAL_CONDUCTOR:        return make_conductor<Particle>(q, m.diffuse_policy, m.wall_temperature, wall);
                case PSUM_MATERIAL_DIELECTRIC:       return make_dielectric<Particle>(q, m.diffuse_policy, m.wall_temperature, wall);
                case PSUM_MATERIAL_DOWNSTREAM:       return make_downstream<Particle>(q, m.voltage_threshold, m.voltage_threshold_name);
                case PSUM_MATERIAL_COUNT:            return make_count<Particle>(q);
                default:                             return make_transparent_count<Particle>(q);
            }
        }

        bool built_ = false;
        std::vector<psum_opt_material_desc> materials_;
        population_registry<Universe> populations_;
        std::unique_ptr<router_t<2>> router2_;
        std::unique_ptr<router_t<3>> router3_;
    };

}

}

#endif
