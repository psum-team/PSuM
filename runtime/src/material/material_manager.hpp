#ifndef PSUM_RUNTIME_MATERIAL_MANAGER_HPP
#define PSUM_RUNTIME_MATERIAL_MANAGER_HPP

#include <algorithm>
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
#include "managers/field_manager.hpp"
#include "managers/particle_vector_manager.hpp"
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

    template <typename Universe>
    auto named_now(const scalar_manager& scalars, field_manager<Universe>& fields) {
        return [&scalars, &fields](const char* name, auto& value) {
            using value_t = std::remove_cvref_t<decltype(value)>;
            failure scratch{};
            if constexpr (std::is_same_v<value_t, double>)
                return scalars.get(scratch, name, value) == 0;
            else {
                using field_ = std::remove_pointer_t<value_t>;
                using field_t = psum::field::device_field<field_::Dimension, field_::Location, typename field_::Scalar, field_::QuantitySize>;
                const int r = fields.dispatch_field(name, scratch, [&](auto& field) -> int {
                    using found_t = std::remove_cvref_t<decltype(field)>;
                    if constexpr (!std::is_same_v<found_t, field_t>) return PSUM_ERR_NOT_FOUND;   // a field of another kind
                    else {
                        value = &field;
                        return PSUM_OK;
                    }
                });
                return r == PSUM_OK;
            }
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
            std::vector<registered_species> batch;   // kept apart until all are looked at: a refusal registers none of them
            for (int i = 0; i < count; i++) {
                const int r = populations[i];
                const psum_obj_species_desc& given = descriptors[i];
                const char* const name = given.name;
                if (!name) return f.report(PSUM_ERR_ARG, "species: a name");
                if (r < 0 || r >= PSUM_N_POPULATION) return f.report(PSUM_ERR_ARG, "population: a PSUM_POPULATION_* value");
                if (registered(name)) return f.report(PSUM_ERR_ARG, std::string("the species '") + name + "' is registered twice");
                for (const registered_species& b : batch)
                    if (b.name == name) return f.report(PSUM_ERR_ARG, std::string("the species '") + name + "' is registered twice");
                // the electrons and the atoms are one species; the ions may be several
                if (r != PSUM_POPULATION_ION)
                    if (const registered_species* other = registered(r, 0))
                        return f.report(PSUM_ERR_ARG, std::string("the species '") + name + "' as " + population_name[r] + ": the "
                                        + population_name[r] + "s are one species, and '" + other->name + "' is registered as it");
                if (r != PSUM_POPULATION_ION)
                    for (const registered_species& b : batch)
                        if (b.population == r)
                            return f.report(PSUM_ERR_ARG, std::string("the species '") + name + "' as " + population_name[r] + ": the "
                                            + population_name[r] + "s are one species, and '" + b.name + "' is registered as it");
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
                // one dimension for them all: the boundary is the one of it. Of a call, the first of them says it
                if (const int all = dim() ? dim() : (batch.empty() ? 0 : batch.front().dim); all && s.dim != all)
                    return f.report(PSUM_ERR_ARG, std::string("the species '") + name + "' is " + std::to_string(s.dim)
                                    + "d: the populations of a particle boundary are of one dimension, " + std::to_string(all) + "d here");
                const bool m = s.has_global_mass || (s.dim == 2 ? owns_mass<2>() : owns_mass<3>());
                const bool w = s.has_global_weight || (s.dim == 2 ? owns_weight<2>() : owns_weight<3>());
                const bool q = s.has_global_charge || (s.dim == 2 ? owns_charge<2>() : owns_charge<3>());
                if (!m) return f.report(PSUM_ERR_ARG, std::string("the species '") + name + "' as " + population_name[r] + ": no mass (bind one to the particles or give the species a global one)");
                if (!w) return f.report(PSUM_ERR_ARG, std::string("the species '") + name + "' as " + population_name[r] + ": no weight (bind one to the particles or give the species a global one)");
                if (r != PSUM_POPULATION_ATOM && !q) return f.report(PSUM_ERR_ARG, std::string("the species '") + name + "' as " + population_name[r] + ": no charge (bind one to the particles or give the species a global one)");
                batch.push_back(registered_species{name, r, s.dim, s});
            }
            species_.insert(species_.end(), batch.begin(), batch.end());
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
        
        int dim() const { return species_.empty() ? 0 : species_.front().dim; }

    private:
        static constexpr const char* population_name[3] = {"electron", "ion", "atom"};
        template <int Dim> static constexpr bool owns_mass() { return Universe::template particle<Dim>::template contains<psum::tag::property::mass>(); }
        template <int Dim> static constexpr bool owns_charge() { return Universe::template particle<Dim>::template contains<psum::tag::property::charge>(); }
        template <int Dim> static constexpr bool owns_weight() { return Universe::template particle<Dim>::template contains<psum::tag::property::weight>(); }

        std::vector<registered_species> species_;
    };

    template <typename Universe>
    class material_manager {
    public:
        template <int Dim>
        using set_t = material_set<typename Universe::template particle<Dim>, psum::particle_container::pos_x_nan_is_invalid, Universe::e_order>;
        using field2d_t = psum::field::device_field<2, psum::field::var_loc::nodeCentered, double, 1>;
        using field3d_t = psum::field::device_field<3, psum::field::var_loc::nodeCentered, double, 1>;
        template <int Dim>
        using router_t = psum::particle_boundary::boundary_router<set_t<Dim>, typename Universe::template particle<Dim>>;

        bool built() const { return built_; }
        int dim() const { return populations_.dim(); }
        bool has_records() const {
            for (const std::string& n : record_names_) if (!n.empty()) return true;
            return false;
        }

        template <int Dim> router_t<Dim>& router() { if constexpr (Dim == 2) return *router2_; else return *router3_; }
        template <int Dim> set_t<Dim>& set() { return this->template router<Dim>().get_material_set(); }

        // the surfaces and the materials on them, and the named doubles behind their parameters
        int init(failure& f, const psum_opt_particle_boundary_set_desc& d, scalar_manager& scalars, field_manager<Universe>& fields,
                 particle_vector_manager<Universe>& vectors, const sycl::queue& q, const claim_fn& claim) {
            if (built_) return f.report(PSUM_ERR_EXISTS, "the engine has a material set already: one per engine");
            if (!populations_.dim()) return f.report(PSUM_ERR_ARG, "the populations come first: psum_engine_population_register, once, before the particle boundary is made");
            const std::optional<stl_with_id> stl = make_stl_with_id(f, d);
            if (!stl) return f.code;
            materials_ = stl->materials;
            const int n = name_records(f);   // the records' vectors, and the fields the dielectrics lay charge on
            if (n) return n;
            const int w = check_charge_fields(f, fields);
            if (w) return w;
            const int v = make_record_vectors(f, vectors);
            if (v) return v;
            const int c = claim_named(f, materials_, scalars, claim);
            if (c) return c;
            const int b = build(q, *stl);
            if (b) return f.report(PSUM_ERR_EXCEPTION, "the surfaces could not be given to the router");
            update_set<2>(scalars, fields);   // a NaN parameter is its double's value, as the double stands
            update_set<3>(scalars, fields);
            return PSUM_OK;
        }

        // the species pushed as populations of the boundaries: each with the population it is pushed as
        int register_populations(failure& f, const psum_obj_species_desc* species, const int* populations, int count, const species_manager<Universe>& manager) {
            if (populations_.dim()) return f.report(PSUM_ERR_EXISTS, "the engine has its populations already: registered once, before the particle boundary is made");
            return populations_.register_species(f, species, populations, count, manager);
        }

        accumulator_ext::entry collected_of(int material, int population) {
            return populations_.dim() == 2 ? set<2>().collected(material, population) : set<3>().collected(material, population);
        }

        int collected(int material, int population, psum_material_collected* out, failure& f) {
            if (!built_) return f.report(PSUM_ERR_NOT_FOUND, "the engine has no material set");
            if (material < 0 || size_t(material) >= materials_.size()) return f.report(PSUM_ERR_NOT_FOUND, "no material of this number");
            if (population < -1 || population >= PSUM_N_POPULATION) return f.report(PSUM_ERR_ARG, "population: a PSUM_POPULATION_* value, or -1 for every one");
            accumulator_ext::entry sum{};
            for (int r = 0; r < PSUM_N_POPULATION; r++) {
                if (population >= 0 && r != population) continue;
                const accumulator_ext::entry t = collected_of(material, r);
                sum.count += t.count;
                sum.charge += t.charge;
                sum.mass += t.mass;
                for (int c = 0; c < 3; c++) sum.momentum[c] += t.momentum[c];
                sum.energy += t.energy;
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
                if (populations_.dim() == 2) set<2>().reset_collected(material, r);
                else set<3>().reset_collected(material, r);
            }
            return PSUM_OK;
        }

        bool before_push(const char* species, size_t count, const scalar_manager& scalars, field_manager<Universe>& fields) {
            const typename population_registry<Universe>::registered_species* s = populations_.registered(species);
            if (!s || !built_) return false;
            if (s->dim == 2) prepare<2>(*s, count, scalars, fields);
            else prepare<3>(*s, count, scalars, fields);
            return true;
        }

        int records_after_push(failure& f, particle_vector_manager<Universe>& vectors) {
            if (!built_ || !has_records()) return PSUM_OK;
            const auto handed = [&](auto& set) -> int {
                auto& buffer = set.record_buffer();
                size_t met = 0;
                try {
                    met = buffer.size();
                } catch (const std::overflow_error&) {   // more met the records than there was room for
                    return f.report(PSUM_ERR_OVERFLOW, "more particles met the records than there was room for");
                }
                if (met == 0) return PSUM_OK;
                auto counts = set.record_counts();
                for (size_t k = 0; k < record_names_.size(); k++) {
                    if (record_names_[k].empty()) continue;
                    const int material = int(k);
                    const int r = vectors.dispatch(record_names_[k].c_str(), f, [&](auto, auto& v) -> int {
                        using vector_t = std::remove_cvref_t<decltype(v)>;
                        constexpr int Dim = particle_dim_v<typename vector_t::value_type>;
                        constexpr int of_set = particle_dim_v<typename std::remove_cvref_t<decltype(set)>::buffer_t::value_type>;
                        // the family hands its members in turn: only a vector of the particles' dimension, on the device, is it
                        if constexpr (!is_device_vector<vector_t>::value || Dim < 2 || Dim != of_set) return PSUM_ERR_NOT_FOUND;   // 1d vectors are of the family too: never a record's
                        else {
                            using record_entry = typename std::remove_cvref_t<decltype(buffer)>::value_type;
                            v.reserve(std::max(2 * v.size(), v.size() + counts[k]));   // its own share, and twice the size while it grows: a record's vector only grows
                            buffer.for_each([&](sycl::handler& h) {   // one pass: this record's entries go into its vector
                                auto out = v.get_access(h);
                                return [=](const record_entry& e) {
                                    if (e.material == material) out.push_back(e.particle);
                                };
                            });
                            return PSUM_OK;
                        }
                    });
                    if (r) return r;
                }
                buffer.clear();
                return PSUM_OK;
            };
            return populations_.dim() == 2 ? handed(set<2>()) : handed(set<3>());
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
        void prepare(const registered_species& s, size_t count, const scalar_manager& scalars, field_manager<Universe>& fields) {
            set_t<Dim>& set = this->template set<Dim>();
            set.set_with_species(s.population, s.desc, count);
            const registered_species* atom = populations_.registered(PSUM_POPULATION_ATOM, Dim);
            const bool recombine = s.population == PSUM_POPULATION_ION && atom;
            if (recombine) set.atom_weight(atom->desc.has_global_weight ? atom->desc.global_weight : 1.0);
            set.make_atoms(recombine); // an ion recombines into atoms where the atom species is available.
            set.neutral_buffer_reserve(recombine ? std::max<size_t>(count / 5, 1024) : 0);   // room for the atoms as for the records and the leave buffer
            if (set.has_record_material()) set.record_buffer_start(count);   // room for what this push may record
            set.update(named_now(scalars, fields));
        }
        template <int Dim>
        void update_set(const scalar_manager& scalars, field_manager<Universe>& fields) {
            if (populations_.dim() == Dim) set<Dim>().update(named_now(scalars, fields));   // the set of the boundary's dimension only
        }

        int name_records(failure& f) {
            record_names_.clear();
            for (size_t k = 0; k < materials_.size(); k++) {
                const psum_opt_material_desc& m = materials_[k];
                if (m.kind != PSUM_MATERIAL_RECORD && m.kind != PSUM_MATERIAL_TRANSPARENT_RECORD) { record_names_.emplace_back(); continue; }
                if (!m.record_vector || !m.record_vector[0]) return f.report(PSUM_ERR_ARG, "a record names no particle vector: record_vector");
                for (size_t j = 0; j < k; j++)
                    if (!record_names_[j].empty() && record_names_[j] == m.record_vector)
                        return f.report(PSUM_ERR_ARG, std::string("two records name the particle vector '") + m.record_vector + "'");
                record_names_.emplace_back(m.record_vector);
            }
            charge_fields_.clear();
            for (const psum_opt_material_desc& m : materials_) {
                if (!m.charge_field || !m.charge_field[0]) { charge_fields_.emplace_back(); continue; }
                if (m.kind != PSUM_MATERIAL_DIELECTRIC) return f.report(PSUM_ERR_ARG, "only a dielectric keeps the charge of the particles it takes on a field: charge_field");
                charge_fields_.emplace_back(m.charge_field);
            }
            return PSUM_OK;
        }
        
        int check_charge_fields(failure& f, field_manager<Universe>& fields) {
            charge_dims_.assign(materials_.size(), 0);
            for (size_t k = 0; k < charge_fields_.size(); k++) {
                if (charge_fields_[k].empty()) continue;
                const int r = fields.dispatch_field(charge_fields_[k].c_str(), f, [&](auto& field) -> int {
                    using field_t = std::remove_cvref_t<decltype(field)>;
                    constexpr int G = field_t::Dimension;
                    constexpr bool of_the_kind = (G == 2 && std::is_same_v<field_t, field2d_t>) || (G == 3 && std::is_same_v<field_t, field3d_t>);
                    if constexpr (!of_the_kind)
                        return f.report(PSUM_ERR_ARG, "the field '" + charge_fields_[k] + "' is not a device field of double scalars: a dielectric lays charge on one");
                    else {
                        charge_dims_[k] = G;
                        if (G < 2 || G > populations_.dim()) return f.report(PSUM_ERR_UNSUPPORTED, "a " + std::to_string(populations_.dim()) + "d particle boundary lays charge on a field of 2 to " + std::to_string(populations_.dim()) + " dimensions: the field '" + charge_fields_[k] + "' is " + std::to_string(G) + "d");
                        return PSUM_OK;
                    }
                });
                if (r) return r;
            }
            return PSUM_OK;
        }
        
        bool has_charge_fields() const {
            for (const std::string& n : charge_fields_) if (!n.empty()) return true;
            return false;
        }
        
        int make_record_vectors(failure& f, particle_vector_manager<Universe>& vectors) {
            if (!has_records()) return PSUM_OK;
            for (const std::string& name : record_names_) {
                if (name.empty()) continue;
                psum_obj_particle_vector_desc d{};
                d.name = name.c_str();
                d.dim = populations_.dim();
                d.on_device = 1;
                if (vectors.check(d) != PSUM_ERR_NOT_FOUND)
                    return f.report(PSUM_ERR_EXISTS, "an object named '" + name + "' is among the particle vectors already: a record's vector is made by the engine");
            }
            for (const std::string& name : record_names_) {
                if (name.empty()) continue;
                psum_obj_particle_vector_desc d{};
                d.name = name.c_str();
                d.dim = populations_.dim();
                d.on_device = 1;
                const int r = vectors.create(f, &d);
                if (r) return r;
            }
            return PSUM_OK;
        }

        int build(const sycl::queue& q, const stl_with_id& stl) {
            const trigger_box box = box_and_cells(stl);
            router2_ = std::make_unique<router_t<2>>(q);
            router3_ = std::make_unique<router_t<3>>(q);
            const int r2 = populations_.dim() == 2 ? fill<2>(q, stl.triangles, box) : PSUM_OK;   // the boundary of the populations' dimension only
            if (r2) return r2;
            const int r3 = populations_.dim() == 3 ? fill<3>(q, stl.triangles, box) : PSUM_OK;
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
                if (s.add_material(to_data<Dim>(materials_[k], k, q)) != int(k)) return PSUM_ERR_EXCEPTION;
            try {
                rt.get_trigger().set(triangles, box.lo[0], box.lo[1], box.lo[2], box.hi[0], box.hi[1], box.hi[2], box.cells[0], box.cells[1], box.cells[2]);
                rt.get_trigger().set_restrict();
                rt.get_trigger().set_acceleration_UDF(true);
            } catch (const std::exception&) {
                return PSUM_ERR_EXCEPTION;
            }
            return PSUM_OK;
        }
        // the descriptor as the set takes it: the content of its kind, built on the queue
        template <int Dim>
        typename set_t<Dim>::data_t to_data(const psum_opt_material_desc& m, size_t k, const sycl::queue& q) {
            using Particle = typename Universe::template particle<Dim>;
            const char* wall = m.diffuse_policy == PSUM_DIFFUSE_WALL_TEMPERATURE ? m.wall_temperature_name : nullptr;
            switch (m.kind) {
                case PSUM_MATERIAL_CONDUCTOR:        return make_conductor<Particle>(q, m.diffuse_policy, m.wall_temperature, wall);
                case PSUM_MATERIAL_DIELECTRIC:
                    if (charge_dims_[k] == 2) return make_dielectric<Particle, 2>(q, m.diffuse_policy, m.wall_temperature, wall, m.charge_field);
                    if (charge_dims_[k] == 3) return make_dielectric<Particle, 3>(q, m.diffuse_policy, m.wall_temperature, wall, m.charge_field);
                    return make_dielectric<Particle, Dim>(q, m.diffuse_policy, m.wall_temperature, wall);
                case PSUM_MATERIAL_DOWNSTREAM:       return make_downstream<Particle>(q, m.voltage_threshold, m.voltage_threshold_name);
                case PSUM_MATERIAL_COUNT:            return make_count<Particle>(q);
                case PSUM_MATERIAL_TRANSPARENT_COUNT: return make_transparent_count<Particle>(q);
                case PSUM_MATERIAL_TRANSPARENT_RECORD: return make_transparent_record<Particle>(q);
                default:                             return make_record<Particle>(q);
            }
        }

        bool built_ = false;
        std::vector<psum_opt_material_desc> materials_;
        std::vector<std::string> record_names_;   // per material: the particle vector of a record, empty for any other kind
        std::vector<std::string> charge_fields_;  // per material: the field a dielectric lays the charge it takes on, empty for the others
        std::vector<int> charge_dims_;            // per material: the dimension of that field, 0: none
        population_registry<Universe> populations_;
        std::unique_ptr<router_t<2>> router2_;
        std::unique_ptr<router_t<3>> router3_;
    };

}

}

#endif
