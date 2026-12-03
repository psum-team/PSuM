#ifndef PSUM_RUNTIME_MATERIAL_SET_HPP
#define PSUM_RUNTIME_MATERIAL_SET_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#include "psum_runtime/macros.h"
#include "psum_runtime/desc/species_desc.hpp"
#include "material/material_action.hpp"
#include "material/material_data.hpp"
#include "particle_container/validator.hpp"

namespace psum_runtime {

    template <typename Particle, template <typename> typename Validator>
    class multi_material_set {
    public:
        using material_type = int;                 // the id the router hands back: the stl file the particle met
        using data_t = material::material_data<Particle>;
        using mats_acc = typename data_t::acc_type;
        static_assert(std::is_trivially_copyable_v<mats_acc>, "the table holds these by value");
        using buffer_t = psum::particle_container::device_vector<Particle>;

    private:
        using kinds = material::material_kinds<Particle>;

    public:
        struct acc_type {
            psum::field::device_array<mats_acc>::acc_type table;    // list of variant_material
            int population;                                         // the role of the species
            double bound_charge, bound_mass, bound_weight;          // the pushed species' own: a push is one population
            double atom_weight;                                     // the atom population's, for the atoms a dielectric makes
            uint32_t launch;                                        // which push: salts the fallback seeds
            uint8_t given;                                          // bits: the pushed species gave a global charge, mass, weight
            static constexpr uint8_t charge_given = 1, mass_given = 2, weight_given = 4;
            bool make_atoms;                                        // an ion on a dielectric becomes atoms: an atom species is there to take them
            buffer_t::acc_type atoms;

            void action(int id, Particle& p, double hx, double hy, double hz, double nx, double ny, double nz) const {
                if (id < 0 || size_t(id) >= table.size()) return;
                const mats_acc& m = table[size_t(id)];
                [&] <typename... Ts>(type_list<Ts...>) {
                    ((std::get_if<typename member_t<Ts>::acc_type>(&m)
                          ? act(*std::get_if<typename member_t<Ts>::acc_type>(&m), *this, p, hx, hy, hz, nx, ny, nz)
                          : void()), ...);
                }(kinds{});
            }

            // ----- get property -----
            template <typename Acc>
            static double charge_of(const Acc& a, const Particle& p) {
                if (a.given & charge_given) return a.bound_charge;
                if constexpr (Particle::template contains<psum::tag::property::charge>()) return double(psum::tag::get<psum::tag::property::charge>(p));
                return 0.0;
            }
            template <typename Acc>
            static double mass_of(const Acc& a, const Particle& p) {
                if (a.given & mass_given) return a.bound_mass;
                if constexpr (Particle::template contains<psum::tag::property::mass>()) return double(psum::tag::get<psum::tag::property::mass>(p));
                return 0.0;
            }
            template <typename Acc>
            static double weight_of(const Acc& a, const Particle& p) {
                if (a.given & weight_given) return a.bound_weight;
                if constexpr (Particle::template contains<psum::tag::property::weight>()) return double(psum::tag::get<psum::tag::property::weight>(p));
                return 1.0;
            }
            static uint32_t seed_from(psum::random::rander& R) {
                return R.gen_seed();
            }
            template <typename Acc>
            static psum::random::rander_wrapper rander_for(Particle& p, const Acc& a, double hx, double hy, double hz, uint32_t& fallback) {
                const auto v = material_action::velocity_of(p);
                fallback = material_action::seed_of<Particle>(material_action::hit_point<Particle>(hx, hy, hz), v) ^ a.launch;
                return material_action::rander_of(p, fallback);
            }

            // helpers
            static void add(double& to, double v) {
                sycl::atomic_ref<double, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(to).fetch_add(v);
            }
            static void absorb(Particle& p) {
                material_action::absorb<Particle, Validator>(p);
            }
            template <typename Acc>
            static void neutral_leave_wall(const Acc& a, int diffuse_policy, double wall_temperature, Particle& p,
                                   double hx, double hy, double hz, double nx, double ny, double nz, psum::random::rander& R) {
                if (diffuse_policy == PSUM_DIFFUSE_WALL_TEMPERATURE)
                    material_action::diffuse_wall_temperature<Particle, Validator>(p, hx, hy, hz, nx, ny, nz, wall_temperature, mass_of(a, p), R);
                else
                    material_action::diffuse_keep_speed<Particle, Validator>(p, hx, hy, hz, nx, ny, nz, R);
            }
            template <typename Acc>
            static int atoms_in_recomb(const Acc& a, psum::random::rander& R) {
                if constexpr (Particle::template contains<psum::tag::property::weight>()) return 1;
                const double expected = a.bound_weight / a.atom_weight;
                const double whole = sycl::floor(expected);
                return int(whole) + ((whole < expected && R() < expected - whole) ? 1 : 0);
            }

            // ----- detailed behaviour -----
            // conductor, dielectric and downstream
            template <typename Acc>
            static void collect_charge(double& to, const Acc& a, const Particle& p) {
                add(to, charge_of(a, p) * weight_of(a, p));
            }
            // count and transp-count
            template <typename Acc>
            static void collect(material::accumulator_ext::entry& t, const Acc& a, const Particle& p) {
                const double q = charge_of(a, p), m = mass_of(a, p), w = weight_of(a, p);
                const auto v = material_action::velocity_of(p);
                constexpr int d = material_action::velocity_dim<Particle>();
                add(t.count, 1.0);
                add(t.charge, q * w);
                add(t.mass, m * w);
                add(t.momentum[0], m * v[0] * w);
                if constexpr (d >= 2) add(t.momentum[1], m * v[1] * w);
                if constexpr (d >= 3) add(t.momentum[2], m * v[2] * w);
                add(t.energy, 0.5 * m * v.squaredNorm() * w);
            }
            static void neutral_on_wall(const acc_type& a, int diffuse_policy, double wall_temperature, Particle& p,
                                        double hx, double hy, double hz, double nx, double ny, double nz) {
                uint32_t fallback = 0;
                auto R = rander_for(p, a, hx, hy, hz, fallback);
                neutral_leave_wall(a, diffuse_policy, wall_temperature, p, hx, hy, hz, nx, ny, nz, R.get_rander());
            }
            static void charged_on_wall(double& kept, const acc_type& a, int diffuse_policy, double wall_temperature, Particle& p,
                                        double hx, double hy, double hz, double nx, double ny, double nz) {
                collect_charge(kept, a, p);
                if (a.population == PSUM_POPULATION_ION && a.make_atoms)
                    atoms_from_ion(a, diffuse_policy, wall_temperature, p, hx, hy, hz, nx, ny, nz);
                absorb(p);
            }
            template <typename Acc>
            static void atoms_from_ion(const Acc& a, int diffuse_policy, double wall_temperature, Particle& p,
                                       double hx, double hy, double hz, double nx, double ny, double nz) {
                uint32_t fallback = 0;
                auto R = rander_for(p, a, hx, hy, hz, fallback);
                const int made = atoms_in_recomb(a, R.get_rander());
                for (int i = 0; i < made; i++) {
                    Particle atom = p;
                    if constexpr (Particle::template contains<psum::tag::property::charge>())
                        psum::tag::get<psum::tag::property::charge>(atom) = 0.0;
                    neutral_leave_wall(a, diffuse_policy, wall_temperature, atom, hx, hy, hz, nx, ny, nz, R.get_rander());
                    if constexpr (Particle::template contains<psum::tag::property::random_seed>())
                        psum::tag::get<psum::tag::property::random_seed>(atom) = seed_from(R.get_rander());
                    a.atoms.push_back(atom);
                }
            }

            template <typename Wall>
            static void wall(const Wall& f, std::array<double, PSUM_N_POPULATION>& kept, const acc_type& a, Particle& p,
                             double hx, double hy, double hz, double nx, double ny, double nz) {
                switch (a.population) {
                    case PSUM_POPULATION_ELECTRON:
                    case PSUM_POPULATION_ION:
                        charged_on_wall(kept[size_t(a.population)], a, f.diffuse_policy, f.wall_temperature, p, hx, hy, hz, nx, ny, nz);
                        break;
                    default: neutral_on_wall(a, f.diffuse_policy, f.wall_temperature, p, hx, hy, hz, nx, ny, nz);
                }
            }
            static void act(const typename material::conductor_material<Particle>::acc_type& f, const acc_type& a, Particle& p,
                            double hx, double hy, double hz, double nx, double ny, double nz) {
                wall(f, f.took[0].value, a, p, hx, hy, hz, nx, ny, nz);
            }
            static void act(const typename material::dielectric_material<Particle>::acc_type& f, const acc_type& a, Particle& p,
                            double hx, double hy, double hz, double nx, double ny, double nz) {
                wall(f, f.deposited[0].value, a, p, hx, hy, hz, nx, ny, nz);
            }
            static void act(const typename material::downstream_material<Particle>::acc_type& f, const acc_type& a, Particle& p,
                            double hx, double hy, double hz, double nx, double ny, double nz) {
                if (a.population == PSUM_POPULATION_ELECTRON
                    && 0.5 * mass_of(a, p) * material_action::velocity_of(p).squaredNorm() < f.voltage_threshold * charge_of(a, p)) {
                    material_action::specular(p, hx, hy, hz, nx, ny, nz);
                } else {
                    collect_charge(f.left[0].value[size_t(a.population)], a, p);
                    absorb(p);
                }
            }
            static void act(const typename material::count_material<Particle>::acc_type& f, const acc_type& a, Particle& p,
                            double, double, double, double, double, double) {
                collect(f.took[0].value[size_t(a.population)], a, p);   // every population: taken, and kept whole
                absorb(p);
            }
            static void act(const typename material::transparent_count_material<Particle>::acc_type& f, const acc_type& a, Particle& p,
                            double, double, double, double, double, double) {
                collect(f.saw[0].value[size_t(a.population)], a, p);    // every population: kept whole, and it goes on
            }
        };
        static_assert(std::is_trivially_copyable_v<acc_type>, "a kernel takes it by value");

    private:
        // ---------- the host side ----------
        const data_t& data_of(int id) const { return materials_[size_t(id)]; }
        data_t& data_of(int id) { return materials_[size_t(id)]; }
        void need_state() const { if (!ready_) throw std::logic_error("multi_material_set: init first"); }

        void rebuild_table() {
            std::vector<mats_acc> accessors;
            accessors.reserve(materials_.size());
            queue_.submit([&](sycl::handler& h) {
                for (const data_t& m : materials_) accessors.push_back(m.get_access(h));
            });
            if (table_ && table_->size() == accessors.size()) table_->copy(accessors);
            else table_ = table_t(queue_, accessors);
        }

    public:

        multi_material_set() = default;
        explicit multi_material_set(const sycl::queue& q) { init(q); }

        void init(const sycl::queue& q) {
            queue_ = q;
            atoms_ = std::make_shared<buffer_t>(q, 1);
            ready_ = true;
        }

        int add_material(data_t&& data) {
            need_state();
            materials_.push_back(std::move(data));
            rebuild_table();
            return int(materials_.size()) - 1;
        }

        void set_population(int population) { need_state(); population_ = population; }

        void set_with_species(int population, const psum_obj_species_desc& species) {
            need_state();
            population_ = population;
            bound_charge_ = species.has_global_charge ? species.global_charge : 0.0;
            bound_mass_ = species.has_global_mass ? species.global_mass : 0.0;
            bound_weight_ = species.has_global_weight ? species.global_weight : 1.0;
            given_ = uint8_t((species.has_global_charge ? 1 : 0) | (species.has_global_mass ? 2 : 0) | (species.has_global_weight ? 4 : 0));
        }
        // the atom species' weight, for the atoms a dielectric makes where the particles carry no weight of their own
        void atom_weight(double weight) { need_state(); atom_weight_ = weight; }

        template <typename Get>
        void update(Get&& get) {
            need_state();
            bool moved = false;
            for (data_t& m : materials_) moved = m.update(get) || moved;
            if (moved) rebuild_table();
        }

        void make_atoms(bool yes) { need_state(); make_atoms_ = yes; }

        void neutral_buffer_reserve(size_t count) { need_state(); neutral_buffer().reserve(count); }

        material::accumulator_ext::entry collected(int material, int population) { need_state(); return data_of(material).collected(size_t(population)); }
        void reset_collected(int material, int population) { need_state(); data_of(material).reset(size_t(population)); }

        // the atoms a dielectric made
        buffer_t& neutral_buffer() { need_state(); return *atoms_; }

        acc_type get_access(sycl::handler& h) const {
            need_state();
            if (!table_) throw std::logic_error("multi_material_set::get_access: no material");
            return acc_type{table_->get_access(h), population_, bound_charge_, bound_mass_, bound_weight_,
                             atom_weight_, ++launches_, given_, make_atoms_, atoms_->get_access(h)};
        }

    private:
        using table_t = psum::field::device_array<mats_acc>;
        // the materials are declared before the table and so outlive it: the table's accessors
        // point into what the materials keep
        bool ready_ = false;
        sycl::queue queue_;
        std::vector<data_t> materials_;
        std::optional<table_t> table_;   // built on a queue, which the set has only from init(q) on
        int population_ = PSUM_POPULATION_ELECTRON;
        bool make_atoms_ = false;
        mutable uint32_t launches_ = 0;   // one per push: a universe without seeds still gets a different throw each push
        double bound_charge_ = 0.0, bound_mass_ = 0.0, bound_weight_ = 1.0;
        uint8_t given_ = 0;
        double atom_weight_ = 1.0;
        std::shared_ptr<buffer_t> atoms_;
    };

}

#endif
