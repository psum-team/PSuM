#ifndef PSUM_RUNTIME_MATERIAL_SET_HPP
#define PSUM_RUNTIME_MATERIAL_SET_HPP

#include <array>
#include <cmath>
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
#include "push/particle_operation.hpp"
#include "particle_container/validator.hpp"

namespace psum_runtime {

    template <typename Particle, template <typename> typename Validator, int Order>
    class material_set {
    public:
        using material_type = int;                 // the id the router hands back: the stl file the particle met
        using data_t = material::material_data<Particle>;
        using mats_acc = typename data_t::acc_type;
        static_assert(std::is_trivially_copyable_v<mats_acc>, "the table holds these by value");
        using buffer_t = psum::particle_container::device_vector<Particle>;

        struct hit_entry {
            double fx, fy, fz;
            Particle* where;
        };
        using hit_buffer_t = psum::particle_container::device_vector<hit_entry>;

        struct record_entry {
            int material;                 // the record's index in the set
            Particle particle;
        };
        using record_buffer_t = psum::particle_container::device_vector<record_entry>;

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
            record_buffer_t::acc_type global_record_buffer;
            psum::field::device_array<size_t>::acc_type record_counts;   // per material: how many of the buffer's entries are its record's
            bool axisymmetric;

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
            template <typename RecordAcc>
            static void record(const RecordAcc& f, const acc_type& a, Particle& p, double hx, double hy, double hz) {
                Particle met = p;
                material_action::set_position(met, material_action::hit_point<Particle>(hx, hy, hz));
                const size_t k = a.global_record_buffer.push_back(record_entry{f.material, met});
                sycl::atomic_ref<size_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                    sycl::access::address_space::global_space>(a.record_counts[size_t(f.material)]).fetch_add(1);
            }
            template <typename FieldAcc>
            static bool in_grid(const FieldAcc& field, const Particle& at, bool axisymmetric) {
                constexpr int G = FieldAcc::Dimension;
                constexpr bool three_d = particle_operation_detail::pos_dim<decltype(psum::tag::get<psum::tag::property::position>(std::declval<Particle&>()))> == 3;
                const auto& x = psum::tag::get<psum::tag::property::position>(at);
                const auto& grid = field.getGrid();
                if constexpr (G == 2 && three_d) {
                    if (axisymmetric) {
                        const Eigen::Vector<double, 2> c = particle_operation_detail::axisym_coords(x);
                        return c[0] >= grid.get_lower_bounds()[0] && c[0] <= grid.get_upper_bounds()[0]
                            && c[1] >= grid.get_lower_bounds()[1] && c[1] <= grid.get_upper_bounds()[1];
                    }
                }
                const Eigen::Vector<double, G> c = particle_operation_detail::prefix_coords<G>(x);
                for (int a = 0; a < G; a++)
                    if (!(c[a] >= grid.get_lower_bounds()[a] && c[a] <= grid.get_upper_bounds()[a])) return false;
                return true;
            }
            template <typename FieldAcc>
            static void deposit_charge(const FieldAcc& field, bool axisymmetric, const acc_type& a, const Particle& p, double hx, double hy, double hz) {
                Particle at = p;
                material_action::set_position(at, material_action::hit_point<Particle>(hx, hy, hz));
                deposit_charge(field, at, charge_of(a, p) * weight_of(a, p), axisymmetric);
            }
            template <typename FieldAcc>
            static void deposit_charge(const FieldAcc& field, Particle& at, double weight_charge, bool axisymmetric) {
                constexpr bool three_d = particle_operation_detail::pos_dim<decltype(psum::tag::get<psum::tag::property::position>(std::declval<Particle&>()))> == 3;
                if constexpr (FieldAcc::Dimension == 3 && !three_d) {
                    return;   // a 3d field takes 3d particles only: said before the boundary was built, so not met
                } else {
                    if (!in_grid(field, at, axisymmetric)) return;
                    if constexpr (FieldAcc::Dimension == 2 && three_d)
                        if (axisymmetric) {
                            particle_operation::deposit<e_strategy<eCalcDirect, axisymmetricMap, Order>>(at, field, weight_charge);
                            return;
                        }
                    particle_operation::deposit<e_strategy<eCalcDirect, cartesianMap, Order>>(at, field, weight_charge);
                }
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
            static void act(const typename material::dielectric_material<Particle, 2>::acc_type& f, const acc_type& a, Particle& p,
                            double hx, double hy, double hz, double nx, double ny, double nz) {
                if (f.deposit && (a.population == PSUM_POPULATION_ELECTRON || a.population == PSUM_POPULATION_ION))
                    deposit_charge(f.charge, a.axisymmetric, a, p, hx, hy, hz);
                wall(f, f.deposited[0].value, a, p, hx, hy, hz, nx, ny, nz);
            }
            static void act(const typename material::dielectric_material<Particle, 3>::acc_type& f, const acc_type& a, Particle& p,
                            double hx, double hy, double hz, double nx, double ny, double nz) {
                if (f.deposit && (a.population == PSUM_POPULATION_ELECTRON || a.population == PSUM_POPULATION_ION))
                    deposit_charge(f.charge, a.axisymmetric, a, p, hx, hy, hz);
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
            static void act(const typename material::record_material<Particle>::acc_type& f, const acc_type& a, Particle& p,
                            double hx, double hy, double hz, double, double, double) {
                collect(f.took[0].value[size_t(a.population)], a, p);
                record(f, a, p, hx, hy, hz);
                absorb(p);
            }
            static void act(const typename material::transparent_record_material<Particle>::acc_type& f, const acc_type& a, Particle& p,
                            double hx, double hy, double hz, double, double, double) {
                collect(f.saw[0].value[size_t(a.population)], a, p);
                record(f, a, p, hx, hy, hz);
            }
        };
        static_assert(std::is_trivially_copyable_v<acc_type>, "a kernel takes it by value");

    private:
        // ---------- the host side ----------
        const data_t& data_of(int id) const { return materials_[size_t(id)]; }
        data_t& data_of(int id) { return materials_[size_t(id)]; }
        void need_state() const { if (!ready_) throw std::logic_error("material_set: init first"); }

    public:

        material_set() = default;
        explicit material_set(const sycl::queue& q) { init(q); }

        void init(const sycl::queue& q) {
            queue_ = q;
            atoms_ = std::make_shared<buffer_t>(q, 1);
            ready_ = true;
        }

        int add_material(data_t&& data) {
            need_state();
            materials_.push_back(std::move(data));
            const int number = int(materials_.size()) - 1;
            const auto number_record = [&](auto record_tag) {
                using record_t = typename decltype(record_tag)::type;
                if (auto* record = materials_.back().template get_if<record_t>()) {
                    record->number = number;   // its entries in the record buffer are tagged with it
                    records_here_ = true;
                }
            };
            number_record(std::type_identity<material::record_material<Particle>>{});
            number_record(std::type_identity<material::transparent_record_material<Particle>>{});
            return number;
        }

        bool has_record_material() const { need_state(); return records_here_; }

        void set_population(int population) { need_state(); population_ = population; }

        void set_with_species(int population, const psum_obj_species_desc& species, size_t count) {
            need_state();
            population_ = population;
            bound_charge_ = species.has_global_charge ? species.global_charge : 0.0;
            bound_mass_ = species.has_global_mass ? species.global_mass : 0.0;
            bound_weight_ = species.has_global_weight ? species.global_weight : 1.0;
            given_ = uint8_t((species.has_global_charge ? 1 : 0) | (species.has_global_mass ? 2 : 0) | (species.has_global_weight ? 4 : 0));
            if (!hits_) hits_.emplace(queue_, 1);
            hits_->reserve(count + 1);
            hits_->clear();
        }
        // the atom species' weight, for the atoms a dielectric makes where the particles carry no weight of their own
        void atom_weight(double weight) { need_state(); atom_weight_ = weight; }

        template <typename Get>
        void update(Get&& get) {
            need_state();
            for (data_t& m : materials_) m.update(get);
            if (!table_ || table_->size() != materials_.size()) table_ = table_t(queue_, materials_.size());
            std::vector<mats_acc> accessors;
            accessors.reserve(materials_.size());
            queue_.submit([&](sycl::handler& h) {   // the materials' accessors as they stand now, to the table: one command, outside any push's group
                for (const data_t& m : materials_) accessors.push_back(m.get_access(h));
                h.memcpy(table_->data(), accessors.data(), accessors.size() * sizeof(mats_acc));
            }).wait();
        }

        void make_atoms(bool yes) { need_state(); make_atoms_ = yes; }

        void neutral_buffer_reserve(size_t count) { need_state(); neutral_buffer().reserve(count); }

        void record_buffer_start(size_t count) {
            need_state();
            const size_t room = std::max<size_t>(count / 5, 1024);   // as the leave buffer: a fifth of the species, 1024 at the least
            if (!records_) {
                records_.emplace(queue_, 1);
                record_counts_.emplace(queue_, std::vector<size_t>(materials_.size(), 0));
            }
            try {
                records_->reserve(room);
            } catch (const std::overflow_error&) {   // the push before met more than there was room for (said then): a fresh buffer
                records_.emplace(queue_, 1);
                records_->reserve(room);
            }
            record_counts_->copy(std::vector<size_t>(materials_.size(), 0));   // the push's counts start at nought
        }

        record_buffer_t& record_buffer() { need_state(); return *records_; }

        hit_buffer_t& hit_buffer() { need_state(); return *hits_; }
        hit_buffer_t::acc_type hit_access(sycl::handler& h) const { need_state(); return hits_->get_access(h); }

        std::vector<size_t> record_counts() const { need_state(); return (*record_counts_).to_host(); }

        material::accumulator_ext::entry collected(int material, int population) { need_state(); return data_of(material).collected(size_t(population)); }
        void reset_collected(int material, int population) { need_state(); data_of(material).reset(size_t(population)); }
        void deposit_axisymmetric(bool yes) { need_state(); deposit_axisymmetric_ = yes; }
        // the atoms a dielectric made
        buffer_t& neutral_buffer() { need_state(); return *atoms_; }

        acc_type get_access(sycl::handler& h) const {
            need_state();
            if (!table_) throw std::logic_error("material_set::get_access: no material");
            if (records_here_ && !records_) throw std::logic_error("material_set::get_access: the record buffer was not started");
            acc_type acc{table_->get_access(h), population_, bound_charge_, bound_mass_, bound_weight_,
                         atom_weight_, ++launches_, given_, make_atoms_, atoms_->get_access(h),
                         {nullptr, nullptr, nullptr, 0}, {nullptr, 0}, deposit_axisymmetric_};
            if (records_) {   // the record buffer, once a push made it
                acc.global_record_buffer = records_->get_access(h);
                acc.record_counts = record_counts_->get_access(h);
            }
            return acc;
        }

    private:
        using table_t = psum::field::device_array<mats_acc>;
        // the materials are declared before the table and so outlive it: the table's accessors
        // point into what the materials keep
        bool ready_ = false;
        sycl::queue queue_;
        std::vector<data_t> materials_;
        std::optional<table_t> table_;   // the materials' accessors on the device
        int population_ = PSUM_POPULATION_ELECTRON;
        bool make_atoms_ = false;
        mutable uint32_t launches_ = 0;   // one per push: a universe without seeds still gets a different throw each push
        double bound_charge_ = 0.0, bound_mass_ = 0.0, bound_weight_ = 1.0;
        uint8_t given_ = 0;
        double atom_weight_ = 1.0;
        bool deposit_axisymmetric_ = false;   // what the push to come said of its map
        std::shared_ptr<buffer_t> atoms_;
        bool records_here_ = false;
        std::optional<record_buffer_t> records_;
        std::optional<psum::field::device_array<size_t>> record_counts_;
        std::optional<hit_buffer_t> hits_;
    };

}

#endif
