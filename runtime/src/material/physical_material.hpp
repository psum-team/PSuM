#ifndef PSUM_RUNTIME_PHYSICAL_MATERIAL_HPP
#define PSUM_RUNTIME_PHYSICAL_MATERIAL_HPP

#include <array>
#include <string>
#include <cstddef>
#include <vector>
#include "psum_runtime/macros.h"
#include "field/device_array.hpp"
#include "field/device_field.hpp"

namespace psum_runtime {

namespace material {

    using psum::field::device_array;

    struct accumulator {
        std::array<double, PSUM_N_POPULATION> value{};
    };

    // what a count keeps: for each population, n, q.w, m.w, m.v.w, ½m|v|².w
    struct accumulator_ext {
        struct entry {
            double count = 0.0, charge = 0.0, mass = 0.0, momentum[3] = {0.0, 0.0, 0.0}, energy = 0.0;
        };
        std::array<entry, PSUM_N_POPULATION> value{};
    };

    inline accumulator_ext::entry entry_of(const device_array<accumulator>& kept, std::size_t population) {
        accumulator_ext::entry out{};
        out.charge = kept.to_host()[0].value[population];
        return out;
    }
    inline accumulator_ext::entry entry_of(const device_array<accumulator_ext>& kept, std::size_t population) {
        return kept.to_host()[0].value[population];
    }
    
    inline void zero_entry(device_array<accumulator>& kept, std::size_t population) {
        std::vector<accumulator> all = kept.to_host();
        all[0].value[population] = 0.0;
        kept.copy(all);
    }
    inline void zero_entry(device_array<accumulator_ext>& kept, std::size_t population) {
        std::vector<accumulator_ext> all = kept.to_host();
        all[0].value[population] = accumulator_ext::entry{};
        kept.copy(all);
    }

    template <typename Particle> class conductor_material {
    public:
        int diffuse_policy;                     // how an atom leaves it
        std::string wall_temperature_name;      // the double behind the temperature, or none
        double wall_temperature;                // in Kelvin
        device_array<accumulator> charge_took;  // for each population: the charge it took

        conductor_material(const sycl::queue& q, int policy, double temperature, const char* temperature_name = nullptr)
            : diffuse_policy(policy), wall_temperature(temperature), wall_temperature_name(temperature_name ? temperature_name : ""), charge_took(q, {accumulator{}}) {}

        template <typename Get>
        void update(Get&& get) {
            double value = wall_temperature;
            if (wall_temperature_name.empty() || !get(wall_temperature_name.c_str(), value) || value == wall_temperature) return;
            wall_temperature = value;
        }

        accumulator_ext::entry collected(std::size_t population) const { return entry_of(charge_took, population); }
        void reset(std::size_t population) { zero_entry(charge_took, population); }

        struct acc_type {
            int diffuse_policy;
            double wall_temperature;
            device_array<accumulator>::acc_type took;
        };
        acc_type get_access(sycl::handler& h) const { return {diffuse_policy, wall_temperature, charge_took.get_access(h)}; }
    };

    template <typename Particle, int FieldDim> class dielectric_material {
    public:
        int diffuse_policy;
        std::string wall_temperature_name;              // the double behind the temperature, or none
        double wall_temperature;
        device_array<accumulator> charge_deposited;     // for each population: the charge left on it
        std::string deposit_field_name;                 // the field the charge it takes is laid on, by name; none: it lays none
        using field_type = psum::field::device_field<FieldDim, psum::field::var_loc::nodeCentered, double, 1>;
        field_type* charge_field = nullptr;             // the field behind the name, looked up again before every push: null, it lays none

        dielectric_material(const sycl::queue& q, int policy, double temperature, const char* temperature_name = nullptr, const char* field_name = nullptr)
            : diffuse_policy(policy), wall_temperature(temperature), wall_temperature_name(temperature_name ? temperature_name : ""),
              charge_deposited(q, {accumulator{}}), deposit_field_name(field_name ? field_name : "") {}

        template <typename Get>
        void update(Get&& get) {
            double value = wall_temperature;
            if (!wall_temperature_name.empty() && get(wall_temperature_name.c_str(), value) && value != wall_temperature) {
                wall_temperature = value;
            }
            if (!deposit_field_name.empty()) {
                field_type* field = nullptr;
                if (get(deposit_field_name.c_str(), field) && field != charge_field) {
                    charge_field = field;
                }
            }
        }

        accumulator_ext::entry collected(std::size_t population) const { return entry_of(charge_deposited, population); }
        void reset(std::size_t population) { zero_entry(charge_deposited, population); }

        struct acc_type {
            int diffuse_policy;
            double wall_temperature;
            device_array<accumulator>::acc_type deposited;
            typename field_type::acc_type charge;
            bool deposit;
        };
        acc_type get_access(sycl::handler& h) const {
            if (charge_field) return {diffuse_policy, wall_temperature, charge_deposited.get_access(h), charge_field->get_access(h), true};
            return {diffuse_policy, wall_temperature, charge_deposited.get_access(h),
                    typename field_type::acc_type(psum::field::device_array_acc<typename field_type::Value>(nullptr, 0), typename field_type::Grid{}), false};
        }
    };

    template <typename Particle> class downstream_material {
    public:
        std::string voltage_threshold_name;             // the double behind it, or none
        double voltage_threshold;                       // Potential difference that needs to be overcome
        device_array<accumulator> charge_left;          // for each population: the charge that went out

        downstream_material(const sycl::queue& q, double voltage, const char* voltage_name = nullptr)
            : voltage_threshold(voltage), voltage_threshold_name(voltage_name ? voltage_name : ""), charge_left(q, {accumulator{}}) {}

        template <typename Get>
        void update(Get&& get) {
            double value = voltage_threshold;
            if (voltage_threshold_name.empty() || !get(voltage_threshold_name.c_str(), value) || value == voltage_threshold) return;
            voltage_threshold = value;
        }

        accumulator_ext::entry collected(std::size_t population) const { return entry_of(charge_left, population); }
        void reset(std::size_t population) { zero_entry(charge_left, population); }

        struct acc_type {
            double voltage_threshold;
            device_array<accumulator>::acc_type left;
        };
        acc_type get_access(sycl::handler& h) const { return {voltage_threshold, charge_left.get_access(h)}; }
    };

    template <typename Particle> class count_material {
    public:
        device_array<accumulator_ext> took;

        count_material(const sycl::queue& q) : took(q, {accumulator_ext{}}) {}

        template <typename Get> void update(Get&&) {}

        accumulator_ext::entry collected(std::size_t population) const { return entry_of(took, population); }
        void reset(std::size_t population) { zero_entry(took, population); }

        struct acc_type { device_array<accumulator_ext>::acc_type took; };
        acc_type get_access(sycl::handler& h) const { return {took.get_access(h)}; }
    };

    template <typename Particle> class transparent_count_material {
    public:
        device_array<accumulator_ext> saw;

        transparent_count_material(const sycl::queue& q) : saw(q, {accumulator_ext{}}) {}

        template <typename Get> void update(Get&&) {}

        accumulator_ext::entry collected(std::size_t population) const { return entry_of(saw, population); }
        void reset(std::size_t population) { zero_entry(saw, population); }

        struct acc_type { device_array<accumulator_ext>::acc_type saw; };
        acc_type get_access(sycl::handler& h) const { return {saw.get_access(h)}; }
    };

    template <typename Particle> class record_material {
    public:
        device_array<accumulator_ext> took;
        int number = 0;   // its index in the set, for collect entries in global record buffer

        record_material(const sycl::queue& q) : took(q, {accumulator_ext{}}) {}

        template <typename Get> void update(Get&&) {}

        accumulator_ext::entry collected(std::size_t population) const { return entry_of(took, population); }
        void reset(std::size_t population) { zero_entry(took, population); }

        struct acc_type {
            device_array<accumulator_ext>::acc_type took;
            int material;
        };
        acc_type get_access(sycl::handler& h) const { return {took.get_access(h), number}; }
    };

    template <typename Particle> class transparent_record_material {
    public:
        device_array<accumulator_ext> saw;
        int number = 0;   // its index in the set, for collect entries in global record buffer

        transparent_record_material(const sycl::queue& q) : saw(q, {accumulator_ext{}}) {}

        template <typename Get> void update(Get&&) {}

        accumulator_ext::entry collected(std::size_t population) const { return entry_of(saw, population); }
        void reset(std::size_t population) { zero_entry(saw, population); }

        struct acc_type {
            device_array<accumulator_ext>::acc_type saw;
            int material;
        };
        acc_type get_access(sycl::handler& h) const { return {saw.get_access(h), number}; }
    };

}

}

#endif
