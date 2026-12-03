#ifndef PSUM_RUNTIME_PHYSICAL_MATERIAL_HPP
#define PSUM_RUNTIME_PHYSICAL_MATERIAL_HPP

#include <array>
#include <string>
#include <cstddef>
#include <vector>
#include "psum_runtime/macros.h"
#include "field/device_array.hpp"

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
        bool update(Get&& get) {
            double value = wall_temperature;
            if (wall_temperature_name.empty() || !get(wall_temperature_name.c_str(), value) || value == wall_temperature) return false;
            wall_temperature = value;
            return true;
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

    template <typename Particle> class dielectric_material {
    public:
        int diffuse_policy;
        std::string wall_temperature_name;              // the double behind the temperature, or none
        double wall_temperature;
        device_array<accumulator> charge_deposited;     // for each population: the charge left on it

        dielectric_material(const sycl::queue& q, int policy, double temperature, const char* temperature_name = nullptr)
            : diffuse_policy(policy), wall_temperature(temperature), wall_temperature_name(temperature_name ? temperature_name : ""),
              charge_deposited(q, {accumulator{}}) {}

        template <typename Get>
        bool update(Get&& get) {
            double value = wall_temperature;
            if (wall_temperature_name.empty() || !get(wall_temperature_name.c_str(), value) || value == wall_temperature) return false;
            wall_temperature = value;
            return true;
        }

        accumulator_ext::entry collected(std::size_t population) const { return entry_of(charge_deposited, population); }
        void reset(std::size_t population) { zero_entry(charge_deposited, population); }

        struct acc_type {
            int diffuse_policy;
            double wall_temperature;
            device_array<accumulator>::acc_type deposited;
        };
        acc_type get_access(sycl::handler& h) const { return {diffuse_policy, wall_temperature, charge_deposited.get_access(h)}; }
    };

    template <typename Particle> class downstream_material {
    public:
        std::string voltage_threshold_name;             // the double behind it, or none
        double voltage_threshold;                       // Potential difference that needs to be overcome
        device_array<accumulator> charge_left;          // for each population: the charge that went out

        downstream_material(const sycl::queue& q, double voltage, const char* voltage_name = nullptr)
            : voltage_threshold(voltage), voltage_threshold_name(voltage_name ? voltage_name : ""), charge_left(q, {accumulator{}}) {}

        template <typename Get>
        bool update(Get&& get) {
            double value = voltage_threshold;
            if (voltage_threshold_name.empty() || !get(voltage_threshold_name.c_str(), value) || value == voltage_threshold) return false;
            voltage_threshold = value;
            return true;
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

        template <typename Get> bool update(Get&&) { return false; }

        accumulator_ext::entry collected(std::size_t population) const { return entry_of(took, population); }
        void reset(std::size_t population) { zero_entry(took, population); }

        struct acc_type { device_array<accumulator_ext>::acc_type took; };
        acc_type get_access(sycl::handler& h) const { return {took.get_access(h)}; }
    };

    template <typename Particle> class transparent_count_material {
    public:
        device_array<accumulator_ext> saw;

        transparent_count_material(const sycl::queue& q) : saw(q, {accumulator_ext{}}) {}

        template <typename Get> bool update(Get&&) { return false; }

        accumulator_ext::entry collected(std::size_t population) const { return entry_of(saw, population); }
        void reset(std::size_t population) { zero_entry(saw, population); }

        struct acc_type { device_array<accumulator_ext>::acc_type saw; };
        acc_type get_access(sycl::handler& h) const { return {saw.get_access(h)}; }
    };

}

}

#endif
