#ifndef PSUM_RUNTIME_MATERIAL_DATA_HPP
#define PSUM_RUNTIME_MATERIAL_DATA_HPP

#include <cstddef>
#include <utility>
#include <variant>
#include "psum_runtime/macros.h"
#include "physical_material.hpp"
#include "engine/family.hpp"

namespace psum_runtime {

namespace material {

    template <typename Particle>
    using material_kinds = type_list<keyed_type<PSUM_MATERIAL_CONDUCTOR, conductor_material<Particle>>,
                                        keyed_type<PSUM_MATERIAL_DIELECTRIC, dielectric_material<Particle, 2>>,
                                        keyed_type<PSUM_MATERIAL_DIELECTRIC, dielectric_material<Particle, 3>>,
                                        keyed_type<PSUM_MATERIAL_DOWNSTREAM, downstream_material<Particle>>,
                                        keyed_type<PSUM_MATERIAL_COUNT, count_material<Particle>>,
                                        keyed_type<PSUM_MATERIAL_TRANSPARENT_COUNT, transparent_count_material<Particle>>,
                                        keyed_type<PSUM_MATERIAL_RECORD, record_material<Particle>>,
                                        keyed_type<PSUM_MATERIAL_TRANSPARENT_RECORD, transparent_record_material<Particle>>>;

    namespace kinds_detail {
        template <typename List> struct variant_of;
        template <typename... Ts> struct variant_of<type_list<Ts...>> { using type = std::variant<member_t<Ts>...>; };
        // the accessors of a family's members, together: what the set's table on the device keeps
        template <typename List> struct accs_of;
        template <typename... Ts> struct accs_of<type_list<Ts...>> { using type = std::variant<typename member_t<Ts>::acc_type...>; };
    }

    template <typename List>
    class variant_material {
        using members = typename kinds_detail::variant_of<List>::type;  // std::variant<the kinds' data>
        members data_;
    public:
        using acc_type = typename kinds_detail::accs_of<List>::type;    // std::variant<the kinds' accessors>

        template <typename Member>
        variant_material(Member&& content) : data_(std::move(content)) {}
        template <typename Member> Member* get_if() { return std::get_if<Member>(&data_); }
        template <typename Member> const Member* get_if() const { return std::get_if<Member>(&data_); }

        // in a command group: the accessor of whichever kind it is
        acc_type get_access(sycl::handler& h) const {
            return std::visit([&](const auto& content) -> acc_type { return content.get_access(h); }, data_);
        }

        // on the host: what the kind kept for a population, and that entry zeroed
        accumulator_ext::entry collected(std::size_t population) const {
            return std::visit([&](const auto& content) { return content.collected(population); }, data_);
        }
        void reset(std::size_t population) {
            std::visit([&](auto& content) { content.reset(population); }, data_);
        }
        // on the host: the parameters the kind keeps behind names, as the doubles stand now
        template <typename Get>
        void update(Get&& get) {
            std::visit([&](auto& content) { content.update(get); }, data_);
        }
    };

    
    template <typename Particle>
    conductor_material<Particle> make_conductor(const sycl::queue& q, int diffuse_policy = PSUM_DIFFUSE_KEEP_SPEED, double wall_temperature = 273.15,
                                               const char* wall_temperature_name = nullptr) {
        return conductor_material<Particle>(q, diffuse_policy, wall_temperature, wall_temperature_name);
    }
    template <typename Particle, int G>
    dielectric_material<Particle, G> make_dielectric(const sycl::queue& q, int diffuse_policy = PSUM_DIFFUSE_KEEP_SPEED, double wall_temperature = 273.15,
                                                 const char* wall_temperature_name = nullptr, const char* deposit_field_name = nullptr) {
        return dielectric_material<Particle, G>(q, diffuse_policy, wall_temperature, wall_temperature_name, deposit_field_name);
    }
    template <typename Particle>
    downstream_material<Particle> make_downstream(const sycl::queue& q, double voltage_threshold, const char* voltage_threshold_name = nullptr) {
        return downstream_material<Particle>(q, voltage_threshold, voltage_threshold_name);
    }
    template <typename Particle>
    count_material<Particle> make_count(const sycl::queue& q) { return count_material<Particle>(q); }
    template <typename Particle>
    transparent_count_material<Particle> make_transparent_count(const sycl::queue& q) { return transparent_count_material<Particle>(q); }
    template <typename Particle>
    record_material<Particle> make_record(const sycl::queue& q) { return record_material<Particle>(q); }
    template <typename Particle>
    transparent_record_material<Particle> make_transparent_record(const sycl::queue& q) { return transparent_record_material<Particle>(q); }

    template <typename Particle>
    using material_data = variant_material<material_kinds<Particle>>;

}

}

#endif
