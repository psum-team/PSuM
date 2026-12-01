#ifndef PSUM_RUNTIME_FIELD_MANAGER_HPP
#define PSUM_RUNTIME_FIELD_MANAGER_HPP

#include <psum/psum.hpp>
#include "engine/family_manager.hpp"
#include <fstream>
#include "engine/families.hpp"
#include "managers/grid_manager.hpp"
#include "psum_runtime/desc/field_desc.hpp"
#include "psum_runtime/macros.h"
#include <cstddef>
#include <unordered_map>
#include <string>

namespace psum_runtime {

    using namespace psum::prelude;

    // field_manager is parameterized by the universe
    // Universe::enable_float_fields will determine if float fields are enabled.
    template <typename Universe>
    class field_manager {
    public:
        using status = psum_status;
        using family = field_family<Universe>;

        // which window does a family member belong to?
        template <typename T>
        struct is_host_field : std::false_type {};
        template <int Dim, int QS, typename Scalar>
        struct is_host_field<host_field_t<Dim, QS, Scalar>> : std::true_type {};
        template <typename T>
        struct is_device_field : std::bool_constant<!is_host_field<T>::value> {};

        field_manager(serialization::object_manager& mng, sycl::queue& q, grid_manager<Universe>& grids)
            : q_(q), grids_(grids), fields_(mng, "field") {}

        // what the field family says of `code` about the object `name` (family_manager::report)
        status report(failure& f, int code, const char* info) const { return fields_.report(f, code, info); }
        // ---------------- query / access ----------------

        bool exists(const char* name) const { return fields_.exists(name); }

        template <typename F>
        status dispatch_field(const char* name, failure& f, F&& fn) {
            return fields_.template dispatch_if<is_device_field>(name, f, std::forward<F>(fn));
        }
        template <typename F>
        status dispatch_host_field(const char* name, failure& f, F&& fn) {
            return fields_.template dispatch_if<is_host_field>(name, f, std::forward<F>(fn));
        }
        // the field into the file, under its own name
        status save_mas(failure& f, const psum_obj_field_desc* d, const char* path) {
            status code = PSUM_OK;
            const bool found = find_any_field(d->name, [&](auto& fld, auto) {
                try {
                    serialization::mas_file fp(path, serialization::mas_file::replaceMode);
                    save(fp, d->name, fld);
                } catch (const std::exception&) {
                    code = f.report(PSUM_ERR_IO, std::string("the file '") + path + "': the file cannot be written");
                }
            });
            return found ? code : report(f, PSUM_ERR_NOT_FOUND, d->name);
        }
        status load_mas(failure& f, const psum_obj_field_desc* d, const char* path) {
            status code = PSUM_OK;
            const bool found = find_any_field(d->name, [&](auto& fld, auto) {
                bool replacing = false;
                try {
                    serialization::mas_file fp(path, serialization::mas_file::quickMode);   // a missing file is refused here
                    replacing = true;   // the file is open: a failure from here on may leave it damaged
                    load(fp, d->name, fld);
                } catch (const std::exception&) {
                    const std::string unreadable = std::string("the file '") + path + "': the file cannot be read";
                    code = f.report(PSUM_ERR_IO, unreadable + (replacing ? std::string("; the data of the field '") + d->name + "' may be damaged" : ""));
                    return;
                }
                using Protocol = desc_family_protocol<psum_obj_field_desc, family>;
                psum_obj_field_desc real{};
                Protocol::extract(fld, real);
                const equality verdict = Protocol::equal(real, *d);
                if (verdict != equality::same)
                    code = report(f, verdict == equality::type_diff ? PSUM_ERR_CONFLICT_TYPE : PSUM_ERR_CONFLICT_VALUE, d->name);
            });
            return found ? code : report(f, PSUM_ERR_NOT_FOUND, d->name);
        }
        // the field as a plot file, the way the library writes it (a file it cannot open, it only complains about)
        status plot(failure& f, const char* name, const char* path, const char* variable_names, double time) {
            const std::string unwritable = std::string("the file '") + path + "': the file cannot be written";
            status code = PSUM_OK;
            const bool found = find_any_field(name, [&](auto& fld, auto) {
                std::ofstream probe(path);
                if (!probe) { code = f.report(PSUM_ERR_IO, unwritable); return; }
                try {
                    fld.plot(path, variable_names && *variable_names ? variable_names : "_not_defined_", time);
                } catch (const std::exception&) {
                    code = f.report(PSUM_ERR_IO, unwritable);
                }
            });
            return found ? code : report(f, PSUM_ERR_NOT_FOUND, name);
        }
        template <typename F>
        bool find_any_field(const char* name, F&& fn) const {
            return fields_.find(name, std::forward<F>(fn));
        }

        // ---------------- descriptor interface ----------------

        bool desc_get(const char* name, psum_obj_field_desc* out) const {
            return fields_.desc_get(name, out);
        }
        status check(const psum_obj_field_desc& d) const { return fields_.check(d); }

        status create(failure& f, psum_obj_field_desc* d, const psum_obj_grid_desc* grid) {
            if (!d || !d->name || !grid || !grid->name) return report(f, PSUM_ERR_ARG, "d, d.name or grid");
            const int verdict = grids_.check(*grid);
            if (verdict != PSUM_ERR_EXISTS) return grids_.report(f, verdict, grid->name);
            const char* const grid_name = grid->name;
            psum_obj_grid_desc g = *grid;
            if (d->dim != 0 && d->dim != g.dim) return report(f, PSUM_ERR_ARG, d->name);
            d->dim = g.dim;                       // the grid decides the rest
            for (int i = 0; i < g.dim; i++) {
                d->lower[i] = g.lower[i];
                d->upper[i] = g.upper[i];
                d->node_counts[i] = g.node_count[i] + 1;
            }
            return fields_.create(f, d,
                // resolver handed to the protocol: the grid of the given dim
                [&](auto dim_constant) -> auto& {
                    constexpr int N = decltype(dim_constant)::value;
                    return grids_.template get<N>(grid_name);
                },
                q_);
        }

    private:
        sycl::queue& q_;
        // the object_manager is reached ONLY through these families
        grid_manager<Universe>& grids_;                 // grids belong to the grid manager
        family_manager<family> fields_;   // device AND host fields, one name space

    };

    // field desc  <->  the field family
    template <typename Universe>
    struct desc_family_protocol<psum_obj_field_desc, field_family<Universe>> {
        using protocol = void;
        using FM = field_manager<Universe>;

        // the descriptor's TYPE invariants ARE the family key
        static constexpr field_key key(const psum_obj_field_desc& d) {
            return field_key{d.dim, d.quantity_size, d.scalar_kind, d.on_device != 0};
        }

        template <typename Obj>
        static void extract(const Obj& f, psum_obj_field_desc& d) {
            constexpr int N = Obj::Dimension;
            auto& g = f.getGrid();
            d.dim = N;
            d.quantity_size = Obj::QuantitySize;
            d.scalar_kind = std::is_same_v<typename Obj::Scalar, float> ? PSUM_SCALAR_FLOAT : PSUM_SCALAR_DOUBLE;
            d.on_device = std::is_same_v<Obj, host_field_t<
                                   N, Obj::QuantitySize, typename Obj::Scalar>> ? 0 : 1;
            [&]<int... D>(std::integer_sequence<int, D...>) {
                ((d.node_counts[D] = g.template numCells<D>() + 1), ...);
                ((d.lower[D] = g.template lowerBound<D>()), ...);
                ((d.upper[D] = g.template upperBound<D>()), ...);
            }(std::make_integer_sequence<int, N>{});
        }

        static equality equal(const psum_obj_field_desc& real, const psum_obj_field_desc& d) {
            if (real.dim != d.dim || real.on_device != d.on_device
                || real.quantity_size != d.quantity_size || real.scalar_kind != d.scalar_kind)
                return equality::type_diff;
            for (int i = 0; i < d.dim; i++)
                if (real.node_counts[i] != d.node_counts[i] || real.lower[i] != d.lower[i]
                    || real.upper[i] != d.upper[i]) return equality::value_diff;
            return equality::same;
        }

        // A field needs its grid to be constructed.
        // grid_of(std::integral_constant<int, Dim>) must return the
        // simple_grid<Dim>& the field is to live on (it has already verified
        // that the named grid exists and has this dim). 
        template <typename Obj, typename GridOf>
        static void build(const psum_obj_field_desc& d, GridOf&& grid_of, sycl::queue& q, Obj& f) {
            constexpr int N = Obj::Dimension;
            using Scalar = typename Obj::Scalar;
            auto& g = grid_of(std::integral_constant<int, N>{});
            if constexpr (std::is_same_v<Obj, host_field_t<N, Obj::QuantitySize, Scalar>>)
                f = Obj(g);
            else
                f = Obj(q, g);
        }
    };

} // namespace psum_runtime

#endif
