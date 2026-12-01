#ifndef PSUM_RUNTIME_SCALAR_MANAGER_HPP
#define PSUM_RUNTIME_SCALAR_MANAGER_HPP

#include <psum/psum.hpp>
#include "engine/family_manager.hpp"
#include "psum_runtime/desc/scalar_desc.hpp"
#include <string>
#include <type_traits>

namespace psum_runtime {

    using namespace psum::prelude;

    using scalar_types = type_list<keyed_type<PSUM_SCALAR_INT, int>,
                                   keyed_type<PSUM_SCALAR_DOUBLE, double>,
                                   keyed_type<PSUM_SCALAR_FLOAT, float>,
                                   keyed_type<PSUM_SCALAR_INT64, int64_t>,
                                   keyed_type<PSUM_SCALAR_UINT64, uint64_t>,
                                   keyed_type<PSUM_SCALAR_UINT32, uint32_t>,
                                   keyed_type<PSUM_SCALAR_INT16, int16_t>,
                                   keyed_type<PSUM_SCALAR_UINT16, uint16_t>,
                                   keyed_type<PSUM_SCALAR_INT8, int8_t>,
                                   keyed_type<PSUM_SCALAR_UINT8, uint8_t>,
                                   keyed_type<PSUM_SCALAR_BOOL, bool>,
                                   keyed_type<PSUM_SCALAR_CHAR, char>>;
    struct scalar_family : scalar_types {
        using base_list = scalar_types;
    };

    // each type of the family: its kind, and the member of psum_scalar_value
    // that holds it
    template <typename T> struct scalar_traits;
    template <> struct scalar_traits<double>   { static constexpr int kind = PSUM_SCALAR_DOUBLE;  static constexpr double   psum_scalar_value::*member = &psum_scalar_value::f64; };
    template <> struct scalar_traits<float>    { static constexpr int kind = PSUM_SCALAR_FLOAT;   static constexpr float    psum_scalar_value::*member = &psum_scalar_value::f32; };
    template <> struct scalar_traits<int>      { static constexpr int kind = PSUM_SCALAR_INT;     static constexpr int      psum_scalar_value::*member = &psum_scalar_value::i32; };
    template <> struct scalar_traits<int64_t>  { static constexpr int kind = PSUM_SCALAR_INT64;   static constexpr int64_t  psum_scalar_value::*member = &psum_scalar_value::i64; };
    template <> struct scalar_traits<uint64_t> { static constexpr int kind = PSUM_SCALAR_UINT64;  static constexpr uint64_t psum_scalar_value::*member = &psum_scalar_value::u64; };
    template <> struct scalar_traits<uint32_t> { static constexpr int kind = PSUM_SCALAR_UINT32;  static constexpr uint32_t psum_scalar_value::*member = &psum_scalar_value::u32; };
    template <> struct scalar_traits<int16_t>  { static constexpr int kind = PSUM_SCALAR_INT16;   static constexpr int16_t  psum_scalar_value::*member = &psum_scalar_value::i16; };
    template <> struct scalar_traits<uint16_t> { static constexpr int kind = PSUM_SCALAR_UINT16;  static constexpr uint16_t psum_scalar_value::*member = &psum_scalar_value::u16; };
    template <> struct scalar_traits<int8_t>   { static constexpr int kind = PSUM_SCALAR_INT8;    static constexpr int8_t   psum_scalar_value::*member = &psum_scalar_value::i8; };
    template <> struct scalar_traits<uint8_t>  { static constexpr int kind = PSUM_SCALAR_UINT8;   static constexpr uint8_t  psum_scalar_value::*member = &psum_scalar_value::u8; };
    template <> struct scalar_traits<bool>     { static constexpr int kind = PSUM_SCALAR_BOOL;    static constexpr int      psum_scalar_value::*member = &psum_scalar_value::b; };
    template <> struct scalar_traits<char>     { static constexpr int kind = PSUM_SCALAR_CHAR;    static constexpr char     psum_scalar_value::*member = &psum_scalar_value::c; };

    // scalar desc  <->  the family. Declared before the manager: the manager
    // is not a template, so its bodies are compiled where they stand.
    template <>
    struct desc_family_protocol<psum_obj_scalar_desc, scalar_family> {
        using protocol = void;

        // the descriptor's TYPE invariant (kind) IS the family key
        static constexpr int key(const psum_obj_scalar_desc& d) { return d.kind; }

        template <typename Obj>
        static void extract(const Obj&, psum_obj_scalar_desc& d) { d.kind = scalar_traits<Obj>::kind; }

        // the kind is the only invariant: two scalars of one kind under one
        // name are the same scalar, whatever value it holds
        static equality equal(const psum_obj_scalar_desc& real, const psum_obj_scalar_desc& d) {
            return real.kind == d.kind ? equality::same : equality::type_diff;
        }

        // a new scalar starts at 0: the value is set afterwards, if at all
        template <typename Obj>
        static void build(const psum_obj_scalar_desc&, Obj& s) { s = Obj(); }
    };

    class scalar_manager {
    public:
        using status = psum_status;
        using family = scalar_family;

        scalar_manager(serialization::object_manager& mng) : scalars_(mng, "scalar") {}

        status report(failure& f, int code, const char* name) const { return scalars_.report(f, code, name); }
        
        // ---------------- query / access ----------------
        bool exists(const char* name) const { return scalars_.exists(name); }

        // ---------------- descriptor interface ----------------
        // the kind of the scalar under `name`; false when absent
        bool desc_get(const char* name, psum_obj_scalar_desc* out) const {
            return scalars_.desc_get(name, out);
        }

        // authenticity of d against what the family holds
        status check(const psum_obj_scalar_desc& d) const { return scalars_.check(d); }

        // create the scalar d describes IF none exists under its name
        status create(failure& f, psum_obj_scalar_desc* d) const { return scalars_.create(f, d); }

        // ---------------- the value ----------------
        // the value under `name`, of a scalar of kind T
        template <typename T>
        status get(failure& f, const char* name, T& out) const {
            if (!holds<T>(name)) return not_of_that_kind(f, name);
            out = scalars_.template get<T>(name);
            return PSUM_OK;
        }
        // write the value under `name`. The scalar has to exist and be of kind T
        template <typename T>
        status set(failure& f, const char* name, T value) const {
            if (!holds<T>(name)) return not_of_that_kind(f, name);
            scalars_.template get<T>(name) = value;
            return PSUM_OK;
        }
        // the value under `name`, of whatever kind: in the member of its
        // kind, every other member 0
        status get_any(failure& f, const char* name, psum_scalar_value& out) const {
            if (!name) return report(f, PSUM_ERR_ARG, "name");
            psum_scalar_value v{};
            if (scalars_.find(name, [&](const auto& s, auto) {
                    using T = std::remove_cvref_t<decltype(s)>;
                    v.*(scalar_traits<T>::member) = s;
                })) {
                out = v;
                return PSUM_OK;
            }
            return not_of_that_kind(f, name);
        }
        // write the value under `name` from the member of its kind. The scalar has to exist
        status set_any(failure& f, const char* name, const psum_scalar_value& value) const {
            if (!name) return report(f, PSUM_ERR_ARG, "name");
            if (scalars_.find(name, [&](auto& s, auto) {
                    using T = std::remove_cvref_t<decltype(s)>;
                    s = value.*(scalar_traits<T>::member);
                })) return PSUM_OK;
            return not_of_that_kind(f, name);
        }

    private:
        family_manager<family> scalars_;

        // a scalar of kind T under `name`; the family's get<T> throws without one
        template <typename T>
        bool holds(const char* name) const {
            psum_obj_scalar_desc d{};
            return scalars_.desc_get(name, &d) && d.kind == scalar_traits<T>::kind;
        }
        // no scalar under `name`, or one of the other kind: said with the name
        status not_of_that_kind(failure& f, const char* name) const {
            return report(f, scalars_.exists(name) ? PSUM_ERR_CONFLICT_TYPE : PSUM_ERR_NOT_FOUND, name);
        }
    };

} // namespace psum_runtime

#endif
