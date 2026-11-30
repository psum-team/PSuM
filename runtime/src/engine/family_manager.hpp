#ifndef PSUM_RUNTIME_FAMILY_MANAGER_HPP
#define PSUM_RUNTIME_FAMILY_MANAGER_HPP

#include <psum/psum.hpp>
#include "engine/family.hpp"
#include "psum_runtime/status.hpp"
#include "engine/failure.hpp"
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <cstddef>
#include <utility>
#include <vector>

namespace psum_runtime {

    using namespace psum::prelude;

    template <typename Desc, typename Family>
    struct desc_family_protocol;          // not defined: opt-in per (Desc, Family)

    template <typename Desc, typename Family>
    concept descriptor_of = requires { typename desc_family_protocol<Desc, Family>::protocol; };

    // what a protocol's equal(real, d) reports
    enum class equality : int { same = 0, type_diff = 1, value_diff = 2 };


    template <typename Family>
    class family_manager {
        serialization::object_manager& mng_;
        const char* const family_;     // the family name reported
        mutable std::unordered_set<std::string> resolved_;   // the names looked up with success: the file is not asked for them again

        // what a code means, in words; its name for one without words of its own
        inline static const char* meaning_of(int code) {
            switch (code) {
                case PSUM_ERR_ARG: return "invalid argument";
                case PSUM_ERR_NOT_FOUND: return "no such object";
                case PSUM_ERR_UNSUPPORTED: return "no such type in this build";
                case PSUM_ERR_OVERFLOW: return "capacity exceeded";
                case PSUM_ERR_EXISTS: return "an identical object exists";
                case PSUM_ERR_CONFLICT_TYPE: return "an object with other TYPE invariants exists";
                case PSUM_ERR_CONFLICT_VALUE: return "an object with other VALUE invariants exists";
                default: return psum_status_name(code);
            }
        }

    public:

        using status = psum_status;

        status report(failure& f, int code, const char* name) const {
            if (code == PSUM_OK)
                return PSUM_OK;
            const std::string about = std::string(" in ") + family_ + " about " + (name ? name : "(no name)");
            if (f.code == PSUM_OK) // it was used to be no-failure but failed just now
                return f.report(status(code), std::string(meaning_of(code)) + about);
            else // an error has occured and a new error occured just now
                return f.note("+ " + std::string(psum_status_name(code)) + about);
        }

        using family = Family;                 // the protocol key
        using types = family_types_t<Family>;   // the entries
        static_assert(!std::is_same_v<types, type_list<>>, "a family manager needs at least one type");
        // every entry is keyed_type<Key, T> ...
        static_assert([] <typename... Ts> (type_list<Ts...>) {
            return (is_keyed<Ts> && ...);
        }(types{}), "a family must consist of keyed_type<Key, T> entries only");
        // ... and no two of them share a key (see no_duplicate_keys)
        static_assert(no_duplicate_keys<types>, "duplicate key in the family");
        static constexpr std::size_t size = [] {
            return [] <typename... Ts> (type_list<Ts...>) { return sizeof...(Ts); }(types{});
        }();

        // family: the name the family goes by in its verdicts
        family_manager(serialization::object_manager& mng, const char* family)
            : mng_(mng), family_(family) {}

        // ---------------- query ----------------
        // does ANY type of the family manage an object under `name`?
        bool exists(const char* name) const {
            if (!name) return false;
            bool found = false;
            [&] <typename... Ts> (type_list<Ts...>, bool ask_file) {
                ([&] { if (!found) found = mng_.template contains<member_t<Ts>>(name); }(), ...);
                if (ask_file) ([&] { if (!found) found = mng_.template available_in_file<member_t<Ts>>(name); }(), ...);
            }(types{}, !resolved_.count(name));
            return found;
        }

        // ---------------- object access ----------------
        // hand the family member that exists under `name` to fn(obj).
        template <typename F>
        bool find(const char* name, F&& fn) const {
            if (!name) return false;
            bool found = false;
            [&] <typename... Ts> (type_list<Ts...>, bool ask_file) {
                ([&] {
                    if (found || !mng_.template contains<member_t<Ts>>(name)) return;
                    fn(mng_.template obj<member_t<Ts>>(name), entry_tag<Ts>{});
                    found = true;
                }(), ...);
                if (ask_file)
                ([&] {
                    if (found || !mng_.template available_in_file<member_t<Ts>>(name)) return;
                    fn(mng_.template obj<member_t<Ts>>(name), entry_tag<Ts>{});
                    found = true;
                }(), ...);
            }(types{}, !resolved_.count(name));
            if (found) resolved_.insert(name);
            return found;
        }
        // dispatch: run fn(obj) on the family member that exists under `name` and return its result.
        template <typename F>
        status dispatch(const char* name, failure& f, F&& fn) const {
            if (!name) return report(f, PSUM_ERR_ARG, "name parameter");
            status r = PSUM_ERR_NOT_FOUND;
            find(name, [&](auto& obj, auto) { r = status(fn(obj)); });
            return report(f, r, name);
        }
        // the same, restricted to the family members whose TYPE satisfies Pred<T>::value
        template <template <typename> class Pred, typename F>
        status dispatch_if(const char* name, failure& f, F&& fn) const {
            if (!name) return report(f, PSUM_ERR_ARG, "name parameter");
            status r = PSUM_ERR_NOT_FOUND;
            bool done = false;
            [&] <typename... Ts> (type_list<Ts...>, bool ask_file) {
                ([&] {
                    // the filter must be constexpr: a member the predicate
                    // rejects is never even instantiated, so fn is never
                    // compiled against a type it was not written for
                    if constexpr (Pred<member_t<Ts>>::value) {
                        if (done || !mng_.template contains<member_t<Ts>>(name)) return;
                        r = status(fn(mng_.template obj<member_t<Ts>>(name)));
                        done = true;
                    }
                }(), ...);
                if (ask_file)
                ([&] {
                    if constexpr (Pred<member_t<Ts>>::value) {            // then the file the manager is bound to
                        if (done || !mng_.template available_in_file<member_t<Ts>>(name)) return;
                        r = status(fn(mng_.template obj<member_t<Ts>>(name)));
                        done = true;
                    }
                }(), ...);
            }(types{}, !resolved_.count(name));
            if (done) resolved_.insert(name);
            if (done) return report(f, r, name);
            return report(f, PSUM_ERR_NOT_FOUND, name);   // no member of the window under the name
        }
        // the object of EXACTLY type T under `name`; throws when the family does not hold it (never creates)
        template <typename T>
        T& get(const char* name) const {
            static_assert(family_member<Family, T>, "get<T>: T is not one of this family's types");
            if (!name || !(mng_.template contains<T>(name)
                           || (!resolved_.count(name) && mng_.template available_in_file<T>(name))))
                throw std::runtime_error(std::string("family_manager: no object named '")
                                         + (name ? name : "") + "' of the requested type");
            resolved_.insert(name);
            return mng_.template obj<T>(name);
        }

        // ---------------- descriptor protocol ----------------

        // TYPE + VALUE invariants of the object under `name` (or NOT_FOUND-like
        // false when the family does not hold it). Never creates.
        template <descriptor_of<Family> Desc>
        bool desc_get(const char* name, Desc* out) const {
            using Protocol = desc_family_protocol<Desc, Family>;
            if (!name || !out) return false;
            Desc d = *out;
            d.name = name;
            const bool found = find(name, [&](const auto& obj, auto) { Protocol::extract(obj, d); });
            if (found) *out = d;
            return found;
        }

        // Authenticity of a descriptor against what the family holds:
        //   PSUM_ERR_NOT_FOUND      no object under that name
        //   PSUM_ERR_EXISTS         an object exists and matches d exactly
        //   PSUM_ERR_CONFLICT_TYPE  an object exists, its TYPE invariants differ
        //   PSUM_ERR_CONFLICT_VALUE TYPE invariants equal, VALUE invariants differ
        template <descriptor_of<Family> Desc>
        status check(const Desc& d) const {
            using Protocol = desc_family_protocol<Desc, Family>;
            Desc real = {};
            if (!desc_get(d.name, &real)) return PSUM_ERR_NOT_FOUND;
            switch (Protocol::equal(real, d)) {
                case equality::same:      return PSUM_ERR_EXISTS;
                case equality::type_diff: return PSUM_ERR_CONFLICT_TYPE;
                case equality::value_diff: return PSUM_ERR_CONFLICT_VALUE;
            }
            return PSUM_ERR_CONFLICT_TYPE;
        }

        // judge d, create through the family only when absent.
        //
        // Returns the status of d AS PASSED IN: nothing (PSUM_OK) when it was created,
        // PSUM_ERR_EXISTS / PSUM_ERR_CONFLICT_* when an object already existed (d is made
        // authentic in every case, so a conflicting caller can read back
        // what the real object is like).
        template <descriptor_of<Family> Desc, typename... Args>
        status create(failure& f, Desc* d, Args&&... args) const {
            using Protocol = desc_family_protocol<Desc, Family>;
            if (!d || !d->name) return report(f, PSUM_ERR_ARG, "invalid d or d.name");
            const status before = check(*d);
            if (before == PSUM_ERR_NOT_FOUND) {
                // the TYPE invariants pick the type: the protocol spells them
                // as the family's key, and the family is looked up by it
                const auto key = Protocol::key(*d);
                bool built = false;
                [&] <typename... Ts> (type_list<Ts...>) {
                    ([&] {
                        if (Ts::key == key) {
                            Protocol::build(*d, std::forward<Args>(args)..., mng_.template obj<member_t<Ts>>(d->name));
                            built = true;
                        }
                    }(), ...);
                }(types{});
                if (!built) return report(f, PSUM_ERR_UNSUPPORTED, d->name);   // no such type in this build
                desc_get(d->name, d);
                return PSUM_OK;
            }
            desc_get(d->name, d);   // d is now authentic
            return report(f, int(before), d->name);
        }

    };

} // namespace psum_runtime

#endif
