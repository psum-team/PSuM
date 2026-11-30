#ifndef PSUM_RUNTIME_PARTICLE_VECTOR_MANAGER_HPP
#define PSUM_RUNTIME_PARTICLE_VECTOR_MANAGER_HPP

#include <psum/psum.hpp>
#include "family.hpp"
#include "family_manager.hpp"
#include "status.hpp"
#include "desc/particle_vector_desc.hpp"
#include <algorithm>
#include <array>
#include <filesystem>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace psum_runtime {

    using namespace psum::prelude;
    namespace pt = psum::property;   // this header stands on its own

    // the dimension of a particle type is that of its position
    template <typename Particle>
    inline constexpr int particle_dim_v = std::remove_reference_t<
        decltype(psum::tag::get<pt::position>(std::declval<Particle&>()))>::RowsAtCompileTime;

    template <typename Universe, int D>
    using particle_vector_entry = std::conditional_t<Universe::has_dim(D),
        type_list<keyed_type<D, std::vector<typename Universe::template particle<D>>>>, type_list<>>;
    template <typename Universe>
    struct particle_vector_family : type_list_cat<typename type_list_cat<particle_vector_entry<Universe, 1>,
                                                                      particle_vector_entry<Universe, 2>>::type,
                                              particle_vector_entry<Universe, 3>> {
        using base_list = typename type_list_cat<
            typename type_list_cat<particle_vector_entry<Universe, 1>, particle_vector_entry<Universe, 2>>::type,
            particle_vector_entry<Universe, 3>>::type;
    };

    // particle_vector_manager is parameterized by the universe: the particle
    // type it holds vectors of comes from it.
    template <typename Universe>
    class particle_vector_manager {
    public:
        using status = psum_status;

        particle_vector_manager(serialization::object_manager& mng) : vectors_(mng, "particle_vector") {}

        status report(failure& f, int code, const char* name) const { return vectors_.report(f, code, name); }

        // ---------------- query / access ----------------
        bool exists(const char* name) const { return vectors_.exists(name); }

        // fn(dim_constant, vector) on the vector under `name`, with the concrete dimension of the particles it holds
        template <typename F>
        status dispatch(const char* name, failure& f, F&& fn) {
            return vectors_.dispatch(name, f, [&](auto& v) {
                using particle = typename std::remove_cvref_t<decltype(v)>::value_type;
                return fn(std::integral_constant<int, particle_dim_v<particle>>{}, v);
            });
        }

        // ---------------- descriptor interface ----------------
        bool desc_get(const char* name, psum_obj_particle_vector_desc* out) const { return vectors_.desc_get(name, out); }
        status check(const psum_obj_particle_vector_desc& d) const { return vectors_.check(d); }
        status create(failure& f, psum_obj_particle_vector_desc* d) const { return vectors_.create(f, d); }

        // fn(vector) on an EMPTY vector of dimension `dim`, whichever type the family holds for it.
        template <typename F>
        status for_dim(failure& f, int dim, const char* name, F&& fn) const {
            status r = PSUM_OK;
            bool done = false;
            [&] <typename... Ts> (type_list<Ts...>) {
                ([&] {
                    if (!done && Ts::key == dim) {
                        r = status(fn(typename Ts::type{}));     // what fn says is what is reported
                        done = true;
                    }
                }(), ...);
            }(family_types_t<particle_vector_family<Universe>>{});
            if (done) return r;
            return report(f, PSUM_ERR_UNSUPPORTED, name);
        }

        // ---------------- the templates ----------------
        // export particle serialization format
        status template_particle(failure& f, int dim, const char* path) const {
            if (!path) return report(f, PSUM_ERR_ARG, "path");
            return for_dim(f, dim, path, [&](const auto& empty) -> status {
                using Particle = typename std::remove_cvref_t<decltype(empty)>::value_type;
                try {
                    serialization::mas_file fp(path, serialization::mas_file::replaceMode);
                    save(fp, "particle", Particle{});
                    return PSUM_OK;
                } catch (const std::exception&) {
                }
                return report_io_err(f, path, "the template file could not be written");
            });
        }
        status template_vector(failure& f, int dim, const char* path) const {
            if (!path) return report(f, PSUM_ERR_ARG, "path");
            return for_dim(f, dim, path, [&](const auto& empty) -> status {
                try {
                    serialization::mas_file fp(path, serialization::mas_file::replaceMode);
                    save(fp, "particles", empty);
                    return PSUM_OK;
                } catch (const std::exception&) {
                }
                return report_io_err(f, path, "the template file could not be written");
            });
        }

        // ---------------- the particles ----------------
        status count(failure& f, const char* name, size_t* out) {
            if (!name || !out) return report(f, PSUM_ERR_ARG, "name or out");
            return dispatch(name, f, [&](auto, auto& v) { *out = v.size(); return PSUM_OK; });
        }

        // ---------------- load by mas ----------------
        // A particle vector's file is the vector and nothing else: one block
        // per property a particle carries, named <name>.<property>.
        status load_mas(failure& f, const char* name, const char* path) {
            if (!name || !path) return report(f, PSUM_ERR_ARG, "name or path");
            return dispatch(name, f, [&](auto, auto& v) { return load_particle_vector(v, path, f); });
        }
        // the vector as such a file (a vector<P>), under its own name; the file is replaced
        status save_mas(failure& f, const char* name, const char* path) {
            if (!name || !path) return report(f, PSUM_ERR_ARG, "name or path");
            return dispatch(name, f, [&](auto, auto& v) { return save_particle_vector(v, name, path, f); });
        }

    private:
        family_manager<particle_vector_family<Universe>> vectors_;

        // a file the vector could not be made of, or written to: said with its name and the reason
        status report_io_err(failure& f, const char* path, const char* why) const {
            return f.report(PSUM_ERR_IO, std::string("the file '") + path + "': " + why);
        }

        // ---- what a file has to be, before anything is handed to the loader ----
        template <typename T> struct is_vector_type : std::false_type {};
        template <typename S, int R, int C, int O> struct is_vector_type<Eigen::Matrix<S, R, C, O>> : std::true_type {};
        template <typename T> struct block_tail { static constexpr std::array<uint64_t, 2> value{1, 1}; };
        template <typename S, int R, int C, int O> struct block_tail<Eigen::Matrix<S, R, C, O>> {
            static constexpr std::array<uint64_t, 2> value{uint64_t(R), uint64_t(C)};
        };

        template <typename T>
        static bool block_fits(const std::vector<uint64_t>& have, bool counted, uint64_t count) {
            const auto tail = block_tail<T>::value;
            if constexpr (is_vector_type<T>::value) {
                return counted ? have.size() == 3 && have[0] == count && have[1] == tail[0] && have[2] == tail[1]
                               : have.size() == 2 && have[0] == tail[0] && have[1] == tail[1];
            } else {
                return counted ? have.size() == 2 && have[0] == count && have[1] == 1
                               : have.size() == 2 && have[0] == 1 && have[1] == 1;
            }
        }

        template <typename Particle, size_t... I>
        static bool shapes_fit(std::index_sequence<I...>, const std::vector<std::vector<uint64_t>>& shapes, size_t lead) {
            if (lead >= shapes.size()) return false;
            const std::vector<uint64_t>& first = shapes[lead];
            const bool counted = first.size() == 3;
            if (!counted && first.size() != 2) return false;
            const uint64_t count = counted ? first[0] : 1;
            using properties = typename Particle::tuple_of_type;
            return (block_fits<std::tuple_element_t<I, properties>>(shapes[I], counted, count) && ...);
        }

        template <typename Particle>
        status load_particle_vector(std::vector<Particle>& v, const char* path, failure& f) {
            if (!std::filesystem::exists(path)) return report_io_err(f, path, "there is no such file");
            try {
                serialization::mas_file fp(path);
                const std::vector<std::string> properties = psum::tag::foundation::get_tag_name_vector<Particle>();
                const size_t lead = size_t(std::find(properties.begin(), properties.end(),
                                                      std::string(pt::position::tag_name)) - properties.begin());
                std::string name;
                std::vector<int> seen(properties.size(), 0);
                std::vector<std::vector<uint64_t>> shapes(properties.size());
                for (const auto& head : fp.getHeads()) {
                    const std::string& block = head.info.blockName;
                    const size_t dot = block.rfind('.');
                    const bool hooked = dot != std::string::npos && dot > 0 && dot + 1 < block.size();
                    const std::string property = hooked ? block.substr(dot + 1) : std::string();
                    const size_t p = hooked ? size_t(std::find(properties.begin(), properties.end(), property) - properties.begin())
                                            : properties.size();
                    if (p == properties.size())
                        return report_io_err(f, path, "a block of the file is not named <name>.<a property of this particle>");
                        // not <name>.<a property of this particle>
                    const std::string its_name = block.substr(0, dot);
                    if (!name.empty() && name != its_name)
                        return report_io_err(f, path, "the blocks of the file do not sit under one name");
                        // the block sits under another name
                    name = its_name;
                    seen[p]++;
                    shapes[p] = head.info.blockShape;
                }
                for (const int n : seen) if (n != 1)
                    return report_io_err(f, path, "a property of this particle is missing from the file, or is there twice");
                    // a property missing, or there twice
                if (!shapes_fit<Particle>(std::make_index_sequence<std::tuple_size_v<typename Particle::tuple_of_type>>{},shapes, lead))
                    return report_io_err(f, path, "a block of the file has another shape than one particle, or a vector of them, takes");
                    // of another shape than either form
                if (shapes[lead].size() == 3) {
                    std::vector<Particle> loaded;
                    load(fp, name, loaded);                                     // the standard load of a vector<P>
                    v.swap(loaded);
                } else {
                    Particle one{};                                             // the standard load of one P
                    load(fp, name, one);
                    v.assign(1, one);
                }
                return PSUM_OK;
            } catch (...) {              // whatever the loader throws: a file is never worth a process
            }
            return report_io_err(f, path, "the file could not be read as this particle vector");
        }

        template <typename Particle>
        status save_particle_vector(const std::vector<Particle>& v, const char* name, const char* path, failure& f) {
            try {
                serialization::mas_file fp(path, serialization::mas_file::replaceMode);
                save(fp, std::string(name), v);
                return PSUM_OK;
            } catch (...) {              // whatever the writer throws
            }
            return report_io_err(f, path, "the file could not be written");
        }
    };

    // particle vector desc  <->  the vector<particle<Dim>> family.
    // Declared after the manager: that one is a template, so its bodies are
    // compiled where they are used.
    template <typename Universe>
    struct desc_family_protocol<psum_obj_particle_vector_desc, particle_vector_family<Universe>> {
        using protocol = void;

        // the descriptor's TYPE invariant (dim) IS the family key
        static constexpr int key(const psum_obj_particle_vector_desc& d) { return d.dim; }

        template <typename Obj>
        static void extract(const Obj&, psum_obj_particle_vector_desc& d) {
            d.dim = particle_dim_v<typename Obj::value_type>;
        }

        // the dimension is the only invariant: the particles a vector holds
        // are its content, read and written at any time
        static equality equal(const psum_obj_particle_vector_desc& real, const psum_obj_particle_vector_desc& d) {
            return real.dim == d.dim ? equality::same : equality::type_diff;
        }

        // a new vector is empty: its particles come afterwards, from a file
        template <typename Obj>
        static void build(const psum_obj_particle_vector_desc&, Obj& v) { v.clear(); }
    };

} // namespace psum_runtime

#endif
