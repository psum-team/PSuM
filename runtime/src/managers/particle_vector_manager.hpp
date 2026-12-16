#ifndef PSUM_RUNTIME_PARTICLE_VECTOR_MANAGER_HPP
#define PSUM_RUNTIME_PARTICLE_VECTOR_MANAGER_HPP

#include <psum/psum.hpp>
#include "engine/family.hpp"
#include "engine/family_manager.hpp"
#include "psum_runtime/status.hpp"
#include "psum_runtime/desc/particle_vector_desc.hpp"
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

    // a particle vector is a std::vector<P> on the host or a device_vector<P> on the device
    template <typename T> struct is_device_vector : std::false_type {};
    template <typename T> struct is_device_vector<psum::particle_container::device_vector<T>> : std::true_type {};

    // the array of `out` / `in` that asks for a property these particles do not carry, or null when there is none
    template <typename Particle, typename Io>
    inline const char* unbound_property(const Io& io) {
        if (io.mass && !Particle::template contains<pt::mass>()) return "mass";
        if (io.charge && !Particle::template contains<pt::charge>()) return "charge";
        if (io.weight && !Particle::template contains<pt::weight>()) return "weight";
        if (io.random_seed && !Particle::template contains<pt::random_seed>()) return "random_seed";
        return nullptr;
    }

    // when count > 0, the required array that `in` left NULL, or null when complete
    template <typename Particle>
    inline const char* missing_import_property(const psum_particles_import& in) {
        if (in.count == 0) return nullptr;
        if (!in.pos) return "pos";
        if (!in.vel) return "vel";
        if constexpr (Particle::template contains<pt::mass>()) { if (!in.mass) return "mass"; }
        if constexpr (Particle::template contains<pt::charge>()) { if (!in.charge) return "charge"; }
        if constexpr (Particle::template contains<pt::weight>()) { if (!in.weight) return "weight"; }
        if constexpr (Particle::template contains<pt::random_seed>()) { if (!in.random_seed) return "random_seed"; }
        return nullptr;
    }

    template <typename Particle>
    inline std::vector<Particle> build_particles(const psum_particles_import& in) {
        constexpr int dim = particle_dim_v<Particle>;
        std::vector<Particle> out(in.count);
        for (size_t k = 0; k < in.count; k++) {
            for (int i = 0; i < dim; i++) {
                psum::tag::get<pt::position>(out[k])[i] = in.pos[k * dim + i];
                psum::tag::get<pt::velocity>(out[k])[i] = in.vel[k * dim + i];
            }
            if constexpr (Particle::template contains<pt::mass>()) psum::tag::get<pt::mass>(out[k]) = in.mass[k];
            if constexpr (Particle::template contains<pt::charge>()) psum::tag::get<pt::charge>(out[k]) = in.charge[k];
            if constexpr (Particle::template contains<pt::weight>()) psum::tag::get<pt::weight>(out[k]) = in.weight[k];
            if constexpr (Particle::template contains<pt::random_seed>()) psum::tag::get<pt::random_seed>(out[k]) = in.random_seed[k];
        }
        return out;
    }

    // the particles of `host` that `valid` accepts, into the arrays of `out` that are not NULL; count and dim always
    template <typename Particle, typename Range, typename Valid>
    inline void export_particles(const Range& host, psum_particles_export& out, Valid&& valid) {
        constexpr int dim = particle_dim_v<Particle>;
        size_t k = 0;
        for (const auto& p : host) {
            if (!valid(p)) continue;
            for (int i = 0; i < dim; i++) {
                if (out.pos) out.pos[k * dim + i] = psum::tag::get<pt::position>(p)[i];
                if (out.vel) out.vel[k * dim + i] = psum::tag::get<pt::velocity>(p)[i];
            }
            if constexpr (Particle::template contains<pt::mass>()) { if (out.mass) out.mass[k] = psum::tag::get<pt::mass>(p); }
            if constexpr (Particle::template contains<pt::charge>()) { if (out.charge) out.charge[k] = psum::tag::get<pt::charge>(p); }
            if constexpr (Particle::template contains<pt::weight>()) { if (out.weight) out.weight[k] = psum::tag::get<pt::weight>(p); }
            if constexpr (Particle::template contains<pt::random_seed>()) { if (out.random_seed) out.random_seed[k] = psum::tag::get<pt::random_seed>(p); }
            k++;
        }
        out.count = k;
        out.dim = dim;
    }
    // the key of a family entry: twice the dimension of its particles, plus 1 for the device
    constexpr int vector_key_of(int dim, bool on_device) { return dim * 2 + (on_device ? 1 : 0); }
    template <int Dim, int OnDevice>
    inline constexpr int vector_key = vector_key_of(Dim, OnDevice != 0);

    template <typename Universe, int D>
    using particle_vector_entry = std::conditional_t<Universe::has_dim(D),
        type_list<keyed_type<vector_key<D, 0>, std::vector<typename Universe::template particle<D>>>,
                  keyed_type<vector_key<D, 1>, psum::particle_container::device_vector<typename Universe::template particle<D>>>>,
        type_list<>>;

    template <typename Universe>
    using particle_vector_list = typename type_list_cat<typename type_list_cat<particle_vector_entry<Universe, 1>,
                                                                                   particle_vector_entry<Universe, 2>>::type,
                                                           particle_vector_entry<Universe, 3>>::type;

    template <typename Universe>
    struct particle_vector_family : particle_vector_list<Universe> {
        using base_list = particle_vector_list<Universe>;
    };

    // particle_vector_manager is parameterized by the universe: the particle
    // type it holds vectors of comes from it.
    template <typename Universe>
    class particle_vector_manager {
    public:
        using status = psum_status;

        particle_vector_manager(serialization::object_manager& mng, sycl::queue& q)
            : q_(q), vectors_(mng, "particle_vector") {}

        status report(failure& f, int code, const char* name) const { return vectors_.report(f, code, name); }

        // ---------------- query / access ----------------
        bool exists(const char* name) const { return vectors_.exists(name); }

        // fn(dim_constant, vector) on the vector under `name`, with the concrete dimension of the
        // particles it holds. The vector is a std::vector<P> or a device_vector<P>: is_device_vector tells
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


        // fn(vector) on an EMPTY host vector of dimension `dim`, whichever type the family holds for it
        template <typename F>
        status for_dim(failure& f, int dim, const char* name, F&& fn) const {
            status r = PSUM_OK;
            bool done = false;
            [&] <typename... Ts> (type_list<Ts...>) {
                ([&] {
                    // the host entry of a dimension stands for both: a device_vector needs a queue to be made
                    if constexpr (!is_device_vector<typename Ts::type>::value) {
                        if (!done && Ts::key == vector_key_of(dim, false)) {
                            r = status(fn(typename Ts::type{}));
                            done = true;
                        }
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

        status clear(failure& f, const char* name) {
            if (!name) return report(f, PSUM_ERR_ARG, "name");
            return dispatch(name, f, [&](auto, auto& v) { v.clear(); return PSUM_OK; });
        }
        // the particles of a container (a std::vector<P> or a device_vector<P>) into `out`, those that `valid`
        // accepts; count and dim always (see psum_particles_export). A device vector that overflowed dropped
        // entries: said, not handed back truncated
        template <typename Vector, typename Valid>
        status export_vector(const Vector& v, psum_particles_export* out, Valid&& valid) const {
            using Particle = typename Vector::value_type;
            if constexpr (is_device_vector<std::remove_cvref_t<Vector>>::value) {
                if (v.overflowed()) {
                    out->count = v.capacity();
                    out->dim = particle_dim_v<Particle>;
                    return PSUM_ERR_OVERFLOW;
                }
            }
            if (out->pos || out->vel || out->mass || out->charge || out->weight || out->random_seed) {
                if constexpr (is_device_vector<std::remove_cvref_t<Vector>>::value) {
                    const auto host = v.to_host();
                    export_particles<Particle>(host, *out, std::forward<Valid>(valid));
                } else {
                    export_particles<Particle>(v, *out, std::forward<Valid>(valid));
                }
            } else {
                out->count = v.size();
                out->dim = particle_dim_v<Particle>;
            }
            return PSUM_OK;
        }
        // the vector named `name`, all of it
        status export_all(failure& f, const char* name, psum_particles_export* out) {
            if (!name || !out) return report(f, PSUM_ERR_ARG, "name or out");
            return dispatch(name, f, [&](auto, auto& v) { return export_vector(v, out, [](const auto&) { return true; }); });
        }

        status import_particles(failure& f, const char* name, const psum_particles_import& in) {
            if (!name) return report(f, PSUM_ERR_ARG, "name");
            return dispatch(name, f, [&](auto, auto& v) -> status {
                using Vector = std::remove_cvref_t<decltype(v)>;
                using Particle = typename Vector::value_type;
                if (in.count == 0) {
                    if constexpr (is_device_vector<Vector>::value) (void)v.size(); // may throw overflow here
                    return PSUM_OK;
                }
                std::vector<Particle> host = build_particles<Particle>(in);
                if constexpr (is_device_vector<Vector>::value) {
                    const size_t old = v.size();
                    v.resize(old + host.size());
                    q_.memcpy(v.data() + old, host.data(), host.size() * sizeof(Particle)).wait();
                } else {
                    v.insert(v.end(), host.begin(), host.end());
                }
                return PSUM_OK;
            });
        }

        // ---------------- load by mas ----------------
        // A particle vector's file is the vector and nothing else: one block
        // per property a particle carries, named <name>.<property>.
        status load_mas(failure& f, const char* name, const char* path) {
            if (!name || !path) return report(f, PSUM_ERR_ARG, "name or path");
            return dispatch(name, f, [&](auto, auto& v) { return load_particle_vector(v, name, path, f); });
        }
        // the vector as such a file (a vector<P>), under its own name; the file is replaced
        status save_mas(failure& f, const char* name, const char* path) {
            if (!name || !path) return report(f, PSUM_ERR_ARG, "name or path");
            return dispatch(name, f, [&](auto, auto& v) { return save_particle_vector(v, name, path, f); });
        }

    private:
        sycl::queue& q_;
        family_manager<particle_vector_family<Universe>> vectors_;

        // a file the vector could not be made of, or written to: said with its name and the reason
        status report_io_err(failure& f, const char* path, const char* why) const {
            return f.report(PSUM_ERR_IO, std::string("the file '") + path + "': " + why);
        }

        // the blocks of one particle: {dim, 1} for position and velocity, {1, 1} for the rest. The library's
        // single-particle load does not ask, and a wrong shape trips an Eigen assertion (this build has no NDEBUG)
        template <typename Particle>
        static bool one_particle_fits(serialization::mas_file& fp, const std::string& prefix) {
            const std::string at = prefix + ".";
            for (const auto& head : fp.getHeads()) {
                const std::string& block = head.info.blockName;
                if (block.compare(0, at.size(), at) != 0) return false;
                const std::string property = block.substr(at.size());
                const bool vector_member = property == pt::position::tag_name || property == pt::velocity::tag_name;
                const std::vector<uint64_t> want = vector_member ? std::vector<uint64_t>{uint64_t(particle_dim_v<Particle>), 1}
                                                                : std::vector<uint64_t>{1, 1};
                if (head.info.blockShape != want) return false;
            }
            return true;
        }

        template <typename Particle>
        status load_particle_vector(std::vector<Particle>& v, const char* name, const char* path, failure& f) {
            std::error_code ec;
            if (!std::filesystem::exists(path, ec)) return report_io_err(f, path, "there is no such file");
            try {
                serialization::mas_file fp(path, serialization::mas_file::quickMode);   // a missing file is refused, never made
                fp.readHead();
                const std::string first = fp.getHeads().empty() ? std::string() : fp.getHeads().front().info.blockName;
                const std::string prefix = first.substr(0, first.rfind('.'));   // the vector's own name, or a template's
                if (prefix != name && prefix != "particle" && prefix != "particles")
                    return f.report(PSUM_ERR_IO, std::string("the file '") + path + "': the blocks of the file are not under the name '" + name + "'");
                const bool one = prefix == "particle"                                            // the template with one particle to fill in
                              && !fp.getHeads().empty() && fp.getHeads().front().info.blockShape.size() == 2;
                if (one && !one_particle_fits<Particle>(fp, prefix))
                    return report_io_err(f, path, "a block of the file has another shape than one particle takes");
                if (one) {
                    Particle one_p{};
                    load(fp, prefix, one_p);
                    v.assign(1, one_p);
                } else {
                    std::vector<Particle> loaded;
                    load(fp, prefix, loaded);
                    v.swap(loaded);
                }
                return PSUM_OK;
            } catch (...) {              // whatever the loader throws: a file is never worth a process
            }
            return report_io_err(f, path, "the file could not be read as this particle vector");
        }

        template <typename Particle>
        status load_particle_vector(psum::particle_container::device_vector<Particle>& v, const char* name, const char* path, failure& f) {
            std::vector<Particle> loaded;
            const status r = load_particle_vector(loaded, name, path, f);
            if (r) return r;
            v = psum::particle_container::device_vector<Particle>(q_, loaded);
            v.reserve(loaded.size() * 1.2);
            return PSUM_OK;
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

        template <typename Particle>
        status save_particle_vector(const psum::particle_container::device_vector<Particle>& v, const char* name, const char* path, failure& f) {
            return save_particle_vector(v.to_host(), name, path, f);
        }
    };

    // particle vector desc  <->  the family of std::vector<P> and device_vector<P>.
    // Declared after the manager: that one is a template, so its bodies are
    // compiled where they are used.
    template <typename Universe>
    struct desc_family_protocol<psum_obj_particle_vector_desc, particle_vector_family<Universe>> {
        using protocol = void;

        // the descriptor's TYPE invariants (dim, on_device) ARE the family key
        static constexpr int key(const psum_obj_particle_vector_desc& d) { return vector_key_of(d.dim, d.on_device != 0); }

        template <typename Obj>
        static void extract(const Obj&, psum_obj_particle_vector_desc& d) {
            d.dim = particle_dim_v<typename Obj::value_type>;
            d.on_device = is_device_vector<Obj>::value ? 1 : 0;
        }

        // the dimension and the side are the invariants: the particles a vector
        // holds are its content, read and written at any time
        static equality equal(const psum_obj_particle_vector_desc& real, const psum_obj_particle_vector_desc& d) {
            if (real.dim != d.dim) return equality::type_diff;
            return (real.on_device != 0) == (d.on_device != 0) ? equality::same : equality::type_diff;
        }

        // a new vector is empty: its particles come afterwards, from a file
        template <typename Obj>
        static void build(const psum_obj_particle_vector_desc&, Obj& v) { v.clear(); }
    };

} // namespace psum_runtime

#endif
