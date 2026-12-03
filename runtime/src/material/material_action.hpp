#ifndef PSUM_PARTICLE_BOUNDARY_MATERIAL_ACTION_HPP
#define PSUM_PARTICLE_BOUNDARY_MATERIAL_ACTION_HPP

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <Eigen/Dense>
#include <sycl/sycl.hpp>
#include "tag/property.hpp"
#include "particle_container/validator.hpp"
#include "random/rand_functions.hpp"
#include "random/rander.hpp"

namespace psum_runtime {

// what one particle does on a wall: the moves of the runtime's material set. A runtime-only
// helper, not a library material: the library's basic_material_set stays as it is
namespace material_action {

    using namespace psum::tag;

    template <typename P>
    inline constexpr int position_dim() {
        using V = std::remove_cvref_t<decltype(psum::tag::get<psum::tag::property::position>(std::declval<P&>()))>;
        return int(V::SizeAtCompileTime);
    }
    template <typename P>
    inline constexpr int velocity_dim() {
        using V = std::remove_cvref_t<decltype(psum::tag::get<psum::tag::property::velocity>(std::declval<P&>()))>;
        return int(V::SizeAtCompileTime);
    }

    using Vec2 = Eigen::Matrix<double, 2, 1>;
    using Vec3 = Eigen::Matrix<double, 3, 1>;

    template <typename P>
    inline Eigen::Matrix<double, position_dim<P>(), 1> position_of(const P& p) {
        const auto& x = psum::tag::get<psum::tag::property::position>(p);
        Eigen::Matrix<double, position_dim<P>(), 1> out;
        for (int i = 0; i < position_dim<P>(); i++) out[i] = double(x[i]);
        return out;
    }
    template <typename P>
    inline Eigen::Matrix<double, velocity_dim<P>(), 1> velocity_of(const P& p) {
        const auto& v = psum::tag::get<psum::tag::property::velocity>(p);
        Eigen::Matrix<double, velocity_dim<P>(), 1> out;
        for (int i = 0; i < velocity_dim<P>(); i++) out[i] = double(v[i]);
        return out;
    }
    template <typename P>
    inline void set_position(P& p, const Eigen::Matrix<double, position_dim<P>(), 1>& x) {
        auto& dst = psum::tag::get<psum::tag::property::position>(p);
        for (int i = 0; i < position_dim<P>(); i++) dst[i] = typename std::remove_cvref_t<decltype(dst)>::Scalar(x[i]);
    }
    template <typename P>
    inline void set_velocity(P& p, const Eigen::Matrix<double, velocity_dim<P>(), 1>& v) {
        auto& dst = psum::tag::get<psum::tag::property::velocity>(p);
        for (int i = 0; i < velocity_dim<P>(); i++) dst[i] = typename std::remove_cvref_t<decltype(dst)>::Scalar(v[i]);
    }

    template <int D>
    inline Eigen::Matrix<double, D, 1> unit_normal_d(double nx, double ny, double nz) {
        Eigen::Matrix<double, D, 1> n;
        if constexpr (D == 3) n << nx, ny, nz;
        else n << nx, ny;
        const double len = n.norm();
        return len > 0.0 ? n / len : n;
    }
    template <typename P>
    inline Eigen::Matrix<double, velocity_dim<P>(), 1> unit_normal(double nx, double ny, double nz) {
        return unit_normal_d<velocity_dim<P>()>(nx, ny, nz);
    }
    // the hit point in the particle's position space
    template <typename P>
    inline Eigen::Matrix<double, position_dim<P>(), 1> hit_point(double hx, double hy, double hz) {
        Eigen::Matrix<double, position_dim<P>(), 1> h;
        if constexpr (position_dim<P>() == 3) h << hx, hy, hz;
        else h << hx, hy;
        return h;
    }
    // a vector of the velocity's dimension as one of the position's (a 2d one gets z = 0)
    template <typename P>
    inline Eigen::Matrix<double, position_dim<P>(), 1>
    to_position_space(const Eigen::Matrix<double, velocity_dim<P>(), 1>& v) {
        Eigen::Matrix<double, position_dim<P>(), 1> out;
        if constexpr (position_dim<P>() == velocity_dim<P>()) out = v;
        else if constexpr (position_dim<P>() == 3) out << v[0], v[1], 0.0;
        else out << v[0], v[1];
        return out;
    }

    // a particle that carries no random seed still gets a deterministic one: a hash of where it hit
    // and how it moved. A universe that wants stochastic walls binds random_seed.
    inline uint32_t hash_seed(const double* v, int n) {
        uint32_t s = 0x9e3779b9u;
        for (int i = 0; i < n; i++) {
            uint64_t bits = 0;
            std::memcpy(&bits, &v[i], sizeof bits);
            s ^= uint32_t(bits ^ (bits >> 32)) + 0x9e3779b9u + (s << 6) + (s >> 2);
        }
        return s;
    }
    // the seed of a particle that carries none: where it hit and how it moved
    template <typename P>
    inline uint32_t seed_of(const Eigen::Matrix<double, position_dim<P>(), 1>& hit,
                            const Eigen::Matrix<double, velocity_dim<P>(), 1>& v) {
        double vals[8];
        int n = 0;
        for (int i = 0; i < position_dim<P>(); i++) vals[n++] = hit[i];
        for (int i = 0; i < velocity_dim<P>(); i++) vals[n++] = v[i];
        return hash_seed(vals, n);
    }
    template <typename P>
    inline psum::random::rander_wrapper rander_of(P& p, uint32_t& fallback) {
        if constexpr (P::template contains<psum::tag::property::random_seed>()) {
            return psum::random::view_as_rander(psum::tag::get<psum::tag::property::random_seed>(p));
        } else {
            return psum::random::view_as_rander(fallback);
        }
    }

    template <typename P, template <typename> typename Validator>
    inline void absorb(P& p) {
        Validator<P>::make_invalid(p);
    }

    // mirror the velocity about the normal, and put the particle a hair off the wall
    template <typename P>
    inline void specular(P& p, double hx, double hy, double hz, double nx, double ny, double nz) {
        const auto n = unit_normal<P>(nx, ny, nz);
        auto v = velocity_of(p);
        set_velocity(p, v - 2.0 * v.dot(n) * n);
        const auto hit = hit_point<P>(hx, hy, hz);
        const auto np = unit_normal_d<position_dim<P>()>(nx, ny, nz);
        const auto over = position_of(p) - hit;
        set_position(p, hit + (over - 2.0 * over.dot(np) * np) * 0.001);
    }

    // the normal as a particle coming in sees it: against its velocity, whichever way the mesh
    // points it (the way the DSMC benchmark reads it)
    template <typename P>
    inline Eigen::Matrix<double, velocity_dim<P>(), 1> incoming_normal(const Eigen::Matrix<double, velocity_dim<P>(), 1>& v,
                                                                      double nx, double ny, double nz) {
        auto n = unit_normal<P>(nx, ny, nz);
        if (v.dot(n) > 0.0) n = -n;
        return n;
    }

    // cosine direction with the speed kept: what an atom does on a wall
    template <typename P, template <typename> typename Validator>
    inline void diffuse_keep_speed(P& p, double hx, double hy, double hz, double nx, double ny, double nz, psum::random::rander& R) {
        const auto v = velocity_of(p);
        const auto n = incoming_normal<P>(v, nx, ny, nz);
        const double speed = v.norm();
        const auto hit = hit_point<P>(hx, hy, hz);
        const auto over = position_of(p) - hit;
        Eigen::Matrix<double, velocity_dim<P>(), 1> dir;
        if constexpr (velocity_dim<P>() == 3) dir = psum::random::RandFunction3D::RandV_Cosine(R, n);
        else dir = psum::random::RandFunction2D::RandV_Cosine(R, n);
        set_position(p, hit + to_position_space<P>(dir) * over.norm() * 0.001);
        set_velocity(p, dir * speed);
    }

    // half-Maxwell about the normal at the wall temperature(WT): what an atom does when it is re-sampled
    template <typename P, template <typename> typename Validator>
    inline void diffuse_wall_temperature(P& p, double hx, double hy, double hz, double nx, double ny, double nz, double WT, double mass, psum::random::rander& R) {
        const auto v = velocity_of(p);
        const auto n = incoming_normal<P>(v, nx, ny, nz);
        const auto hit = hit_point<P>(hx, hy, hz);
        const auto over = position_of(p) - hit;
        const double overrush_t = v.norm() > 0.0 ? over.norm() / v.norm() : 0.0;
        Eigen::Matrix<double, velocity_dim<P>(), 1> new_vel;
        if constexpr (velocity_dim<P>() == 3)
            new_vel = psum::random::RandFunction3D::RandV_halfMaxw(R, n, WT, mass);
        else
            new_vel = psum::random::RandFunction2D::RandV_CosHalfMaxw(R, n, WT, mass);
        set_velocity(p, new_vel);
        set_position(p, hit + to_position_space<P>(new_vel) * overrush_t);
    }

}

}

#endif
