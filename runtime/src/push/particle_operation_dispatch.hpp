#include <stdexcept>
#ifndef PSUM_RUNTIME_PARTICLE_OPERATION_DISPATCH_HPP
#define PSUM_RUNTIME_PARTICLE_OPERATION_DISPATCH_HPP

// Strategy-id dispatch for the particle operation family.
// The switch arms binding a runtime id to the push templates live HERE, 
// E id bits: 2 = direct (else gradient), 1 = axisymmetric (else cartesian); 
// B id bit 1 = axisymmetric.
// The orders come from the universe.

#include <psum/psum.hpp>
#include "push/particle_operation.hpp"
#include "psum_runtime/status.hpp"
#include "psum_runtime/macros.h"
#include <cmath>

namespace psum_runtime {

    namespace pt = psum::property;   // this header stands on its own

namespace particle_operation_dispatch {

    using namespace psum::prelude;

    template <int Id>
    using e_calc_at = std::conditional_t<(Id & PSUM_STRATEGY_DIRECT) != 0, eCalcDirect, eCalcGradient>;
    template <int Id>
    using e_map_at = std::conditional_t<(Id & PSUM_STRATEGY_AXISYMMETRIC) != 0, axisymmetricMap, cartesianMap>;
    template <int Id, int EOrder>
    using e_strategy_at = e_strategy<e_calc_at<Id>, e_map_at<Id>, EOrder>;
    template <int Id>
    using b_map_at = std::conditional_t<(Id & PSUM_STRATEGY_AXISYMMETRIC) != 0, axisymmetricMap, cartesianMap>;
    template <int Id, int BOrder>
    using b_strategy_at = b_strategy<b_map_at<Id>, BOrder>;

    // legality of one id against (particle dim, field dim, field QS);
    // mirrors the static_asserts of get_E/get_B in particle_operation.hpp
    template <int Id, int PosDim, int GridDim, int QuantitySize>
    consteval bool e_combo_ok() {
        if constexpr (PosDim < 1 || GridDim < 1 || QuantitySize < 1) return false;
        else if constexpr (std::is_same_v<e_map_at<Id>, axisymmetricMap>)
            return PosDim == 3 && GridDim == 2 &&
                    (std::is_same_v<e_calc_at<Id>, eCalcDirect> ? QuantitySize <= 3 : QuantitySize == 1);
        else
            return GridDim <= PosDim &&
                    (std::is_same_v<e_calc_at<Id>, eCalcDirect> ? QuantitySize <= PosDim : QuantitySize == 1);
    }
    template <int Id, int PosDim, int GridDim, int QuantitySize>
    consteval bool b_combo_ok() {
        if constexpr (PosDim == 2)
            return QuantitySize == 1 && GridDim <= 2;
        else if constexpr (PosDim == 3)
            return std::is_same_v<b_map_at<Id>, axisymmetricMap> ? GridDim == 2 : GridDim <= 3;
        else
            return false;
    }
    // deposit follows the E strategy mapping onto a scalar field
    template <int Id, int PosDim, int GridDim, int QuantitySize>
    consteval bool d_combo_ok() {
        if constexpr (QuantitySize != 1) return false;
        else if constexpr (std::is_same_v<e_map_at<Id>, axisymmetricMap>)
            return PosDim == 3 && GridDim == 2;
        else
            return GridDim <= PosDim;
    }

    template <typename Universe, int Dim>
    using particle_t = typename Universe::template particle<Dim>;

    template <typename Particle>
    struct constants {
        static constexpr bool own_charge = Particle::template contains<pt::charge>();
        static constexpr bool own_weight = Particle::template contains<pt::weight>();
        static constexpr bool own_mass = Particle::template contains<pt::mass>();

        double charge = 0.0;               // macro-particle charge
        bool charge_per_particle = false;  // read the charge off each particle
        double weight = 0.0;               // macro-particle weight
        bool weight_per_particle = false;  // read the weight off each particle
        double mass = 0.0;                 // macro-particle mass
        bool mass_per_particle = false;    // read the mass off each particle

        bool q_m_given = false;     // true if q/m can be given without dividing the two
        double q_m = 0.0;                    // charge-to-mass ratio
        bool weight_charge_given = false;  // true if weight*charge can be given without multiplying the two
        double weight_charge = 0.0;          // macro-particle weight x charge

        bool count_only = false;           // a deposit lays the weight alone, not weight x charge

        double charge_of(const Particle& p) const {
            if constexpr (own_charge) {
                if (charge_per_particle)
                    return psum::tag::get<pt::charge>(p);
            }
            return charge;
        }
        double weight_of(const Particle& p) const {
            if constexpr (own_weight) {
                if (weight_per_particle)
                    return psum::tag::get<pt::weight>(p);
            }
            return weight;
        }
        double mass_of(const Particle& p) const {
            if constexpr (own_mass) {
                if (mass_per_particle)
                    return psum::tag::get<pt::mass>(p);
            }
            return mass;
        }

        double q_m_of(const Particle& p) const {
            if (q_m_given) return q_m;
            else return charge_of(p) / mass_of(p);
        }
        double weight_charge_of(const Particle& p) const {
            if (weight_charge_given) return weight_charge;
            else return weight_of(p) * charge_of(p);
        }
        double deposit_of(const Particle& p) const {
            return count_only ? weight_of(p) : weight_charge_of(p);
        }
    };
    template <typename Particle>
    bool resolve_charge(constants<Particle>& k, const auto& species, double given) {
        k.charge_per_particle = false;
        if (!std::isnan(given)) k.charge = given;
        else if (species.global_charge) k.charge = *species.global_charge;
        else if constexpr (constants<Particle>::own_charge) k.charge_per_particle = true;
        else return false;
        return true;
    }
    template <typename Particle>
    bool resolve_weight(constants<Particle>& k, const auto& species, double given) {
        k.weight_per_particle = false;
        if (!std::isnan(given)) k.weight = given;
        else if (species.global_weight) k.weight = *species.global_weight;
        else if constexpr (constants<Particle>::own_weight) k.weight_per_particle = true;
        else return false;
        return true;
    }
    template <typename Particle>
    bool resolve_mass(constants<Particle>& k, const auto& species, double given) {
        k.mass_per_particle = false;
        if (!std::isnan(given)) k.mass = given;
        else if (species.global_mass) k.mass = *species.global_mass;
        else if constexpr (constants<Particle>::own_mass) k.mass_per_particle = true;
        else return false;
        return true;
    }
    // the strategy for q/m, and for weight x charge; false if there is no suitable strategy
    template <typename Particle>
    bool resolve_q_m(constants<Particle>& k, const auto& species, double given) {
        k.q_m_given = false;
        if (!std::isnan(given)) {
            k.q_m = given;
            k.q_m_given = true;
        } else if (species.global_charge && species.global_mass && *species.global_mass != 0.0) {
            k.q_m = *species.global_charge / *species.global_mass;
            k.q_m_given = true;
        } else {
            if (species.global_mass && *species.global_mass == 0.0) return false;   // a mass of nought divides nothing
            return resolve_charge(k, species, NAN) && resolve_mass(k, species, NAN);
        }
        return true;
    }
    template <typename Particle>
    bool resolve_weight_charge(constants<Particle>& k, const auto& species, double given) {
        k.weight_charge_given = false;
        if (!std::isnan(given)) {
            k.weight_charge = given;
            k.weight_charge_given = true;
        } else if (species.global_charge && species.global_weight) {
            k.weight_charge = *species.global_charge * *species.global_weight;
            k.weight_charge_given = true;
        } else {
            return resolve_charge(k, species, NAN) && resolve_weight(k, species, NAN);
        }
        return true;
    }

    // deposit gate, evaluated before the deposit call.
    // Auto-wrap universe — wrap the coordinate modulo span+del per grid dimension 
    // into the half-cell extended domain [lo-del/2, hi+del/2);
    // Otherwise (axisymmetric map, or no auto wrap) — test against the plain deposit 
    // grid, closed bounds; a particle outside is invalid and skips the deposit.
    // Everything the in-kernel gate needs is computed outside the kernel and passed in as the following struct.
    template <int GDim>
    struct ingrid_bounds {
        std::array<double, GDim> lo, hi, a, end, period;
    };

    template <typename Grid>
    auto bounds_of(const Grid& grid) {
        constexpr int GDim = Grid::Dimension;
        ingrid_bounds<GDim> b;
        [&]<size_t... Is>(std::index_sequence<Is...>) {
            ((b.lo[Is] = grid.template lowerBound<Is>(),
                b.hi[Is] = grid.template upperBound<Is>(),
                b.a[Is] = grid.template lowerBound<Is>() -
                        grid.template del<Is>() * 0.5,
                b.period[Is] = (grid.template upperBound<Is>() -
                                grid.template lowerBound<Is>()) +
                                grid.template del<Is>(),
                b.end[Is] = b.a[Is] + b.period[Is]),
                ...);
        }(std::make_index_sequence<GDim>{});
        return b;
    }

    // the departure log for a species: a device_vector<Particle> under
    // "<species>_leave_buffer". Every kernel that may make_invalid
    // refreshes it before launch (content of the previous launch is
    // dropped) and doomed particles are push_back'd BEFORE they are
    // invalidated.
    template <typename Universe, int Dim, typename Group>
    psum::particle_container::device_vector<typename Group::value_type>&
    leave_buffer_of(serialization::object_manager& mng, Group& grp, const char* species_name) {
        using part_t = typename Group::value_type;
        using vec_t = psum::particle_container::device_vector<typename Group::value_type>;
        auto& lv = mng.template obj<vec_t>(std::string(species_name) + "_leave_buffer");
        try {
            lv.reserve(std::max(grp.size() / 5, (size_t)1024));
            lv.clear();   // the previous launch's content is discarded
        } catch (const std::overflow_error&) {   // the launch before: more left than there was room for
            throw std::overflow_error(std::string("the leave buffer of '") + species_name
                                      + "' overflowed: more particles left than it had room for (a fifth of the species, 1024 at the least)");
        }
        return lv;
    }

    template <typename Universe, int Dim>
    using leave_acc_t = psum::particle_container::device_vector_acc<
        typename Universe::template particle<Dim>>;

    template <typename Router>
    auto trigger_access(Router* router, sycl::handler& h) {
        if constexpr (std::is_void_v<Router>) return 0;
        else return router->get_trigger().get_access(h);
    }
    template <typename Router>
    auto hits_access(Router* router, sycl::handler& h) {
        if constexpr (std::is_void_v<Router>) return 0;
        else return router->get_material_set().hit_access(h);
    }

    // true = may deposit; false = was invalidated (and must be skipped).
    template <typename Validator, int Id, typename Universe, int Dim, int GDim, bool Quiet = false>
    bool deposit_allowed(typename Universe::template particle<Dim>& p,
                            const ingrid_bounds<GDim>& b,
                            const leave_acc_t<Universe, Dim>* leave) {
        constexpr bool axi = std::is_same_v<e_map_at<Id>, axisymmetricMap>;
        static_assert(!axi || GDim == 2, "deposit_allowed: the axisymmetric map is 2d");
        auto& x = psum::tag::get<pt::position>(p);
        Eigen::Vector<double, GDim> xc = [&]() {
            if constexpr (axi) return particle_operation_detail::axisym_coords(x);
            else return particle_operation_detail::prefix_coords<GDim>(x);
        }();
        if constexpr (Quiet) {
            for (int i = 0; i < GDim; i++)
                if (!(xc[i] >= b.lo[i] && xc[i] <= b.hi[i])) return false;
            return true;
        } else {
            bool inside = true;
            for (int i = 0; i < GDim; i++) {
                if constexpr (Universe::auto_wrap && !axi) {
                    while (xc[i] < b.a[i]) xc[i] += b.period[i];
                    while (xc[i] >= b.end[i]) xc[i] -= b.period[i];
                    x[i] = xc[i];
                } else {
                    inside = inside && xc[i] >= b.lo[i] && xc[i] <= b.hi[i];
                }
            }
            if (!inside) {
                if (leave) leave->push_back(p);   // record, then invalidate
                Validator::make_invalid(p);
            }
            return inside;
        }
    }

    template <int Id, typename Universe, int Dim, typename Group, typename Router, typename DepField, typename Leave>
    void deal_hits(Router* router, Group& grp, const constants<typename Group::value_type>& k, DepField& dep, Leave& lv,
                   const ingrid_bounds<std::remove_cvref_t<DepField>::Dimension>& bnd, bool want_dep, bool gate_always) {
        if constexpr (!std::is_void_v<Router>) {
            using part_t = typename Group::value_type;
            auto& set = router->get_material_set();
            using entry_t = typename std::remove_cvref_t<decltype(set)>::hit_entry;
            const part_t* first = grp.get_content().data();
            set.hit_buffer().for_each([&](sycl::handler& h) {
                auto rt_acc = router->get_access(h);
                auto d_acc = dep.get_access(h);
                auto lv_acc = lv.get_access(h);
                auto invalid = grp.get_invalid_indexes().get_access(h);
                return [=](entry_t& e) {
                    part_t& p = *e.where;
                    const std::array<double, 3> from = {e.fx, e.fy, e.fz};

                    const bool gone = particle_operation::taken<typename Group::validator>(rt_acc, from, p);
                    if (!gone) {
                        if (gate_always) {
                            if (deposit_allowed<typename Group::validator, Id, Universe, Dim>(p, bnd, &lv_acc) && want_dep)
                                particle_operation::deposit<e_strategy_at<Id, Universe::e_order>>(p, d_acc, k.weight_charge_of(p));
                        } else if (want_dep) {
                            if (deposit_allowed<typename Group::validator, Id, Universe, Dim>(p, bnd, &lv_acc))
                                particle_operation::deposit<e_strategy_at<Id, Universe::e_order>>(p, d_acc, k.weight_charge_of(p));
                        }
                    }
                    if (!Group::validator::is_valid(p)) invalid.push_back(size_t(e.where - first));
                };
            });
        }
    }

    // a dummy deposit field for the drift kernel when no deposit is requested; no real deposit is done with it!
    template <int Dim>
    psum::field::device_field<Dim, psum::field::var_loc::nodeCentered, double, 1>&
    dummy_dep(serialization::object_manager& mng, sycl::queue q) {
        using dep_t = psum::field::device_field<Dim, psum::field::var_loc::nodeCentered, double, 1>;
        using grid_t = simple_grid<Dim>;
        if (!mng.template contains<dep_t>("__dummy_dep")) {
            std::vector<double> lo(Dim, 0.0), hi(Dim, 1.0);
            std::vector<int> nc(Dim, 1);
            mng.template obj<grid_t>("__dummy_dep_grid") = grid_t(lo, hi, nc);
            mng.template obj<dep_t>("__dummy_dep") = dep_t(q, mng.template obj<grid_t>("__dummy_dep_grid"));
        }
        return mng.template obj<dep_t>("__dummy_dep");
    }


    // ---------- drift: one family with leapfrog/boris, no field read.
    // With a deposit field it is the shared arm shape; without one the
    // plain x += v dt kernel runs (no gate: there is no grid to test).
    template <typename Universe, int Dim, typename Group, typename Router>
    int drift_one_impl(serialization::object_manager& mng, const char* species_name,
                       Group& grp, const constants<typename Group::value_type>& k,
                       int e_id, double dt, const char* deposit_name, Router* router) {
        using part_t = typename Group::value_type;
        auto& lv = leave_buffer_of<Universe, Dim>(mng, grp, species_name);
        auto run = [&](auto& df, bool want_dep) {
            using DF = std::remove_cvref_t<decltype(df)>;
            constexpr int GDim = DF::Dimension;
            const auto bnd = bounds_of(df.getGrid());
            switch (e_id) {
#define PSUM_PD_DRIFT_ARM(i)                                                      \
    case i:                                                                       \
        if constexpr (d_combo_ok<i, Dim, GDim, 1>()) {                            \
            if constexpr (!std::is_void_v<Router>)                                \
                router->get_material_set().deposit_axisymmetric(std::is_same_v<e_map_at<i>, axisymmetricMap>); \
            grp.for_each([&](sycl::handler& h) {                                  \
                auto acc = df.get_access(h);                                      \
                auto lv_acc = lv.get_access(h);                                   \
                auto tri_acc = trigger_access(router, h);                      \
                auto hits_acc = hits_access(router, h);                        \
                return [=](part_t& p) {                                           \
                    std::array<double, 3> from;                                   \
                    if constexpr (!std::is_void_v<Router>) from = particle_operation::where(p); \
                    particle_operation::drift(p, dt);                             \
                    if constexpr (!std::is_void_v<Router>) if (particle_operation::deal_later(tri_acc, hits_acc, from, p)) return; \
                    if (want_dep &&                                               \
                        deposit_allowed<typename Group::validator, i, Universe, Dim>(p, bnd, &lv_acc))       \
                        particle_operation::deposit<e_strategy_at<i, Universe::e_order>>( \
                            p, acc, k.weight_charge_of(p));                              \
                };                                                                \
            });                                                                   \
            deal_hits<i, Universe, Dim, Group, Router>(router, grp, k, df, lv, bnd, want_dep, false);\
            return PSUM_OK;                                                             \
        } else                                                                    \
            return PSUM_ERR_NOT_FOUND;
                PSUM_PD_DRIFT_ARM(0) PSUM_PD_DRIFT_ARM(1)
                PSUM_PD_DRIFT_ARM(2) PSUM_PD_DRIFT_ARM(3)
#undef PSUM_PD_DRIFT_ARM
            }
            return PSUM_ERR_NOT_FOUND;
        };
          if (deposit_name) {
            constexpr int not_of_this_dim = 1;
            auto on_gdim = [&](auto gdim_constant) -> int {
                constexpr int GDim = decltype(gdim_constant)::value;
                using dep_field_t = psum::field::device_field<
                    GDim, psum::field::var_loc::nodeCentered, double, 1>;
                if (!mng.template contains<dep_field_t>(deposit_name)) return not_of_this_dim;
                auto& df = mng.template obj<dep_field_t>(deposit_name);
                if (!df.has_grid()) return PSUM_ERR_ARG;
                return run(df, true);
            };
            int r = on_gdim(std::integral_constant<int, 1>{});
            if (r == not_of_this_dim) r = on_gdim(std::integral_constant<int, 2>{});
            if (r == not_of_this_dim) r = on_gdim(std::integral_constant<int, 3>{});
            if (r == not_of_this_dim) return PSUM_ERR_NOT_FOUND;   // no field of the name, in any dimension
            return r;
        }
        auto& dum = dummy_dep<Dim == 3 ? 2 : Dim>(mng, grp.get_content().get_queue());
        return run(dum, false);
    }
    template <typename Universe, int Dim, typename Group>
    int drift_one(serialization::object_manager& mng, const char* species_name,
                    Group& grp, const constants<typename Group::value_type>& k,
                    int e_id, double dt, const char* deposit_name) {
        return drift_one_impl<Universe, Dim, Group, void>(mng, species_name, grp, k, e_id, dt, deposit_name, nullptr);
    }
    // the same move, through the particle boundaries of the species: what a particle meets on its way is
    // dealt with first; one that a surface took is done with (no gate, no deposit, not a departure), one
    // that was turned back goes on to the gate and the deposit as any other
    template <typename Universe, int Dim, typename Group, typename Router>
    int drift_one(serialization::object_manager& mng, const char* species_name,
                    Group& grp, const constants<typename Group::value_type>& k,
                    int e_id, double dt, const char* deposit_name, Router& router) {
        return drift_one_impl<Universe, Dim, Group, Router>(mng, species_name, grp, k, e_id, dt, deposit_name, &router);
    }

    // ---------- batch inject + deposit: candidates are gated first —
    // survivors are deposited and appended with a single insert;
    // rejects are NOT recorded in the leave buffer (they never entered
    // the species; the caller holds the data and the accepted count)
    template <typename Universe, int Dim, typename Group, typename DField>
    int inject_device_vector(serialization::object_manager& mng, const char* species_name,
                             Group& grp, DField& f,
                             const constants<typename Group::value_type>& k,
                             int e_id, const psum::particle_container::device_vector<typename Group::value_type>& cvec,
                             size_t* accepted) {
        using part_t = typename Group::value_type;
        if (!f.has_grid()) return PSUM_ERR_ARG;
        const size_t count = cvec.size();
        const auto bnd = bounds_of(f.getGrid());
        sycl::queue q = f.getQueue();
        using vec_t = psum::particle_container::device_vector<part_t>;
        switch (e_id) {
#define PSUM_PD_INJECT_ARM(i)                                                      \
    case i:                                                                        \
        if constexpr (d_combo_ok<i, Dim, DField::Dimension, DField::QuantitySize>()) { \
            if (count == 0) {                                                      \
                if (accepted) *accepted = 0;                                       \
                return PSUM_OK;                                                    \
            }                                                                      \
            vec_t keep(q, count);                                                  \
            q.submit([&](sycl::handler& h) {                                       \
                auto c_acc = cvec.get_access(h);                                   \
                auto f_acc = f.get_access(h);                                      \
                auto k_acc = keep.get_access(h);                                   \
                h.parallel_for(sycl::range<1>(count), [=](sycl::id<1> idx) {       \
                    part_t p = c_acc[idx];                                         \
                    if (deposit_allowed<typename Group::validator, i, Universe, Dim>(p, bnd, nullptr)) { \
                        k_acc.push_back(p);                                        \
                        particle_operation::deposit<e_strategy_at<i, Universe::e_order>>( \
                            p, f_acc, k.deposit_of(p));                            \
                    }                                                              \
                });                                                                \
            }).wait();                                                             \
            const size_t n_keep = keep.size();                                     \
            if (accepted) *accepted = n_keep;                                      \
            if (n_keep > 0) grp.template insert<false>(keep);                      \
            return PSUM_OK;                                                        \
        } else                                                                     \
        return PSUM_ERR_NOT_FOUND;
            PSUM_PD_INJECT_ARM(0) PSUM_PD_INJECT_ARM(1)
            PSUM_PD_INJECT_ARM(2) PSUM_PD_INJECT_ARM(3)
#undef PSUM_PD_INJECT_ARM
        }
        return PSUM_ERR_NOT_FOUND;
    }

    template <typename Universe, int Dim, typename Group, typename DField>
    int inject_host_vector(serialization::object_manager& mng, const char* species_name,
                           Group& grp, DField& f,
                           const constants<typename Group::value_type>& k,
                           int e_id, const std::vector<typename Group::value_type>& cand,
                           size_t* accepted) {
        using part_t = typename Group::value_type;
        using vec_t = psum::particle_container::device_vector<part_t>;
        if (cand.empty()) {
            vec_t empty(f.getQueue(), 1);
            return inject_device_vector<Universe, Dim>(mng, species_name, grp, f, k, e_id, empty, accepted);
        }
        vec_t cvec(f.getQueue(), cand);
        return inject_device_vector<Universe, Dim>(mng, species_name, grp, f, k, e_id, cvec, accepted);
    }

#define PSUM_PD_E_ARM(i)                                                                    \
    case i:                                                                                 \
        if constexpr (e_combo_ok<i, Dim, EField::Dimension, EField::QuantitySize>()) {      \
            if constexpr (!std::is_void_v<Router>)                                          \
                router->get_material_set().deposit_axisymmetric(std::is_same_v<e_map_at<i>, axisymmetricMap>); \
            using dep_field_t = psum::field::device_field<                                  \
                EField::Dimension, psum::field::var_loc::nodeCentered, double, 1>;          \
            /* runtime fuse: deposit always compiled in; entered only when a                \
               valid deposit field is passed. Without one the ingrid gate                   \
               uses the PASSED E-field grid (and nothing is deposited). */                  \
            dep_field_t* dfp = nullptr;                                                     \
            if (deposit_name) {                                                             \
                if (!mng.template contains<dep_field_t>(deposit_name))                      \
                    return PSUM_ERR_ARG;                                                              \
                dfp = &mng.template obj<dep_field_t>(deposit_name);                         \
                if (!dfp->has_grid()) return PSUM_ERR_ARG;                                            \
            } else if (!f.has_grid()) {                                                     \
                return PSUM_ERR_ARG;                                                                  \
            }                                                                               \
            const bool want_dep = dfp != nullptr;                                           \
            dep_field_t& dref = want_dep ? *dfp : dummy_dep<EField::Dimension>(mng, f.getQueue());    \
            const auto bnd = bounds_of(want_dep ? dref.getGrid() : f.getGrid());            \
            auto& lv = leave_buffer_of<Universe, Dim>(mng, grp, species_name);                \
            grp.for_each([&](sycl::handler& h) {                                            \
                auto acc = f.get_access(h);                                                 \
                auto d_acc = dref.get_access(h);                                            \
                auto lv_acc = lv.get_access(h);                                             \
                auto tri_acc = trigger_access(router, h);                      \
                auto hits_acc = hits_access(router, h);                        \
                return [=](part_t& p) {                                  \
                    std::array<double, 3> from;                                                           \
                    if constexpr (!std::is_void_v<Router>) from = particle_operation::where(p);           \
                    particle_operation::leapfrog<e_strategy_at<i, Universe::e_order>>(                    \
                        p, acc, k.q_m_of(p), dt);                                                   \
                        if constexpr (!std::is_void_v<Router>) if (particle_operation::deal_later(tri_acc, hits_acc, from, p)) return; \
                    if (deposit_allowed<typename Group::validator, i, Universe, Dim>(p, bnd, &lv_acc) && want_dep)          \
                        particle_operation::deposit<e_strategy_at<i, Universe::e_order>>(                 \
                            p, d_acc, k.weight_charge_of(p));                                      \
                };                                                                          \
            });                                                                             \
            deal_hits<i, Universe, Dim, Group, Router>(router, grp, k, dref, lv, bnd, want_dep, true);\
            return PSUM_OK;                                                                       \
        } else                                                                              \
            return PSUM_ERR_NOT_FOUND;


    // ---------- leapfrog: E-only kick + drift, runtime-fused deposit
    template <typename Universe, int Dim, typename Group, typename EField, typename Router>
    int leapfrog_one_impl(serialization::object_manager& mng, const char* species_name,
                        Group& grp,
                        EField& f, const constants<typename Group::value_type>& k,
                        int e_id, double dt, const char* deposit_name, Router* router) {
        using part_t = typename Group::value_type;
        switch (e_id) {
            PSUM_PD_E_ARM(0) PSUM_PD_E_ARM(1)
            PSUM_PD_E_ARM(2) PSUM_PD_E_ARM(3)
#undef PSUM_PD_E_ARM
        }
        return PSUM_ERR_NOT_FOUND;
    }
    template <typename Universe, int Dim, typename Group, typename EField>
    int leapfrog_one(serialization::object_manager& mng, const char* species_name,
                        Group& grp,
                        EField& f, const constants<typename Group::value_type>& k,
                        int e_id, double dt, const char* deposit_name) {
        return leapfrog_one_impl<Universe, Dim, Group, EField, void>(mng, species_name, grp, f, k, e_id, dt, deposit_name, nullptr);
    }
    // the same move, through the particle boundaries of the species
    template <typename Universe, int Dim, typename Group, typename EField, typename Router>
    int leapfrog_one(serialization::object_manager& mng, const char* species_name,
                        Group& grp,
                        EField& f, const constants<typename Group::value_type>& k,
                        int e_id, double dt, const char* deposit_name, Router& router) {
        return leapfrog_one_impl<Universe, Dim, Group, EField, Router>(mng, species_name, grp, f, k, e_id, dt, deposit_name, &router);
    }

    // a plain deposit reads the particles only: one outside the grid is left out, and left as it is
#define PSUM_PD_D_ARM(i)                                                                    \
    case i:                                                                                 \
        if constexpr (d_combo_ok<i, Dim, DField::Dimension, DField::QuantitySize>()) {      \
            if (!f.has_grid()) return PSUM_ERR_ARG;                                                   \
            const auto bnd = bounds_of(f.getGrid());                                        \
            grp.for_each([&](sycl::handler& h) {                                            \
                auto acc = f.get_access(h);                                                 \
                return [=](part_t& p) {                                                      \
                    if (deposit_allowed<typename Group::validator, i, Universe, Dim, DField::Dimension, true>(p, bnd, nullptr)) \
                        particle_operation::deposit<e_strategy_at<i, Universe::e_order>>(                 \
                            p, acc, k.deposit_of(p));                                         \
                };                                                                          \
            });                                                                             \
            return PSUM_OK;                                                                       \
        } else                                                                              \
            return PSUM_ERR_NOT_FOUND;

    // ---------- standalone deposit onto a scalar field
    template <typename Universe, int Dim, typename Group, typename DField>
    int deposit_one(serialization::object_manager& mng, const char* species_name,
                    Group& grp,
                    DField& f, const constants<typename Group::value_type>& k, int e_id) {
        using part_t = typename Group::value_type;
        switch (e_id) {
            PSUM_PD_D_ARM(0) PSUM_PD_D_ARM(1)
            PSUM_PD_D_ARM(2) PSUM_PD_D_ARM(3)
#undef PSUM_PD_D_ARM
        }
        return PSUM_ERR_NOT_FOUND;
    }

#define PSUM_PD_E2B_ARM(i)                                                                  \
    case i:                                                                                 \
        if constexpr (e_combo_ok<i, Dim, EField::Dimension, EField::QuantitySize>())        \
            return boris_b_part<i, Universe, Dim, Group, Router>(mng, species_name, grp, ef, bf, k,        \
                                                                b_id, dt, deposit_name, router);           \
        else                                                                                \
            return PSUM_ERR_NOT_FOUND;

    template <int e_id_constant, typename Universe, int Dim, typename Group, typename Router,
                typename EField, typename BField>
    int boris_b_part(serialization::object_manager& mng, const char* species_name,
                        Group& grp,
                        EField& ef, BField& bf, const constants<typename Group::value_type>& k,
                        int b_id, double dt, const char* deposit_name, Router* router);

    // ---------- boris: E + B rotation push, runtime-fused deposit
    template <typename Universe, int Dim, typename Group, typename EField, typename BField, typename Router>
    int boris_one_impl(serialization::object_manager& mng, const char* species_name,
                    Group& grp,
                    EField& ef, BField& bf, const constants<typename Group::value_type>& k,
                    int e_id, int b_id, double dt, const char* deposit_name, Router* router) {
        using part_t = typename Group::value_type;
        switch (e_id) {
            PSUM_PD_E2B_ARM(0) PSUM_PD_E2B_ARM(1)
            PSUM_PD_E2B_ARM(2) PSUM_PD_E2B_ARM(3)
#undef PSUM_PD_E2B_ARM
        }
        return PSUM_ERR_NOT_FOUND;
    }
    template <typename Universe, int Dim, typename Group, typename EField, typename BField>
    int boris_one(serialization::object_manager& mng, const char* species_name,
                    Group& grp,
                    EField& ef, BField& bf, const constants<typename Group::value_type>& k,
                    int e_id, int b_id, double dt, const char* deposit_name) {
        return boris_one_impl<Universe, Dim, Group, EField, BField, void>(mng, species_name, grp, ef, bf, k, e_id, b_id, dt, deposit_name, nullptr);
    }
    // the same move, through the particle boundaries of the species
    template <typename Universe, int Dim, typename Group, typename EField, typename BField, typename Router>
    int boris_one(serialization::object_manager& mng, const char* species_name,
                    Group& grp,
                    EField& ef, BField& bf, const constants<typename Group::value_type>& k,
                    int e_id, int b_id, double dt, const char* deposit_name, Router& router) {
        return boris_one_impl<Universe, Dim, Group, EField, BField, Router>(mng, species_name, grp, ef, bf, k, e_id, b_id, dt, deposit_name, &router);
    }

#define PSUM_PD_B_ARM(i)                                                                    \
    case i:                                                                                 \
        if constexpr (b_combo_ok<i, Dim, BField::Dimension, BField::QuantitySize>()) {      \
            if constexpr (!std::is_void_v<Router>)                                          \
                router->get_material_set().deposit_axisymmetric(std::is_same_v<e_map_at<e_id_constant>, axisymmetricMap>); \
            using dep_field_t = psum::field::device_field<                                  \
                EField::Dimension, psum::field::var_loc::nodeCentered, double, 1>;          \
            /* runtime fuse: as in the E arm; without a deposit field the                   \
               gate uses the E-field grid */                                                \
            dep_field_t* dfp = nullptr;                                                     \
            if (deposit_name) {                                                             \
                if (!mng.template contains<dep_field_t>(deposit_name))                      \
                    return PSUM_ERR_ARG;                                                              \
                dfp = &mng.template obj<dep_field_t>(deposit_name);                         \
                if (!dfp->has_grid()) return PSUM_ERR_ARG;                                            \
            } else if (!ef.has_grid()) {                                                    \
                return PSUM_ERR_ARG;                                                                  \
            }                                                                               \
            const bool want_dep = dfp != nullptr;                                           \
            dep_field_t& dref = want_dep ? *dfp                                             \
                                         : dummy_dep<EField::Dimension>(mng, ef.getQueue());\
            const auto bnd = bounds_of(want_dep ? dref.getGrid() : ef.getGrid());           \
            auto& lv = leave_buffer_of<Universe, Dim>(mng, grp, species_name);                \
            grp.for_each([&](sycl::handler& h) {                                            \
                auto e_acc = ef.get_access(h);                                              \
                auto b_acc = bf.get_access(h);                                              \
                auto d_acc = dref.get_access(h);                                            \
                auto lv_acc = lv.get_access(h);                                             \
                auto tri_acc = trigger_access(router, h);                      \
                auto hits_acc = hits_access(router, h);                        \
                return [=](part_t& p) {                                  \
                    std::array<double, 3> from;                                                           \
                    if constexpr (!std::is_void_v<Router>) from = particle_operation::where(p);           \
                    particle_operation::boris<push_strategy<                                              \
                        e_strategy_at<e_id_constant, Universe::e_order>,                    \
                        b_strategy_at<i, Universe::b_order>>>(                              \
                        p, e_acc, b_acc, k.q_m_of(p), dt);                                          \
                        if constexpr (!std::is_void_v<Router>) if (particle_operation::deal_later(tri_acc, hits_acc, from, p)) return; \
                    if (deposit_allowed<typename Group::validator, e_id_constant, Universe, Dim>(p, bnd, &lv_acc) &&        \
                        want_dep)                                                           \
                        particle_operation::deposit<e_strategy_at<e_id_constant,                          \
                                                 Universe::e_order>>(                      \
                            p, d_acc, k.weight_charge_of(p));                                      \
                };                                                                          \
            });                                                                             \
            deal_hits<e_id_constant, Universe, Dim, Group, Router>(router, grp, k, dref, lv, bnd, want_dep, true);\
            return PSUM_OK;                                                                       \
        } else                                                                              \
            return PSUM_ERR_NOT_FOUND;

    template <int e_id_constant, typename Universe, int Dim, typename Group, typename Router,
                typename EField, typename BField>
    int boris_b_part(serialization::object_manager& mng, const char* species_name,
                        Group& grp,
                        EField& ef, BField& bf, const constants<typename Group::value_type>& k,
                        int b_id, double dt, const char* deposit_name, Router* router) {
        using part_t = typename Group::value_type;
        switch (b_id) {
            PSUM_PD_B_ARM(0) PSUM_PD_B_ARM(1)
#undef PSUM_PD_B_ARM
        }
        return PSUM_ERR_NOT_FOUND;
    }

} // namespace particle_operation_dispatch

} // namespace psum_runtime

#endif
