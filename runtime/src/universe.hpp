#ifndef PSUM_RUNTIME_UNIVERSE_HPP
#define PSUM_RUNTIME_UNIVERSE_HPP

// The universe: compile-time parameters of one runtime flavor.
//   PosScalar / VelScalar   position and velocity scalars (may differ)
//   EOrder / BOrder         interpolation orders in push kernels
//   DimMask                 which particle dims are supported (1d/2d/3d)
//   AutoWrap                whether particle positions wrap around automatically
//   EnableFloatFields       whether float fields are supported (default: no)
//   Bindings                particle properties beyond pos/vel, a series of tag_bind
// The library-wide defaults come from compile definitions.

#include <psum/psum.hpp>
#include <cstdint>
#include <tuple>
#include <type_traits>

namespace psum_runtime {

    using namespace psum::prelude;
    namespace pt = psum::property;

    namespace universe_detail {
        // a tuple with its `void` entries dropped
        template <typename Tuple> struct without_void { using type = Tuple; };
        template <typename T, typename... Rest>
        struct without_void<std::tuple<T, Rest...>> {
            using rest = typename without_void<std::tuple<Rest...>>::type;
            using type = std::conditional_t<std::is_void_v<T>, rest,
                decltype(std::tuple_cat(std::declval<std::tuple<T>>(), std::declval<rest>()))>;
        };
        // expand<L2..., V, L1...> :-> V<L1..., L2...>
        template <typename Tuple, template <typename...> class Wrap, typename... Prefix>
        struct expand;
        template <template <typename...> class Wrap, typename... Prefix>
        struct expand<std::tuple<>, Wrap, Prefix...> { using type = Wrap<Prefix...>; };
        template <template <typename...> class Wrap, typename T, typename... Rest, typename... Prefix>
        struct expand<std::tuple<T, Rest...>, Wrap, Prefix...> : expand<std::tuple<Rest...>, Wrap, Prefix..., T> {};
    }

    template <typename PosScalar, typename VelScalar, int EOrder, int BOrder, int DimMask, bool AutoWrap, bool EnableFloatFields,
              typename Bindings = std::tuple<>>
    struct psum_universe {
        static constexpr int e_order = EOrder;
        static constexpr int b_order = BOrder;
        static constexpr bool auto_wrap = AutoWrap;
        // enable-float-fields: FIELDS only. When off (default) the field create/dispatch layers carry double fields only.
        static constexpr bool enable_float_fields = EnableFloatFields;
        // dim mask: which particle/grid dims this build supports.
        // 8 (default) = all of 1d/2d/3d; 1..7 = bitmask (bit0 1d, bit1 2d, bit2 3d). 
        // Unsupported dims are never instantiated and make compile times shorter.
        static constexpr int dim_mask = DimMask;
        static constexpr bool has_dim(int d) {
            return DimMask >= 8 || ((DimMask >> (d - 1)) & 1) != 0;
        }
        // whether a particle carries properties beyond position and velocity
        static constexpr bool has_bindings = !std::is_same_v<Bindings, std::tuple<>>;

        // a particle: position, velocity, then whatever properties `Bindings` lists
        template <int Dim>
        using particle = typename universe_detail::expand<Bindings, psum::tag::tagged_struct,
            psum::tag::tag_bind<pt::position, Eigen::Vector<PosScalar, Dim>>,
            psum::tag::tag_bind<pt::velocity, Eigen::Vector<VelScalar, Dim>>>::type;
        
    };

    // Use compile-time definitions to configure the universe.
    // If none are defined, the defaults are used.
    #ifndef PSUM_POS_SCALAR
    #define PSUM_POS_SCALAR double
    #endif
    #ifndef PSUM_VEL_SCALAR
    #define PSUM_VEL_SCALAR double
    #endif
    #ifndef PSUM_E_ORDER
    #define PSUM_E_ORDER 1
    #endif
    #ifndef PSUM_B_ORDER
    #define PSUM_B_ORDER 1
    #endif
    #ifndef PSUM_DIM_MASK
    #define PSUM_DIM_MASK 8
    #endif
    #ifndef PSUM_AUTO_WRAP
    #define PSUM_AUTO_WRAP 0
    #endif
    #ifndef PSUM_ENABLE_FLOAT_FIELDS
    #define PSUM_ENABLE_FLOAT_FIELDS 0
    #endif

    // the properties a particle of this build carries beyond pos/vel
    // the following compile switchs control a preset scheme 
    #ifndef PSUM_BIND_MASS
    #define PSUM_BIND_MASS 0
    #endif
    #ifndef PSUM_BIND_CHARGE
    #define PSUM_BIND_CHARGE 0
    #endif
    #ifndef PSUM_BIND_WEIGHT
    #define PSUM_BIND_WEIGHT 0
    #endif
    #ifndef PSUM_BIND_SEED
    #define PSUM_BIND_SEED 0
    #endif
    using configured_bindings = typename universe_detail::without_void<std::tuple<
        std::conditional_t<PSUM_BIND_MASS != 0,     psum::tag::tag_bind<pt::mass, double>,              void>,
        std::conditional_t<PSUM_BIND_CHARGE != 0,   psum::tag::tag_bind<pt::charge, double>,            void>,
        std::conditional_t<PSUM_BIND_WEIGHT != 0,   psum::tag::tag_bind<pt::weight, double>,            void>,
        std::conditional_t<PSUM_BIND_SEED != 0,     psum::tag::tag_bind<pt::random_seed, std::uint32_t>, void>>>::type;

    // configured_universe is the universe used for psum_engine and the runtime API. It is configured at compile time via the PSUM_* macros above.
    using configured_universe =
        psum_universe<PSUM_POS_SCALAR, PSUM_VEL_SCALAR, PSUM_E_ORDER, PSUM_B_ORDER,
                      PSUM_DIM_MASK, PSUM_AUTO_WRAP != 0,
                      PSUM_ENABLE_FLOAT_FIELDS != 0, configured_bindings>;
    static_assert(PSUM_DIM_MASK >= 1 && PSUM_DIM_MASK <= 8,
                  "PSUM_DIM_MASK must be in 1..8 (8 = all dims, 1..7 bitmask)");

}

#endif
