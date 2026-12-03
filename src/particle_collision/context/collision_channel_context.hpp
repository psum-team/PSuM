#ifndef PSUM_PARTICLE_COLLISION_COLLISION_CHANNEL_CONTEXT_HPP
#define PSUM_PARTICLE_COLLISION_COLLISION_CHANNEL_CONTEXT_HPP

#include <algorithm>
#include <array>
#include <tuple>
#include <type_traits>
#include <utility>
#include "../foundation.hpp"
#include "../pairing_engine.hpp"

namespace psum::particle_collision {
    namespace foundation {
        template<class Channel>
        struct same_species_channel : std::is_same<incident_species_of<Channel>,background_species_of<Channel>> {};

        template<class Tuple>struct deferred_pairing_filter;
        template<class... CollisionTypes>struct deferred_pairing_filter<std::tuple<CollisionTypes...>> {
            using type=decltype(std::tuple_cat(std::declval<std::conditional_t<
                std::is_base_of_v<deferred_pairing_collision_tag,CollisionTypes>,std::tuple<CollisionTypes>,std::tuple<>>>()...));
        };

        template<class CollisionTypesTuple>struct dpmcc_model_types {
            using collision_types_tuple=typename deferred_pairing_filter<CollisionTypesTuple>::type;
            using species_tuple=typename collision_model_types<CollisionTypesTuple>::species_tuple;
            template<class CollisionType>static constexpr int channel_index=
                psum::tag::foundation::index_in_tuple<CollisionType,collision_types_tuple>::value;
            template<class C>static constexpr bool no_reverse=[]<class... Other>(std::tuple<Other...>*) {
                return ((!std::is_same_v<typename C::incident_species_tag,typename Other::background_species_tag>
                    ||!std::is_same_v<typename C::background_species_tag,typename Other::incident_species_tag>
                    ||std::is_same_v<typename C::incident_species_tag,typename C::background_species_tag>)&&...);
            }(static_cast<collision_types_tuple*>(nullptr));
            static_assert([]<class... C>(std::tuple<C...>*){return (no_reverse<C>&&...);}(static_cast<collision_types_tuple*>(nullptr)),
                "reverse duplicate pair requires an explicit counting policy");
        };
    }

    template<class ParticleGroupType>
    struct collision_channel_context {
        using payload_type=foundation::pairing_request<typename ParticleGroupType::value_type>;
        using request_buffer_type=typename payload_type::buffer;
        using acc_type=typename request_buffer_type::acc_type;
        request_buffer_type buffer;
        collision_channel_context(sycl::queue q,size_t capacity):buffer(q,capacity){}
        acc_type get_access(sycl::handler& h){return buffer.get_access(h);}
    };

    // Collection layer: collision types identify their channel resources.
    template<class ModelType,class ParticleGroupType,class SpeciesContextType> class collision_channel_contexts {
        using model_types=foundation::dpmcc_model_types<typename ModelType::collision_types_tuple>;
        template<class> using channel_context_type=collision_channel_context<ParticleGroupType>;
    public:
        using tags_tuple=typename model_types::collision_types_tuple;
        using storage_type=typename foundation::map_tuple<tags_tuple,channel_context_type>::type;
        using device_tuple=typename foundation::access_tuple<storage_type>::type;
        struct acc_type {
            device_tuple objects;
            template<class CollisionType> requires(model_types::template channel_index<CollisionType> >= 0)
            decltype(auto) get()const{return std::get<model_types::template channel_index<CollisionType>>(objects);}
        };
        storage_type objects;
        collision_channel_contexts(sycl::queue q,SpeciesContextType& species)
            :collision_channel_contexts(q,species,[&]<class SpeciesTag>{
                return std::max(size_t{8192},size_t(species.template get<SpeciesTag>().get_group().size()*.2));
            }){}
        template<class CapacityGetter> collision_channel_contexts(sycl::queue q,SpeciesContextType& species,CapacityGetter capacity)
            :objects([&]<class... CollisionType>(std::tuple<CollisionType...>*){
                return storage_type{channel_context_type<CollisionType>{q,
                    capacity.template operator()<typename CollisionType::incident_species_tag>()}...};
            }(static_cast<tags_tuple*>(nullptr))) {}
        template<class CollisionType> requires(model_types::template channel_index<CollisionType> >= 0)
        decltype(auto) get(){return std::get<model_types::template channel_index<CollisionType>>(objects);}
        acc_type get_access(sycl::handler& h){
            return {std::apply([&](auto&... x){return std::tuple{x.get_access(h)...};},objects)};
        }
    };
}
#endif
