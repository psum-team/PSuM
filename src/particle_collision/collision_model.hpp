#ifndef PSUM_PARTICLE_COLLISION_COLLISION_MODEL_HPP
#define PSUM_PARTICLE_COLLISION_COLLISION_MODEL_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <sycl/sycl.hpp>
#include "foundation.hpp"
#include "collision_executor.hpp"
#include "context/collision_channel_context.hpp"
#include "context/species_contexts.hpp"
#include "pairing_engine.hpp"

namespace psum::particle_collision {
    namespace foundation {
        template<class Group>
        using mcc_group=std::bool_constant<!std::is_base_of_v<
            deferred_pairing_collision_tag,std::tuple_element_t<0,Group>>>;

        // Direct MCC has no request list. One channel can fire per group, and
        // different groups can each produce particles for the same destination.
        template<class Product,class Groups>
        inline constexpr size_t direct_product_count=[] {
            size_t count=0;
            tag::foundation::for_each_type<Groups>([&]<class Group> {
                count+=max_product_count<Product,Group>;
            });
            return count;
        }();
    }

    // Execute MCC before generating all DPMCC requests for each particle.
    // The caller controls when to insert buffered products.
    template<class CollisionTypes,class ContextType>
    void execute_incident_collisions(ContextType& ctx,double dt) {
        using incident_species=typename foundation::collision_model_types<CollisionTypes>::incident_tuple;
        tag::foundation::for_each_type<incident_species>([&]<class SpeciesTag> {
            auto& species=ctx.template get<SpeciesTag>();
            if constexpr(foundation::collision_model_types<CollisionTypes>::template has_same_species_dpmcc<SpeciesTag>)
                species.particle_counts.setZero();
            auto& group=species.get_group();
            using group_type=std::remove_cvref_t<decltype(group)>;
            using particle=typename group_type::value_type;
            using validator=typename group_type::validator;
            using groups=typename foundation::incident_collision_groups<SpeciesTag,CollisionTypes>::type;
            using stages=tag::foundation::partition_tuple<groups,foundation::mcc_group>;
            using ordered_groups=decltype(std::tuple_cat(
                std::declval<typename stages::matched>(),std::declval<typename stages::remaining>()));
            using products=typename foundation::collision_model_types<CollisionTypes>::product_tuple;
            // Estimate that 10% of the incident particles will produce products, rounded up.
            // This estimate can be exceeded; the product buffer still checks for overflow.
            auto estimated_mcc_incidents=[](size_t count) { return count/10+(count%10!=0); };
            tag::foundation::for_each_type<products>([&]<class Product> {
                constexpr size_t yield=foundation::direct_product_count<Product,typename stages::matched>;
                if constexpr(yield>0) {
                    auto& buffer=ctx.template get<Product>().buffer;
                    const size_t pending=buffer.size();
                    if(estimated_mcc_incidents(group.extent())>(buffer.capacity()-pending)/yield) {
                        const size_t estimated=estimated_mcc_incidents(group.size());
                        if(estimated>(std::numeric_limits<size_t>::max()-pending)/yield)
                            throw std::length_error("MCC product capacity overflow");
                        buffer.reserve(pending+estimated*yield);
                    }
                }
            });
            group.for_each([&](sycl::handler& h) {
                auto acc=ctx.get_access(h);
                return [=](particle& p) {
                    tag::foundation::for_each_type<ordered_groups>([&]<class Channels> {
                        if(!validator::is_valid(p)) return;
                        using first=std::tuple_element_t<0,Channels>;
                        if constexpr(std::is_base_of_v<deferred_pairing_collision_tag,first>) {
                            if constexpr(foundation::same_species_channel<first>::value) {
                                // All self channels form one group: count each MCC survivor once,
                                // including particles which do not emit a request.
                                auto counts=acc.template get<typename first::incident_species_tag>().particle_counts;
                                auto pos=foundation::projected_position<decltype(counts)::Dimension,SpeciesTag>(
                                    tag::get<tag::property::position>(p));
                                const auto& grid=counts.getGrid();
                                if(grid.inGrid(pos))
                                    sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,
                                        sycl::memory_scope::device,sycl::access::address_space::global_space>(
                                            counts(grid.c2i(grid.nC(pos)))).fetch_add(1);
                            }
                            foundation::collision_request_executor<Channels>::execute(p,acc);
                        } else {
                            foundation::collision_executor<Channels>::template execute<validator>(p,dt,acc);
                        }
                    });
                };
            });
        });
    }

    template<bool SameSpecies,
             class Buffer,class Incident,class CollisionBody>
    auto bind_pairing_channel(Buffer& buffer,Incident& incident,CollisionBody make_collision) {
        struct binding {
            Buffer& buffer;
            Incident& incident;
            [[no_unique_address]] CollisionBody make_collision;
            static constexpr bool same_species() { return SameSpecies; }
        };
        return binding{buffer,incident,std::move(make_collision)};
    }

    // All channels in a segment use the same grid, queue, and background species.
    // Requests must have unique incident endpoints across the segment.
    template<class Background,class MakeArgs,class... Channel>
    void deal(Background& background,foundation::pairing_segment<MakeArgs,Channel...> segment) {
        auto& channels=segment.channels;
        if constexpr(sizeof...(Channel)>0) {
            auto& particles=background.get_group();
            auto& engine=background.engine;
            using background_tag=typename std::remove_reference_t<decltype(engine)>::background_species_tag;
            using validator=typename std::remove_reference_t<decltype(particles)>::validator;
            constexpr bool same_species=(Channel::same_species() && ...);
            static_assert(same_species || (!Channel::same_species() && ...));
            const size_t extent=particles.extent();
            auto q=engine.indices_.get_queue();

            [&]<size_t... I>(std::index_sequence<I...>) {
                using request_counts=foundation::request_count_batch;
                const std::array buffers{&std::get<I>(channels).buffer...};
                const auto sizes=request_counts::read(engine,buffers);
                std::array<size_t,sizeof...(Channel)+1> offsets{};
                for(size_t c=0;c<buffers.size();++c)
                    offsets[c+1]=offsets[c]+(sizes ? (*sizes)[c] : buffers[c]->size());
                const size_t n=offsets.back();
                if(!n)return;
                if(n>UINT32_MAX)throw std::length_error("DPMCC segment exceeds 32-bit request index range");
                const size_t cells=engine.counts_.size();
                if(!extent || !cells) {
                    request_counts::clear(engine,sizes.has_value(),buffers);
                    return;
                }

                // Reuse the counters already read for this segment. Reserve before
                // capturing any product accessors in the collision kernel.
                if constexpr(requires { segment.collision_args.reserve_products(offsets); })
                    segment.collision_args.reserve_products(offsets);

                // Flat request numbers address the original channel buffers without copying them.
                const std::array inputs{std::get<I>(channels).buffer.data()...};
                auto channel_of=[=](size_t id) {
                    size_t c=0;
                    while(c+1<inputs.size() && id>=offsets[c+1])++c;
                    return c;
                };
                if(n>engine.indices_.size())
                    engine.indices_=decltype(engine.indices_)(q,std::max(n,2*engine.indices_.size()));
                auto* indices=engine.indices_.data();
                auto* counts=engine.counts_.data();
                auto* prefix=engine.prefix_.data();
                auto* data=particles.get_content().data();
                uint8_t* marked=nullptr;
                if constexpr(same_species)marked=background.prepare_incident_marks(extent);
                using atomic_count=sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,
                    sycl::memory_scope::device,sycl::access::address_space::global_space>;
                const std::array bases{std::get<I>(channels).incident.get_group().get_content().data()...};
                const std::array extents{std::get<I>(channels).incident.get_group().extent()...};
                auto cleared=q.fill(counts,uint32_t{},cells);
                auto counted=q.submit([&](sycl::handler& h) {
                    h.depends_on(cleared);
                    h.parallel_for(sycl::range<1>(n),[=](sycl::id<1> item) {
                        size_t id=item[0],c=channel_of(id);
                        auto& [cell,pair]=inputs[c][id-offsets[c]];
                        pair.second=nullptr;
                        if(cell>=cells)return;
                        if(foundation::endpoint_slot(bases[c],extents[c],pair.first)==extents[c]
                            || !validator::is_valid(*pair.first)) {
                            cell=UINT32_MAX;
                            return;
                        }
                        atomic_count(counts[cell]).fetch_add(1);
                        if constexpr(same_species)marked[pair.first-data]=1;
                    });
                });
                acpp::algorithms::util::allocation_group scratch{engine.scan_cache_.get(),q.get_device()};
                // Inclusive ends suffice: the first cell begins at zero.
                auto scanned=acpp::algorithms::inclusive_scan(q,scratch,counts,counts+cells,prefix,{counted});
                q.submit([&](sycl::handler& h) {
                    h.depends_on(scanned);
                    h.parallel_for(sycl::range<1>(n),[=](sycl::id<1> item) {
                        size_t id=item[0],c=channel_of(id);
                        auto cell=inputs[c][id-offsets[c]].first;
                        if(cell>=cells)return;
                        auto remaining=atomic_count(counts[cell]).fetch_sub(1);
                        indices[prefix[cell]-remaining]=uint32_t(id);
                    });
                }).wait_and_throw();

                std::random_device random;
                const uint64_t seed=(uint64_t(random())<<32)|uint64_t(random());
                const size_t shift=std::uniform_int_distribution<size_t>{0,extent-1}(random);
                const psum::particle_container::detail::slot_permutation permute(extent,seed);
                auto grid=engine.grid_;
                q.parallel_for(sycl::range<1>(extent),[=](sycl::id<1> item) {
                    size_t index=permute(item[0])+shift;
                    if(index>=extent)index-=extent;
                    if constexpr(same_species)if(marked[index])return;
                    auto& p=data[index];
                    if(!validator::is_valid(p))return;
                    auto pos=foundation::projected_position<decltype(grid)::Dimension,background_tag>(
                        psum::tag::get<psum::tag::property::position>(p));
                    if(!grid.inGrid(pos))return;
                    auto cell=grid.c2i(grid.nC(pos));
                    auto begin=cell ? prefix[cell-1] : 0;
                    auto size=prefix[cell]-begin;
                    atomic_count ticket(counts[cell]);
                    if(ticket.load()>=size)return;
                    auto k=ticket.fetch_add(1);
                    if(k>=size)return;
                    auto id=indices[begin+k];
                    auto assign=[&]<size_t J>() {
                        if(id>=offsets[J+1])return false;
                        inputs[J][id-offsets[J]].second.second=&p;
                        return true;
                    };
                    (void)(assign.template operator()<I>() || ...);
                }).wait_and_throw();

                q.submit([&](sycl::handler& h) {
                    auto collide=std::tuple{std::get<I>(channels).make_collision(h)...};
                    std::apply([&](const auto&... args) {
                        h.parallel_for(sycl::range<1>(n),[=](sycl::id<1> item) {
                            size_t id=item[0],c=channel_of(id);
                            auto& pair=inputs[c][id-offsets[c]].second;
                            if(!pair.second)return;
                            auto execute=[&]<size_t J>() {
                                if(c==J)std::get<J>(collide)(pair,args...);
                            };
                            (execute.template operator()<I>(),...);
                        });
                    },segment.collision_args(h));
                }).wait_and_throw();
                request_counts::clear(engine,sizes.has_value(),buffers);
            }(std::index_sequence_for<Channel...>{});
        }
    }

    // Standalone callbacks take just the pair.
    template<class Background,class... Channel>
    void deal(Background& background,std::tuple<Channel...> channels) {
        deal(background,foundation::pairing_segment{std::move(channels),
            [](sycl::handler&) { return std::tuple{}; }});
    }

    namespace foundation {
        // Build the per-channel body used by the segment execution kernel.
        template<class CollisionType,bool CheckValidity,class ContextType>
        auto pair_collision_body(sycl::handler& h,ContextType& ctx) {
            using incident_tag=incident_species_of<CollisionType>;
            using background_tag=background_species_of<CollisionType>;
            auto& first = ctx.template get<incident_tag>();
            auto& second = ctx.template get<background_tag>();
            auto incident = first.get_particle_access(h);
            auto background = second.get_particle_access(h);
            using first_validator = typename std::remove_reference_t<decltype(first.get_group())>::validator;
            using second_validator = typename std::remove_reference_t<decltype(second.get_group())>::validator;
            auto slot_recorder = [&]<class SpeciesTag>(auto& species) {
                if constexpr(foundation::consumes_species<CollisionType,SpeciesTag>) {
                    auto slots = species.get_group().get_invalid_indexes().get_access(h);
                    return [=](size_t slot) { slots.push_back(slot); };
                } else {
                    return [](size_t) {};
                }
            };
            auto record_first = slot_recorder.template operator()<incident_tag>(first);
            auto record_second = slot_recorder.template operator()<background_tag>(second);
            return [=](auto payload,const auto& acc,const sycl::stream& warnings) {
                const auto first_slot=foundation::endpoint_slot(incident.data,incident.extent,payload.first);
                const auto second_slot=foundation::endpoint_slot(background.data,background.extent,payload.second);
                if(first_slot==incident.extent || second_slot==background.extent)return;
                foundation::execute_pair<CollisionType,CheckValidity,first_validator,second_validator>(
                    payload,acc,warnings,
                    [&](bool erase_first,bool erase_second) {
                        if(erase_first) record_first(first_slot);
                        if(erase_second) record_second(second_slot);
                    });
            };
        }
    }

    namespace foundation {
        // Bind the time step to the resources used by MCC and DPMCC.
        template<class ContextType>
        struct collision_step_context {
            ContextType& resources;
            double dt;

            struct acc_type : ContextType::acc_type { double dt; };
            template<class ResourceTag> decltype(auto) get(){return resources.template get<ResourceTag>();}
            template<class ResourceTag> const auto& get() const {return resources.template get<ResourceTag>();}
            acc_type get_access(sycl::handler& h){return {resources.get_access(h),dt};}
        };

        template<class ContextType,class... Collision>
        struct pairing_arguments {
            collision_step_context<ContextType>& step;

            void reserve_products(const std::array<size_t,sizeof...(Collision)+1>& offsets) const {
                using products=typename collision_model_types<std::tuple<Collision...>>::product_tuple;
                tag::foundation::for_each_type<products>([&]<class Product> {
                    auto& buffer=step.template get<Product>().buffer;
                    // Include direct MCC products and products of earlier segments.
                    size_t required=buffer.size();
                    size_t index=0;
                    auto add=[&]<class Channel> {
                        const size_t requests=offsets[index+1]-offsets[index];
                        ++index;
                        constexpr size_t yield=max_product_count<Product,std::tuple<Channel>>;
                        if constexpr(yield>0) {
                            if(requests>(std::numeric_limits<size_t>::max()-required)/yield)
                                throw std::length_error("DPMCC product capacity overflow");
                            required+=requests*yield;
                        }
                    };
                    (add.template operator()<Collision>(),...);
                    buffer.reserve(required);
                });
            }

            auto operator()(sycl::handler& h) const {
                return std::tuple{step.get_access(h),sycl::stream(1024,128,h)};
            }
        };

        template<bool CheckValidity,class ContextType,class... Collision>
        auto bind_pairing_channels(collision_step_context<ContextType>& step,std::tuple<Collision...>*) {
            auto bind=[&]<class Channel>() {
                auto& channel=step.template get<Channel>();
                return bind_pairing_channel<same_species_channel<Channel>::value>(
                    channel.buffer,step.template get<incident_species_of<Channel>>(),
                    [&step](sycl::handler& h) {
                        return pair_collision_body<Channel,CheckValidity>(h,step);
                    });
            };
            return pairing_segment{std::tuple{bind.template operator()<Collision>()...},
                pairing_arguments<ContextType,Collision...>{step}};
        }

        template<class BackgroundTag,class ContextType,class... Collision>
        void execute_background_batch(collision_step_context<ContextType>& step,std::tuple<Collision...>*) {
            using channels=decltype(std::tuple_cat(std::declval<std::conditional_t<
                std::is_same_v<BackgroundTag,background_species_of<Collision>>,std::tuple<Collision>,std::tuple<>>>()...));
            auto& bg=step.template get<BackgroundTag>();

            using segments=tag::foundation::partition_tuple<channels,same_species_channel>;
            using same_species_channels=typename segments::matched;
            using cross_species_channels=typename segments::remaining;

            // Earlier batches or the first segment may have consumed queued incident particles.
            deal(bg,bind_pairing_channels<true>(step,static_cast<same_species_channels*>(nullptr)));
            deal(bg,bind_pairing_channels<true>(step,static_cast<cross_species_channels*>(nullptr)));
        }
    }

    // Generate requests once per incident species, execute background batches, then insert all products.
    // Exceptions do not roll back; discard or rebuild resources after overflow.
    template<class ModelType,class ContextType>
    requires (has_collisions<ModelType> && foundation::context<ContextType>)
    void execute_collision_model(ContextType& ctx,double dt){
        if(!std::isfinite(dt) || dt<0) throw std::invalid_argument("invalid DPMCC dt");
        if(dt==0) return;

        using all_channels=typename ModelType::collision_types_tuple;
        using model_types=foundation::dpmcc_model_types<all_channels>;
        using collision_types=typename model_types::collision_types_tuple;
        using incidents=typename foundation::collision_model_types<all_channels>::incident_tuple;
        // Lazy host-only cache, used solely for reservations before collisions start.
        std::array<std::optional<size_t>,std::tuple_size_v<incidents>> initial_counts{};
        auto initial_count=[&]<class IncidentTag>() {
            auto& count=initial_counts[tag::foundation::index_in_tuple<IncidentTag,incidents>::value];
            if(!count)count=ctx.template get<IncidentTag>().get_group().size();
            return *count;
        };

        using products=typename foundation::collision_model_types<all_channels>::product_tuple;
        foundation::collision_step_context<ContextType> step{ctx,dt};
        auto reserve_requests=[&]<class Channel>(size_t pending) {
            using incident_tag=foundation::incident_species_of<Channel>;
            auto& buffer=ctx.template get<Channel>().buffer;
            // Use the same step-constant probability as the device sampler.
            // The 50% margin is statistical; overflow checks remain mandatory.
            const double p=Channel::request_probability(std::as_const(step));
            if(!std::isfinite(p) || p<0 || p>1)
                throw std::invalid_argument("invalid DPMCC request probability");
            const size_t n=initial_count.template operator()<incident_tag>();
            // Each live incident can emit at most one request into this channel.
            const size_t slots=p>=2.0/3.0 ? n : static_cast<size_t>(std::ceil(1.5*p*n));
            if(slots>std::numeric_limits<size_t>::max()-pending)
                throw std::length_error("DPMCC request capacity overflow");
            buffer.reserve(pending+slots);
        };
        [&]<class... Channel>(std::tuple<Channel...>*) {
            using request_counts=foundation::request_count_batch;
            if constexpr(sizeof...(Channel)>=request_counts::minimum_channels) {
                using first=std::tuple_element_t<0,std::tuple<Channel...>>;
                auto& lead=ctx.template get<typename first::background_species_tag>().engine;
                if(auto counts=request_counts::read(lead,std::array{&ctx.template get<Channel>().buffer...})) {
                    size_t index=0;
                    (reserve_requests.template operator()<Channel>((*counts)[index++]),...);
                    return;
                }
            }
            (reserve_requests.template operator()<Channel>(ctx.template get<Channel>().buffer.size()),...);
        }(static_cast<collision_types*>(nullptr));
        execute_incident_collisions<all_channels>(step,dt);
        using backgrounds=typename foundation::collision_model_types<collision_types>::background_tuple;
        tag::foundation::for_each_type<backgrounds>([&]<class BackgroundTag> {
            foundation::execute_background_batch<BackgroundTag>(step,static_cast<collision_types*>(nullptr));
        });
        // Check all product buffers before insertion can reuse slots or move particle storage.
        tag::foundation::for_each_type<products>([&]<class Tag> {
            ctx.template get<Tag>().buffer.if_overflow();
        });
        flush_product_buffers<typename ContextType::tags_tuple>(ctx);
        using first_species_tag=std::tuple_element_t<0,typename model_types::species_tuple>;
        ctx.template get<first_species_tag>().get_group().get_content().get_queue().wait_and_throw();
    }
}
#endif
