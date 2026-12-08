#ifndef PSUM_PARTICLE_COLLISION_PAIRING_ENGINE_HPP
#define PSUM_PARTICLE_COLLISION_PAIRING_ENGINE_HPP

#include <sycl/sycl.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <memory>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#include "../../include/psum/particle_container.hpp"
#include "../field/device_array.hpp"
#include <AdaptiveCpp/algorithms/numeric.hpp>
#include "context/species_context.hpp"

namespace psum {

namespace particle_collision {

    namespace foundation {
        template<class MakeArgs,class... Channel>
        struct pairing_segment {
            std::tuple<Channel...> channels;
            MakeArgs collision_args;
        };
        template<class MakeArgs,class... Channel>
        pairing_segment(std::tuple<Channel...>,MakeArgs)->pairing_segment<MakeArgs,Channel...>;
    }

    template<class Background,class... Channel>
    void deal(Background&,std::tuple<Channel...>);

    template<class Background,class MakeArgs,class... Channel>
    void deal(Background&,foundation::pairing_segment<MakeArgs,Channel...>);

    namespace foundation {
        struct request_count_batch;

        template<class Particle>
        struct pairing_request {
            Particle* first;
            Particle* second;

            class buffer;
        };

        template<class Particle>
        class pairing_request<Particle>::buffer {
        public:
            using value_type=std::pair<uint32_t,pairing_request>;
            using acc_type=particle_container::device_vector_acc<value_type>;

        private:
            struct free_shared {
                sycl::context context;
                void operator()(bool* ptr) const { sycl::free(ptr,context); }
            };

            friend struct request_count_batch;
            field::device_array<value_type> data_;
            field::device_array<size_t> size_;
            std::unique_ptr<bool,free_shared> overflow_;

        public:
            buffer(const sycl::queue& q,size_t capacity)
                : data_(q,capacity),size_(q,1),
                  overflow_(sycl::malloc_shared<bool>(1,q),free_shared{q.get_context()}) {
                if(!overflow_)throw std::bad_alloc();
                *overflow_=false;
                clear();
            }

            sycl::queue get_queue() const { return data_.get_queue(); }
            size_t capacity() const { return data_.size(); }
            bool overflowed() const { return *overflow_; }
            void if_overflow() const {
                if(overflowed())throw std::overflow_error("DPMCC request buffer overflow");
            }

            size_t size() const {
                if_overflow();
                size_t count=0;
                get_queue().memcpy(&count,size_.data(),sizeof(count)).wait();
                return count;
            }

            value_type* data() const {
                if_overflow();
                return data_.data();
            }

            acc_type get_access(sycl::handler&) const {
                return {data(),size_.data(),overflow_.get(),capacity()};
            }

            void reserve(size_t capacity) {
                if_overflow();
                if(capacity<=this->capacity())return;
                auto q=get_queue();
                field::device_array<value_type> next(q,capacity);
                if(const auto count=size())
                    q.memcpy(next.data(),data_.data(),count*sizeof(value_type)).wait();
                data_=std::move(next);
            }

            void resize(size_t count) {
                if_overflow();
                if(count>capacity())reserve(std::max(count,2*capacity()));
                get_queue().copy(&count,size_.data(),1).wait();
            }

            void clear() { resize(0); }

            // Host staging for explicitly supplied requests.
            void copy(const std::vector<value_type>& requests) {
                auto q=get_queue();
                buffer next(q,std::max(size_t{8192},requests.size()));
                if(!requests.empty())q.memcpy(next.data(),requests.data(),requests.size()*sizeof(value_type)).wait();
                next.resize(requests.size());
                *this=std::move(next);
            }

            std::vector<value_type> to_host() const {
                std::vector<value_type> requests(size());
                if(!requests.empty())get_queue().memcpy(requests.data(),data_.data(),requests.size()*sizeof(value_type)).wait();
                return requests;
            }
        };

        struct request_count_batch {
            static constexpr size_t minimum_channels=2;

        private:
            template<class Engine,size_t N>
            static auto counter_pointers(const std::array<typename Engine::request_buffer*,N>& buffers) {
                std::array<size_t*,N> counters;
                for(size_t i=0;i<N;++i) {
                    buffers[i]->if_overflow();
                    counters[i]=buffers[i]->size_.data();
                }
                return counters;
            }

        public:
            template<class Engine,size_t N>
            static auto read(Engine& engine,const std::array<typename Engine::request_buffer*,N>& buffers)
                -> std::optional<std::array<size_t,N>> {
                if constexpr(N>=minimum_channels) {
                    auto q=engine.indices_.get_queue();
                    if(!q.get_device().is_gpu())return std::nullopt;
                    for(auto* buffer:buffers)
                        if(buffer->get_queue()!=q)return std::nullopt;
                    if(!engine.request_counts_ || engine.request_counts_->size()<N)
                        engine.request_counts_.emplace(q,N);
                    auto* packed=engine.request_counts_->data();
                    const auto counters=counter_pointers<Engine>(buffers);
                    auto gather=q.parallel_for(sycl::range<1>(N),[=](sycl::id<1> i) {
                        packed[i[0]]=*counters[i[0]];
                    });
                    std::array<size_t,N> counts;
                    q.memcpy(counts.data(),packed,sizeof(size_t)*N,gather).wait_and_throw();
                    return counts;
                }
                return std::nullopt;
            }

            template<class Engine,size_t N>
            static void clear(Engine& engine,bool batched,const std::array<typename Engine::request_buffer*,N>& buffers) {
                if constexpr(N>=minimum_channels) {
                    if(batched) {
                        const auto counters=counter_pointers<Engine>(buffers);
                        // A manually bound segment can pass the same counter more than once.
                        engine.indices_.get_queue().single_task([=] {
                            for(auto* counter:counters)*counter=0;
                        }).wait_and_throw();
                        return;
                    }
                }
                for(auto* buffer:buffers)buffer->clear();
            }
        };
    }

    // Both particle groups must keep their storage and slot identities stable
    // from request generation through the last collision callback.
    template<typename ParticleGroupType, typename GridType,typename BackgroundSpeciesTag>
    struct pairing_engine {
        using particle_type=typename ParticleGroupType::value_type;
        using payload_type=foundation::pairing_request<particle_type>;
        using request_buffer=typename payload_type::buffer;
    private:
        template<class Background,class MakeArgs,class... Channel>
        friend void deal(Background&,foundation::pairing_segment<MakeArgs,Channel...>);
        friend struct foundation::request_count_batch;
        using background_species_tag=BackgroundSpeciesTag;
        // Counts become scatter cursors, then start at zero again for background tickets.
        field::device_array<uint32_t> counts_,prefix_,indices_;
        std::unique_ptr<acpp::algorithms::util::allocation_cache> scan_cache_=
            std::make_unique<acpp::algorithms::util::allocation_cache>(acpp::algorithms::util::allocation_type::device);
        std::optional<field::device_array<size_t>> request_counts_;
        GridType grid_;

        static size_t cell_count(const GridType& grid) {
            size_t cells=1;
            for(auto n:grid.get_cell_num())cells*=n;
            return cells;
        }

    public:
        pairing_engine(sycl::queue q,GridType grid)
            :counts_(q,cell_count(grid)),prefix_(q,counts_.size()),indices_(q),grid_(grid) {}

        // Device order of live requests in the last prepared segment (used by pairing diagnostics).
        const uint32_t* partition_indices() const {return indices_.data();}
    };

}

}

#endif
