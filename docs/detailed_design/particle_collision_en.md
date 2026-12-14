English | [中文](particle_collision.md)

## Particle Collision System Design

### Overview

The [framework overview](../design_en.md#collision-system-implementation) introduces the collision processes. Choose an interface by identifying the particles the collision needs to read or update.

| Process | Interface | Particles available to one callback |
| --- | --- | --- |
| Electron-impact excitation in a gas of prescribed density | Direct MCC | The incident electron |
| Velocity exchange between an ion and a local atom | Cross-species DPMCC | An ion and an atom in the same cell |
| Molecular scattering in a single gas | Same-species DPMCC | Two distinct molecules from one group |
| Small-angle scattering between charged particles | `coulomb_collision_solver` | A pair of charged particles selected by the solver |

The public header is [particle_collision.hpp](../../include/psum/particle_collision.hpp). The implementation lives in [src/particle_collision](../../src/particle_collision/). The first sections cover the shared MCC and DPMCC execution path. The Coulomb solver has its own interface.

#### Model and runtime resources

`collision_model` lists channel types at compile time. Multiple independent sets of runtime data can use the same model. For example, ion elastic scattering and charge exchange each own a request queue but share the argon background grid and pairing engine.

![Separate elastic and charge exchange queues share the argon pairing engine and store products by species](../asset/collision_architecture_en.png)

#### One collision step

![Reserve queues, process incident particles, pair by background species, then check and insert products](../asset/collision_step_en.png)

`dt` is the time covered by the collision call. For example, a call every three equal PIC steps takes `3 * dt_pic`. Zero returns immediately. A negative or nonfinite value raises `std::invalid_argument`. Update density fields and step parameters before the call.

### A runnable channel

This single-cell test places an ion and a stationary atom in the same cell. It uses normalized test values of one for the proposal probability, cross section, relative speed, density and time step. The two particles must pair and exchange velocities. Use the appropriate physical cross sections and time step for an argon simulation.

```cpp
#include <psum/psum.hpp>
#include <cassert>
#include <vector>

using namespace psum::prelude;
using Particle = tagged_struct<
    tag_bind<property::position, Eigen::Vector3d>,
    tag_bind<property::velocity, Eigen::Vector3d>,
    tag_bind<property::random_seed, uint32_t>>;
using Group = particle_group<Particle, pos_x_nan_is_invalid>;
using Density = cell_field3D<double>;
struct Binding { Group* group; Density* density; };

struct Exchange : deferred_pairing_collision_tag {
    using incident_species_tag = species_tags::Argon_pos_1;
    using background_species_tag = species_tags::Argon;

    static double request_probability(const auto&) { return 1.0; }
    static double pair_collision_cross_section(const auto&, const auto&) {
        return 1.0;
    }
    static void pair_collide(auto& pair, const auto&) {
        auto& a = get<property::velocity>(*pair.first);
        auto& b = get<property::velocity>(*pair.second);
        const Eigen::Vector3d old = a;
        a = b;
        b = old;
    }
};

int main() {
    sycl::queue q;
    Group ions(q), atoms(q);
    Density density(q, grid3D({0.,0.,0.}, {1.,1.,1.}, {1,1,1}));
    density.setConstant(1.0);
    Particle p{};
    get<property::position>(p).setConstant(0.5);
    get<property::velocity>(p) = Eigen::Vector3d(1,0,0);
    get<property::random_seed>(p) = 12345u;
    ions.insert<false>(std::vector<Particle>{p});
    get<property::velocity>(p).setZero();
    get<property::random_seed>(p) = 67890u;
    atoms.insert<false>(std::vector<Particle>{p});

    using Model = collision_model<Exchange>;
    species_contexts<Model, Group, Density> species{
        Binding{&ions, nullptr}, Binding{&atoms, &density}};
    collision_channel_contexts<Model, Group, decltype(species)> channels(q, species);
    context_composition ctx{species, channels};
    execute_collision_model<Model>(ctx, 1.0);

    const auto i = ions.get_content().to_host();
    const auto a = atoms.get_content().to_host();
    assert(get<property::velocity>(i[0]).x() == 0.0);
    assert(get<property::velocity>(a[0]).x() == 1.0);
}
```

Save the program as `exchange.cpp` at the repository root. With AdaptiveCpp and Eigen available, compile and run it as follows. The assertions check the incident and background velocities independently.

```bash
acpp -std=c++20 -O1 -I include -I /usr/include/eigen3 exchange.cpp -o exchange
./exchange
```

#### Binding species and keeping contexts alive

1. Pass bindings in `Model::species_tuple` order. The framework concatenates incident tags, background tags and product tags, keeping the first occurrence of each. The example binds `Argon_pos_1` before `Argon`.
2. Each species needs a particle group. Each background species also needs a density field. The ion only serves as an incident species, so its density pointer may be null. For a self-collision, bind the species once with both a group and a density field.
3. Use the same SYCL queue for all groups and fields. Binding distinct species tags to one group throws during construction. Different backgrounds may use different grids with the same C++ field type `Density`.
4. `species_contexts` borrows the groups and fields and owns product buffers and any required pairing resources. `collision_channel_contexts` owns the request queues. `context_composition` holds context pointers and rejects duplicate tags at compile time.

Construct groups, fields and contexts outside the time loop. Update the fields and call `execute_collision_model` inside the loop. A factory returning a callable must keep its referenced resources alive. See the [N₂ model factory](../../application/benchmark/DSMC/custom_dpmcc.hpp).

### Channel interfaces and sampling

Each channel type may occur once in a model and declares `incident_species_tag` and `background_species_tag`. Channels with the same incident species, background species and execution method form a sampling group. Each incident particle can select at most one channel per group. Different groups may act on the same particle in sequence. Declare a cross-species DPMCC pair in one direction. Declaring both directions triggers a compile-time check.

| Channel marker | Required static methods | When they run |
| --- | --- | --- |
| Direct MCC | `collision_cross_section(v2)`, `collide(p, ctx)` | Update the particle in place after group sampling |
| `deferred_pairing_collision_tag` | `request_probability(ctx)`, `pair_collision_cross_section(pair, ctx)`, `pair_collide(pair, ctx)` | Sample a request, evaluate the cross section after pairing and update the endpoints on acceptance |
| Additional `reaction_collision_tag` | Use the same callbacks and declare the consumed and product tuples | The reaction callback receives the declared erasure and insertion permissions |

#### Direct MCC

This channel takes squared speed as input and reverses velocity on acceptance. Use `collision_model<Reverse>` to run it alone. With `collision_model<Reverse, Exchange>`, the exchange channel sees the particle after the direct update. The velocity assertions above apply to `Exchange` alone.

```cpp
struct Reverse {
    using incident_species_tag = species_tags::Argon_pos_1;
    using background_species_tag = species_tags::Argon;

    static double collision_cross_section(double v2) {
        return v2 > 0.0 ? 1.0 : 0.0;
    }
    static void collide(Particle& p, const auto&) {
        get<property::velocity>(p) *= -1.0;
    }
};
```

For speed $v$ and background number density $n_b$, let $S=\sum_j\sigma_j(v^2)$ be the total group cross section. The executor selects a channel with probability $\sigma_j/S$, then compares a uniform draw with $S|v|n_b\Delta t$. It skips a group with zero total cross section. Supply finite, nonnegative cross sections and choose a time step appropriate for this linear probability. Acceptance saturates when the expression exceeds one.

#### DPMCC request and acceptance probabilities

`request_probability(ctx)` returns the absolute probability $P_j$ that an incident particle issues a request for channel $j$ during this step. For example, two channels in one group with probabilities 0.10 and 0.05 leave a probability of 0.85 for no request. A stationary particle can issue a request. Host reservation, device sampling and pair acceptance must all read the same $P_j$.

Let $g=|\mathbf v_1-\mathbf v_2|$. Return only the physical cross section $\sigma_j$ in m² from `pair_collision_cross_section`. The framework samples background density at the incident position and computes the conditional acceptance probability

$$
p_{\mathrm{accept},j}=\frac{F\,\sigma_j\,g\,n_b\,\Delta t}{P_j}.
$$

For cross-species pairs $F=1$. For same-species pairs $F=(N_c-1)/(2N_c)$, where $N_c$ counts valid particles in the cell at request generation. Cells with $N_c<2$ are skipped. The count includes every in-grid survivor of direct MCC before request sampling, including particles that issue no request. The snapshot stays fixed through later consumption in this step. Use a density field consistent with the population being counted.

For example, a cross-species channel with $\sigma g n_b\Delta t=0.02$ and $P=0.1$ accepts a matched pair with probability 0.2. If every request finds a partner, each incident reacts with probability 0.02. When partners are scarce, unmatched requests are skipped without increasing the acceptance probability.

### Pairing engine and spatial grid

#### Disjoint endpoint updates

Each background batch runs all same-species channels first and all cross-species channels second. Each segment calls `deal` separately. See [collision_model.hpp](../../src/particle_collision/collision_model.hpp) and [pairing_engine.hpp](../../src/particle_collision/pairing_engine.hpp).

1. **Enqueue requests.** Each request records the background cell ID and `{&p, nullptr}`. Requests from the same incident particle to different backgrounds may carry different cell IDs. Pairing uses the recorded cell.
2. **Bin by cell.** Queue lengths give the original requests consecutive IDs across channels. Filter invalid endpoints and out-of-range cells, scan the valid counts per cell and scatter request IDs into the resulting ranges. Only 32-bit IDs move through the partition. Endpoints stay in the original queues. Each segment must contain fewer than $2^{32}$ raw requests.
3. **Assign partners.** Eligible background particles claim a ticket by atomically incrementing a shared counter in their cell. A ticket within the request range identifies the original channel and request to receive `pair.second`. A background particle can claim at most one request per segment. Declaration order gives no channel priority.
4. **Run collisions.** Skip unmatched requests, check endpoints and sample acceptance. A rejected pair gets no retry in this segment. Clear processed queues before advancing. Later segments recheck endpoints and can use surviving particles again.

A host-generated seed permutes background slots independently of particle random streams. With too few partners, the order of writes into each cell can affect which requests find partners. Permuting the background alone does not guarantee uniform selection of the matched subset. Fixing particle seeds alone does not determine the full pairing order.

#### Why a self-collision needs nonrequesting particles

All same-species channels in the segment share incident marks. The engine marks the valid requesting endpoints first. Only the remaining valid particles can serve as partners. The marks use one byte per raw slot, are allocated on demand and are cleared for each nonempty same-species segment. Only species with self-collision channels require the `uint32_t` cell-count field.

In a cell of 10 live particles, 3 requests can yield at most 3 pairs, 8 requests at most 2 pairs and 10 requests no pairs. With $R$ requests and all particles still valid at pairing, the upper bound is $\min(R,N_c-R)$. Choose the request probability with both the acceptance bound and the available partner population in mind.

#### Axisymmetric projection

For Cartesian particle positions and an axial-radial density grid, specialize the background species projection before instantiating the model and switch the example to a two-dimensional field and grid.

```cpp
namespace psum::particle_collision {
template<> struct position_projection<species_tags::Argon> {
    static std::array<double, 2> project(const Eigen::Vector3d& x) {
        return {x.x(), sycl::hypot(x.y(), x.z())};
    }
};
}
```

Request binning, partner binning and density lookup use the background projection. Cell-centered fields use nearest-cell lookup and node fields use interpolation. Use consistent physical coordinates across species. See the [axisymmetric test](../../test/particle_collision/mcc_dpmcc/test_axisymmetric_dsmc.cpp).

### Advanced usage

#### Declaring reactions and products

This synthetic reaction converts an incident particle into another species. `Convert` inherits the incident and background tags, request probability and cross section from `Exchange`. The partner survives. Physical reactions also need suitable product velocities, internal energies, weights and random seeds.

```cpp
struct Product : psum::tag::foundation::abstract_tag {
    static constexpr auto tag_name = "product";
};
struct Convert : Exchange, reaction_collision_tag {
    using consumed_species_tags = std::tuple<incident_species_tag>;
    using product_species_tags = std::tuple<Product>;

    static void pair_collide(auto& pair, const auto& ctx) {
        ctx.template insert_particle<Product>(*pair.first);
        ctx.template erase_particle<incident_species_tag>(pair.first);
    }
};
```

For `collision_model<Convert>`, bind `Binding{&products, nullptr}` after the ions and atoms, where `products` is a separate `Group`. Declare both tuples, using `std::tuple<>` for an empty set.

| Operation | API and constraints |
| --- | --- |
| Erase the incident in direct MCC | `ctx.template erase_particle<Incident>()` can only consume the current incident species |
| Erase a DPMCC endpoint | Pass `pair.first` or `pair.second` to `erase_particle<Tag>`. The tag and pointer must identify an endpoint of the current pair. Pointers distinguish endpoints of the same species |
| Add a product | `ctx.template insert_particle<Tag>(p)` appends to the species buffer. Repeating a tag twice in `product_species_tags` permits at most two insertions of that species per event |

Erasure takes effect when the callback returns. Repeated erasures of one endpoint record a single slot. Products enter their groups only after all background batches finish. In a network $A\to B\to C$, a newly created $B$ can first turn into $C$ in the next step. The [competing reactions test](../../test/particle_collision/mcc_dpmcc/reaction_network/network.cpp) checks this with particle IDs and channel counts.

#### Passing step-dependent parameters

When the proposal probability varies with background density, compute it on the host and pass it through a `tagged_context`. Both the host resource and its device accessor must expose the data used by the callback. The framework supplies `ctx.dt`.

```cpp
struct RateTag : psum::tag::foundation::abstract_tag {
    static constexpr auto tag_name = "rate";
};
struct Rate {
    double probability;
    struct acc_type { double probability; };
    acc_type get_access(sycl::handler&) { return {probability}; }
};
struct Tunable : Exchange {
    static double request_probability(const auto& ctx) {
        return ctx.template get<RateTag>().probability;
    }
};
```

Change the runnable example to `collision_model<Tunable>`. After constructing `species` and `channels`, replace context composition and execution with the following code. Update `rates` only between calls.

```cpp
tagged_context<tag_bind<RateTag, Rate>> rates{Rate{1.0}};
context_composition ctx{species, channels, rates};
rates.get<RateTag>().probability = 1.0;
execute_collision_model<Model>(ctx, 1.0);
```

#### Running the stages manually

The complete entry point handles reservation, kernel synchronization and insertion. To inspect requests between generation and pairing, see `test_request_cell_snapshot` in the [request tests](../../test/particle_collision/mcc_dpmcc/test_dpmcc_requests.cpp). This fragment applies to the original `Exchange` example with a single cross-species channel and a single background.

```cpp
namespace pc = psum::particle_collision;
using Channels = Model::collision_types_tuple;
pc::foundation::collision_step_context<decltype(ctx)> step{ctx, 1.0};
execute_incident_collisions<Channels>(step, step.dt);
const auto pending = channels.get<Exchange>().buffer.size();
assert(pending == 1);
deal(species.get<species_tags::Argon>(),
     pc::foundation::bind_pairing_channels<true>(step, static_cast<Channels*>(nullptr)));
flush_product_buffers<Model::species_tuple>(ctx);
```

When splitting the stages, provide sufficient request capacity. Requests hold particle pointers. From enqueueing through the end of all affected batches, keep particle storage and slot ownership stable. Defer growth, compaction, reordering and slot reuse. Manually supplied requests must have distinct incident endpoints within each segment. Wait for each segment to finish and coordinate concurrent contexts accessing the same particles. Low-level self-collision calls also require the cell counts at request time.

### Buffers and device memory

Each DPMCC channel has a request queue. Each product species has a shared product buffer. Both start at 8192 slots by default. **Add the current buffer size to the new slots below** to obtain the reservation target. Sufficient capacity is reused. Clearing a buffer resets its size.

| Buffer | Reservation point | New slots |
| --- | --- | --- |
| DPMCC requests | Once per channel at the start of the step | `min(N, ceil(1.5 × P × N))` |
| Direct MCC products | Before visiting the incident species | `ceil(N / 10)` times the sum of group maxima |
| DPMCC products | Before pairing each segment | Sum each channel's queued request count times its maximum per-event yield |

`N` is the incident group's live count `size()`. Its `extent()` also includes invalid slots. Compute yields independently for each product species. At compile time, `max_product_count` counts occurrences of the product tag in each tuple. With at most one direct MCC channel selected per group, take the maximum within each group and sum over groups. Each callback must respect its declared limits.

For example, 50,001 incident particles, a request probability of 0.125 and one pending request give a target of `1 + ceil(1.5 × 0.125 × 50001) = 9377` slots. If the segment actually contains 6,250 requests and each may create two particles of one species, an empty product buffer needs 12,500 slots. Direct MCC with a maximum of two products per incident would reserve `ceil(50001 / 10) × 2 = 10002` slots.

Insertion accounts for reusable invalid slots. If the live count plus the incoming count exceeds group capacity `C`, the target is `max(live + incoming, C + min(C / 32, 1048576))` with integer division. Peak memory estimates must also account for pairing indices, temporary scan storage and the overlap of old and new allocations during growth.

### Coulomb collision solver

[coulomb_collision_solver.hpp](../../src/particle_collision/coulomb_collision_solver.hpp) implements Nanbu scattering separately. For each charged species, `species_binding` holds a group reference, a role, mass (kg), signed charge (C) and a reference to a cell-centered temperature field (eV). Use equal macro-particle weights across species. Bind each group only once. The groups and temperature fields must outlive the solver.

The example uses the previous `Particle` type, a uniform 3D `grid`, temperature fields `Te` and `Ti` of type `cell_field3D<double>` on that grid and the positive elementary charge `e`. Each macro-particle represents `weight` physical particles and each cell has volume `volume`.

```cpp
using Solver = coulomb_collision_solver<Particle, pos_x_nan_is_invalid, 3>;
using Role = coulomb_role;
Solver solver(q, grid, {
    {electrons, Role::electron, me, -e, Te},
    {ions,      Role::ion,      mi,  e, Ti}
});
solver.solve(dt,
    [=](size_t, size_t count) { return count * weight / volume; },
    [](const Particle& p) { return get<property::velocity>(p); },
    [](Particle& p, const Eigen::Vector3d& v) { get<property::velocity>(p) = v; });
```

`num2dens(cell, count)` converts the per-species count in a cell to number density. Use the local volume if cell volumes vary. The other two callbacks read and write three-dimensional velocities. Each `solve` call runs the following stages.

1. Count valid in-grid particles and combine the density, charge and temperature contributions of each species to compute the Debye length. `solver.lambdaD()` returns the field. Cells with no valid contribution contain `NaN`.
2. Pool particles by `coulomb_role` into electron and ion pools. The role determines eligible partners. Each scattering event uses the masses and charges of the two actual species.
3. Scatter within the ion pool, within the electron pool and finally across the two pools. For an odd population of at least three in one pool and cell, the first three particles scatter in three half-step pairs and the rest in full-step pairs. Across pools, the smaller local population determines the number of pairs.

### Troubleshooting and verification

| Symptom | What to check |
| --- | --- |
| Empty request queue | Check projected coordinates, grid bounds and the group probability sum. A nonfinite channel probability or a value outside [0, 1] throws during host reservation. If valid probabilities sum to more than one, device sampling skips the group |
| Many requests but few collisions | Count requests, matched pairs and accepted pairs separately. Check the requesting fraction in self-collisions, available partners and relative speeds |
| Acceptance above one | Check cross-section units, density, collision step and request probability. Finite values above one trigger a warning and clipping. Invalid cross sections and nonfinite or negative acceptance probabilities cause rejection |
| Buffer overflow | Both the 1.5× request margin and the 10% direct MCC reservation are estimates. Check actual requests, insertions and declared yields. An exception does not roll back previous collisions. Restore a consistent state before retrying |

Run the relevant [collision tests](../../test/particle_collision/README.md) from the repository root.

```bash
make -C test/particle_collision test6 test_dpmcc_requests test_dpmcc_stages
make -C test/particle_collision test_reaction_network test7 test10
make -C test/particle_collision test9 test_coulomb_pool
```

| Behavior | Example or regression |
| --- | --- |
| Species binding, reaction permissions and endpoint erasure | [test_dpmcc_context.cpp](../../test/particle_collision/mcc_dpmcc/test_dpmcc_context.cpp) |
| Stage order, exclusivity and product capacity | [test_dpmcc_stages.cpp](../../test/particle_collision/mcc_dpmcc/test_dpmcc_stages.cpp) |
| Independent grids, requests and acceptance | [test_dpmcc_requests.cpp](../../test/particle_collision/mcc_dpmcc/test_dpmcc_requests.cpp) |
| Nitrogen collisions and energy conservation | [test_simple_dsmc.cpp](../../test/particle_collision/mcc_dpmcc/test_simple_dsmc.cpp) |
| Coulomb scattering, pooling and analytical relaxation | [Coulomb tests](../../test/particle_collision/coulomb_collision/) |
