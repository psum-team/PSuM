[English](particle_collision_en.md) | 中文

## 粒子碰撞系统设计

### 概述

[框架设计](../design.md#碰撞系统的实现)介绍了三个碰撞过程。选择接口时，先看碰撞需要读取或修改哪些粒子。

| 物理过程 | 选用的接口 | 一次回调能操作的粒子 |
| --- | --- | --- |
| 电子与给定密度的背景气体发生激发 | 直接 MCC | 当前入射电子 |
| 离子与所在单元的原子交换速度 | 异种 DPMCC | 一对离子和原子 |
| 同一气体中的分子互相散射 | 同种 DPMCC | 同一粒子组中的两个不同分子 |
| 带电粒子间的小角散射 | `coulomb_collision_solver` | 求解器选中的一对带电粒子 |

代码入口为 [particle_collision.hpp](../../include/psum/particle_collision.hpp)，实现位于 [src/particle_collision](../../src/particle_collision/)。下文先讲 MCC 与 DPMCC 共享的执行流程，最后介绍库仑求解器的独立接口。

#### 模型与运行时资源

`collision_model` 是编译期的通道列表。同一个模型可以配合多套独立的运行时数据。以离子弹性散射和电荷交换共用背景氩原子为例，两条通道各有一条请求队列，共用氩原子的网格和配对引擎。

![弹性散射和电荷交换的独立请求队列共用氩原子配对引擎，产物按物种暂存](../asset/collision_architecture.png)

#### 一次碰撞步

![一个碰撞步依次预留请求、遍历入射粒子、按背景物种配对、检查并回填产物](../asset/collision_step.png)

`dt` 是本次碰撞覆盖的时间。例如每 3 个等长 PIC 步调用一次时，传入 `3 * dt_pic`。`dt == 0` 直接返回，负值或非有限值触发 `std::invalid_argument`。应用在调用前更新密度场和本步参数。

### 从一个可运行的通道开始

下面的单元测试在一个网格单元内放置一个离子和一个静止原子。为检验配对和回调，采用归一化测试量，令请求概率、截面、相对速率、背景密度及步长都为 1。两个粒子一定配对并交换速度。实际氩气计算需要相应的物理截面和时间步长。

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

将代码保存为仓库根目录下的 `exchange.cpp`，在配置好 AdaptiveCpp 和 Eigen 的环境中执行以下命令。两个断言分别检查入射端和背景端的速度。

```bash
acpp -std=c++20 -O1 -I include -I /usr/include/eigen3 exchange.cpp -o exchange
./exchange
```

#### 绑定物种与保存上下文

1. 按 `Model::species_tuple` 的顺序传入绑定。框架先列入射物种，再列背景物种，最后列产物物种，按第一次出现的位置去重。示例的顺序是 `Argon_pos_1`、`Argon`。
2. 每个物种需要一个粒子组。每个充当背景的物种还需要密度场。示例中离子只作入射粒子，所以密度指针可为空。同种碰撞只绑定一次，同时提供粒子组和密度场。
3. 各组和密度场使用同一 SYCL 队列。两个物种标签绑定同一粒子组会在构造时抛出异常。不同背景可以有不同的网格，场的 C++ 类型须与 `Density` 一致。
4. `species_contexts` 借用粒子组和密度场，持有产物缓冲及按需创建的配对资源。`collision_channel_contexts` 持有请求缓冲。`context_composition` 只保存上下文指针，重复标签会触发编译期检查。

循环计算时，在循环外创建粒子组、密度场及两类上下文，循环内更新场量并调用 `execute_collision_model`。工厂函数返回可调用对象时，须确保所引用的资源仍然存活。可参考 [N₂ 模型的 make 函数](../../application/benchmark/DSMC/custom_dpmcc.hpp)。

### 通道接口与抽样

每种通道类型在模型中只能出现一次。通道声明 `incident_species_tag` 和 `background_species_tag`。入射物种、背景物种和执行方式都相同的通道组成一个抽样组，每个入射粒子在每组至多选中一个通道。不同组可以依次作用于同一粒子。DPMCC 的异种配对只声明一个方向，同时声明正反两个方向会触发编译期检查。

| 通道标记 | 必需的静态成员函数 | 调用时机 |
| --- | --- | --- |
| 直接 MCC | `collision_cross_section(v2)`、`collide(p, ctx)` | 按组抽样后就地更新粒子 |
| `deferred_pairing_collision_tag` | `request_probability(ctx)`、`pair_collision_cross_section(pair, ctx)`、`pair_collide(pair, ctx)` | 先抽请求，配对后计算截面，接受后更新两端 |
| 另加 `reaction_collision_tag` | 沿用对应的回调，并声明消耗和产物元组 | 反应回调中开放对应的增删权限 |

#### 直接 MCC

下列通道以速度平方为输入，接受后反转速度。单独使用时将示例中的模型改为 `collision_model<Reverse>`。若改为 `collision_model<Reverse, Exchange>`，电荷交换请求将使用反转后的粒子状态。原示例的速度断言对应单独运行 `Exchange` 的情形。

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

对于同组通道，记速度为 $v$，背景数密度为 $n_b$，总截面为 $S=\sum_j\sigma_j(v^2)$。执行器按 $\sigma_j/S$ 选择通道，再用均匀随机数与 $S|v|n_b\Delta t$ 比较。总截面为零时跳过该组。截面应有限且非负。这里使用线性概率，步长要使该量保持在适用范围，超过 1 时抽样会饱和。

#### DPMCC 的请求与接受

`request_probability(ctx)` 返回本步每个入射粒子发出该通道请求的绝对概率 $P_j$。例如同组两条通道分别给出 0.10 和 0.05，每次抽样有 0.85 的概率不发请求。静止粒子也能发请求。主机端预留、设备端生成请求和配对后计算接受概率时，必须读到相同的 $P_j$。

设 $g=|\mathbf v_1-\mathbf v_2|$。`pair_collision_cross_section` 只返回物理截面 $\sigma_j$（m²）。框架在入射粒子位置取背景数密度，计算条件接受概率

$$
p_{\mathrm{accept},j}=\frac{F\,\sigma_j\,g\,n_b\,\Delta t}{P_j}.
$$

异种配对取 $F=1$。同种配对取 $F=(N_c-1)/(2N_c)$，其中 $N_c$ 为请求生成时该单元的有效粒子数。$N_c<2$ 时跳过。同种计数在直接 MCC 之后、请求抽样之前采集，包含未发请求的粒子。该快照在本步后续反应消耗粒子时保持不变。密度场应与所统计的粒子状态相符。

例如异种通道的 $\sigma g n_b\Delta t=0.02$，取 $P=0.1$，配对成功后接受概率为 0.2。若全部请求都能配对，单个入射粒子的反应概率为 0.02。背景不足时，未配对请求被跳过，框架不会额外放大接受概率。

### 配对引擎与空间网格

#### 配对如何避免重复写入

一个背景批次先执行所有同种通道，再执行所有异种通道。每段分别调用 `deal`。以下过程见 [collision_model.hpp](../../src/particle_collision/collision_model.hpp) 和 [pairing_engine.hpp](../../src/particle_collision/pairing_engine.hpp)。

1. **请求入队**。生成请求时记录背景网格的单元编号与 `{&p, nullptr}`。同一个入射粒子向不同背景发请求时，单元编号可以不同。配对使用入队时的单元编号。
2. **按格分箱**。根据各通道队列长度给原始请求连续编号。过滤失效端点和越界单元，对各格有效请求数做前缀和，再把请求编号写入对应区间。设备只重排 32 位编号，端点仍保存在原队列。每段原始请求总数须小于 $2^{32}$。
3. **分配背景粒子**。每个合格背景粒子在本格原子递增一个共享计数器，取得一个序号。序号落在请求区间内时，沿编号找到原通道，填入 `pair.second`。同一段内每个背景粒子至多领取一次请求，通道声明顺序不赋予优先权。
4. **执行碰撞**。跳过没有背景端点的请求，检查端点并进行接受抽样。拒绝后该对在本段不重配。清空请求后再进入下一段。后续段会重新检查端点，存活的粒子可继续参与碰撞。

背景遍历使用主机随机种子生成槽位置换，独立于粒子随机数流。背景不足时，格内请求写入次序可能影响入选结果，随机遍历背景无法保证请求子集均匀。固定粒子种子也无法单独确定全部配对。

#### 同种通道为何不能令所有粒子都发请求

同种段在所有通道间共享入射标记。先把仍有效的请求端点标为入射粒子，剩余有效粒子才能作背景。标记按原始槽位索引，每槽 1 字节，按需分配并在每个非空同种段清零。单元计数场使用 `uint32_t`，仅含同种 DPMCC 通道的物种需要它。

一个单元内有 10 个有效粒子时，3 个请求最多配成 3 对，8 个请求最多配成 2 对，10 个请求则配不成对。一般地，$R$ 个请求最多配成 $\min(R,N_c-R)$ 对，前提是这批粒子在配对前都仍有效。选择请求概率时，要同时考虑接受概率上限和剩余背景数量。

#### 轴对称投影

若粒子保存三维笛卡尔坐标，背景密度场使用轴向与径向坐标，可在实例化模型前为背景物种特化投影，并将示例的场和网格相应改成二维。

```cpp
namespace psum::particle_collision {
template<> struct position_projection<species_tags::Argon> {
    static std::array<double, 2> project(const Eigen::Vector3d& x) {
        return {x.x(), sycl::hypot(x.y(), x.z())};
    }
};
}
```

请求入格、背景入格和密度查询均使用背景物种的投影。单元中心场使用最近单元，节点场使用插值。各物种的位置应采用相同的物理坐标约定。参见[轴对称碰撞测试](../../test/particle_collision/mcc_dpmcc/test_axisymmetric_dsmc.cpp)。

### 高阶用法

#### 声明反应与产物

下面用一个合成反应演示入射粒子转为新物种的过程。`Convert` 复用 `Exchange` 的入射标签、背景标签、请求概率和截面。背景粒子参与配对并保留。实际反应模型还需按物理过程设置产物的速度、内能、权重和随机种子。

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

使用 `collision_model<Convert>` 时，在离子和原子之后再绑定 `Binding{&products, nullptr}`，其中 `products` 是单独的 `Group`。通道中两个元组都要声明，空集写作 `std::tuple<>`。

| 操作 | 接口与约束 |
| --- | --- |
| 删除直接 MCC 的入射粒子 | `ctx.template erase_particle<Incident>()`，只允许消耗当前入射物种 |
| 删除 DPMCC 端点 | 向 `erase_particle<Tag>` 传入 `pair.first` 或 `pair.second`。标签和指针必须对应当前配对端点，同种配对用指针区分两端 |
| 添加产物 | `ctx.template insert_particle<Tag>(p)` 写入物种共享缓冲。`product_species_tags` 中同一标签出现两次，表示每次反应最多插入该物种两个粒子 |

回调返回时删除生效，同一端点的重复删除只登记一次。产物在全部背景批次结束后才回填。例如反应网络 $A\to B\to C$ 中，刚生成的 $B$ 要到下一步才能转为 $C$。[竞争反应测试](../../test/particle_collision/mcc_dpmcc/reaction_network/network.cpp)用粒子编号和各通道计数检查了这一点。

#### 传入随时间步变化的参数

当请求概率随背景密度变化时，在主机端计算当步值并通过 `tagged_context` 提供给模型。资源的主机对象和设备访问器都要暴露回调所用的数据。`ctx.dt` 由框架提供。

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

将最小示例改成 `collision_model<Tunable>`，创建 `species` 和 `channels` 后，用以下代码替换上下文构造与执行部分。循环内只在两次调用之间更新 `rates`。

```cpp
tagged_context<tag_bind<RateTag, Rate>> rates{Rate{1.0}};
context_composition ctx{species, channels, rates};
rates.get<RateTag>().probability = 1.0;
execute_collision_model<Model>(ctx, 1.0);
```

#### 手工控制执行阶段

使用完整入口时，框架管理预留、核函数同步和回填。若需要在发出请求后读取队列，参考[请求测试](../../test/particle_collision/mcc_dpmcc/test_dpmcc_requests.cpp)中的 `test_request_cell_snapshot`。下列片段适用于上文只有一个异种通道、一个背景的 `Exchange` 示例。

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

手工分阶段时，调用者要保证请求缓冲容量足够。请求持有粒子指针，从入队到所有关联批次结束，禁止对粒子组扩容、压缩、重排或复用空槽。手工预置请求时，同段入射端点必须唯一。各段需要按顺序等待完成，多个上下文并发访问同一批粒子时由调用者协调。直接执行同种配对还须提供请求时的单元粒子计数。

### 缓冲区与显存

请求缓冲按 DPMCC 通道创建，产物缓冲按模型中的产物物种创建。两类缓冲默认各分配 8192 个槽。各次预留的目标是**已有条目数加下表中的新增槽数**。容量足够时复用，清空只重置计数。

| 缓冲 | 预留时机 | 新增槽数 |
| --- | --- | --- |
| DPMCC 请求 | 步初，每通道一次 | `min(N, ceil(1.5 × P × N))` |
| 直接 MCC 产物 | 遍历该入射物种之前 | `ceil(N / 10) × 各组最大产额之和` |
| DPMCC 产物 | 每段配对之前 | 对本段各通道求和，每项为实际入队请求数乘以该通道的单次最大产额 |

这里的 `N` 是入射组的有效粒子数 `size()`，`extent()` 还包含无效槽。每种产物分别计算最大产额。`max_product_count` 在编译期统计产物元组中各标签的重复次数。直接 MCC 组内至多命中一个通道，因此对该物种取组内最大值，再将各组相加。回调须遵守声明的上限。

例如 50,001 个有效入射粒子以 0.125 的概率发请求，队列另有 1 条请求，目标容量是 `1 + ceil(1.5 × 0.125 × 50001) = 9377`。若该段实际共有 6,250 条请求，每条最多生成两个同种产物，空的产物缓冲需预留 12,500 个槽。直接 MCC 若每粒子最多生成两个该物种产物，目标则为 `ceil(50001 / 10) × 2 = 10002`。

回填时先考虑可复用的无效槽。若有效数加产物数超过主组容量 `C`，主组至少增长到所需容量，同时预留增长余量，目标为 `max(有效数 + 产物数, C + min(C / 32, 1048576))`，除法取整。估算峰值时还需计入配对索引、扫描临时空间及扩容期间同时存在的新旧数组。

### 库仑碰撞求解器

[coulomb_collision_solver.hpp](../../src/particle_collision/coulomb_collision_solver.hpp) 提供独立的 Nanbu 散射实现。对每个带电物种，`species_binding` 保存粒子组引用、角色、质量（kg）、带符号电荷（C）和单元中心温度场引用（eV）。所有物种应使用相同宏粒子权重，粒子组不能重复绑定。粒子组和温度场必须比求解器存活得更久。

下例沿用前文的 `Particle`。设 `grid` 为均匀三维网格，`Te` 和 `Ti` 为该网格上的 `cell_field3D<double>`，`e` 为正的元电荷量。`weight` 为每个宏粒子代表的实际粒子数，`volume` 为单元体积。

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

`num2dens(cell, count)` 把某物种的单元计数换算为数密度，非等体积网格要使用对应单元的体积。后两个回调分别读出三维速度和写回散射结果。每次 `solve` 执行以下操作。

1. 统计各单元内的有效粒子数，将每个物种的密度、电荷和温度贡献合并，计算德拜长度。`solver.lambdaD()` 返回该场，缺少有效贡献的单元值为 `NaN`。
2. 按 `coulomb_role` 合并为电子池和离子池。角色决定配对范围，散射时仍用两端所属物种的实际质量与电荷。
3. 依次执行离子池内、电子池内、电子与离子跨池散射。池内奇数且至少有三个粒子时，前三个粒子两两做半步散射，剩余粒子两两做整步散射。跨池时单元内配对数取两个池粒子数的较小值。

### 常见问题与验证

| 现象 | 检查方法 |
| --- | --- |
| 请求为空 | 检查投影位置、网格范围及组内概率和。单通道概率非有限或越出 [0, 1] 会在主机预留时抛出异常，单项合法但总和超过 1 时设备跳过整组 |
| 请求很多而碰撞少 | 分别统计入队数、成功配对数和接受数。检查同种入射占比、可用背景数与相对速率 |
| 接受概率超过 1 | 检查截面单位、密度、碰撞步长与请求概率。有限概率超过 1 时框架告警并截断；非法截面、非有限或负的接受概率会被拒绝 |
| 缓冲溢出 | 1.5 倍请求余量和直接 MCC 的 10% 预留都是统计估计。检查实际请求数、插入次数和声明产额。溢出会抛出异常，已执行的碰撞无法自动回滚，应从一致状态重建后再计算 |

从仓库根目录按需运行[碰撞模块测试](../../test/particle_collision/README.md)。

```bash
make -C test/particle_collision test6 test_dpmcc_requests test_dpmcc_stages
make -C test/particle_collision test_reaction_network test7 test10
make -C test/particle_collision test9 test_coulomb_pool
```

| 需要核对的行为 | 示例或回归 |
| --- | --- |
| 物种绑定、反应权限、端点删除 | [test_dpmcc_context.cpp](../../test/particle_collision/mcc_dpmcc/test_dpmcc_context.cpp) |
| 阶段顺序、互斥和产物容量 | [test_dpmcc_stages.cpp](../../test/particle_collision/mcc_dpmcc/test_dpmcc_stages.cpp) |
| 不同背景网格、请求与接受概率 | [test_dpmcc_requests.cpp](../../test/particle_collision/mcc_dpmcc/test_dpmcc_requests.cpp) |
| 氮气碰撞与能量守恒 | [test_simple_dsmc.cpp](../../test/particle_collision/mcc_dpmcc/test_simple_dsmc.cpp) |
| 库仑散射、池内配对、解析弛豫 | [库仑碰撞测试](../../test/particle_collision/coulomb_collision/) |
