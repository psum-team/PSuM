# Runtime 用户文档

## 1 概念及用途

runtime 是指PSuM的 C 接口二进制库。通过将 PSuM 的核心功能封装成 C 函数和 C 结构体、形成编译产物 `runtime/bin/psumrt.so`, 能简化许多场景下编程和部署的技术性细节, runtime本身也被用来实现PSuM的Python支持。

runtime 采用了细粒度的接口设计，每个函数只做一件事，例如创建一个场、推进一步粒子或解一次泊松方程。目前，runtime并不携带PSuM的全部能力，特别是当前实验性阶段的特性，不过仍然足以用于较复杂和较大规模的PIC仿真。

目前具备的能力：

- 对象管理：网格、场、粒子种群、标量、粒子向量的建立、查询和文件读写。
- 标准 PIC 操作：沉积以及推进；推进会自动处理粒子边界。
- 泊松方程求解器的配置和求解，包括任意形状的导体和电介质体。
- 粒子边界：用 STL 文件描述几何，每个曲面上一种材质。runtime支持几种最典型的材质。

## 2 基本模型

### 2.1 引擎

所有对象和状态都放在一个引擎里，在c接口中对应为 `psum_engine_t`。一个引擎用一个 SYCL 队列，也就是一台计算设备。程序先调用 `psum_engine_create`，最后调用 `psum_engine_destroy`。

### 2.2 宇宙

runtime的c-api具有一定的泛型能力，例如1、2、3维的粒子有统一的沉积和推动函数。不同维度和不同策略的组合，可以形成成百上千种核函数，并导致漫长的编译过程和巨大的编译产物（可能达到数百MB）。

为此，库在编译时需要指定一套配置用来裁剪。这些配置被称之为宇宙参数，包括：支持哪些维度、位置和速度使用单精度还是双精度浮点数、推进和沉积时场的插值阶数、粒子是否自带质量、电荷、权重等。

不同的宇宙不改变接口的可用性，但可能略微调整调用的含义。
例如在没有绑定电荷字段的宇宙里（不逐粒子储存这类种群信息，是一种常规的显存优化技术），粒子不自带电荷属性；粒子推动时，电荷必须使用全局值（来自调用参数或种群定义时设置）。
对于绑定了电荷字段的宇宙而言，则可以不提供全局值，并为每个粒子指定不同的电荷量。

默认构建时的宇宙参数定义在 `runtime/include/psum_runtime/macros.h`。

### 2.3 五种对象

| 族 | 是什么 | 描述符类型 |
|---|---|---|
| 网格（grid） | 一个矩形网格：维度、每个方向的下界、上界和格子数 | `psum_obj_grid_desc` |
| 场（field） | 定义在一个网格节点上的量，每个节点 1 到 3 个分量；在设备上或在主机上 | `psum_obj_field_desc` |
| 粒子种群（species） | 一组同类粒子，以及整个种群共用的质量、电荷、权重 | `psum_obj_species_desc` |
| 标量（scalar） | 一个有名字、有类型的数，类型是 12 种 C 类型之一 | `psum_obj_scalar_desc` |
| 粒子向量（particle_vector） | 一批粒子，不属于任何种群，用来导入和导出 | `psum_obj_particle_vector_desc` |

在一个族里，一个名字最多对应一个对象。

### 2.4 对象描述符

描述符是一个纯 C 结构体，分三部分：

- `name`：对象的名字，是对象的身份。
- 类型不变量（TYPE invariant）：决定对象对应哪个 C++ 类型。例如场的维度、分量数、标量类型、在设备上还是主机上。
- 值不变量（VALUE invariant）：对象建立后不再改变的设置。例如网格的范围和格子数、种群的全局质量。

描述符不是对象本身，对象的数据在引擎里。描述符是查询用的钥匙，引擎拿它来核对你要的是哪个对象。每个接收描述符的函数都会先做这个核对，结果有四种：

| 情况 | 返回码 |
|---|---|
| 名字下没有对象 | `PSUM_ERR_NOT_FOUND` |
| 对象存在，描述符与它完全一致 | `PSUM_OK`，继续执行 |
| 对象存在，但 TYPE 不变量不同 | `PSUM_ERR_CONFLICT_TYPE` |
| TYPE 相同，但 VALUE 不变量不同 | `PSUM_ERR_CONFLICT_VALUE` |

所以传给接口的描述符必须是“真实的”。拿真实描述符有两种办法：`psum_engine_*_create` 返回时会把传入的描述符改成真实值；或者用 `psum_engine_*_desc_get` 按名字查询。

### 2.5 操作描述符

推进、沉积、泊松初始化、边界初始化这些操作的参数放在 `psum_opt_*_desc` 结构体里。操作描述符里不出现对象描述符，对象一律用名字字符串指称。引擎按名字找到对象，再做同样的核对。

“这一项没有给”有固定的写法：

- 可选的数填 `NAN`。
- 可选的字符串填 `NULL` 或空串。
- 可选的数组填 `NULL`。

0通常**不**表示“没有给”。

### 2.6 一个PIC算例的通常流程

1. 创建引擎，查询宇宙信息（如果需要）。
2. 创建网格。
3. 创建场（要指明所在的网格）、粒子种群、需要使用的标量。
4. 配置泊松求解器。引擎为一维、二维、三维各预置了一个实例，**不支持**复用或重新设置。
5. 如果需要粒子边界：先登记 population，再初始化边界。population 说明一个种群在边界问题里是电子、离子还是原子。
6. 加入粒子。
7. 使用沉积、推动、泊松求解等接口完成PIC求解循环。
8. 保存结果，销毁引擎。

## 3 构建与使用

### 3.1 构建

runtime 的动态库要链接主项目编出来的目标文件（求解器后端和压缩库）。如果此前没有构建主项目，需要在仓库根目录构建一次：

```sh
source env_load.sh
./build.sh                     # 完整构建，含主项目及 runtime/bin/psumrt.so
```

`config.mk` 里把 `USE_RUNTIME` 设为 0，则不编 runtime。

如果主项目已经构建过，也可以单独编译 runtime：

```sh
cd runtime
make                            # bin/psumrt.so
```

宇宙配置通过编译宏给出，放在 `UNIVERSE_FLAGS` 里，例如：

```sh
make UNIVERSE_FLAGS="-DPSUM_BIND_WEIGHT=1"
```

### 3.2 链接

C 程序只要包含头文件、链接这个库：

```sh
gcc -std=c11 -I runtime/include app.c runtime/bin/psumrt.so -Wl,-rpath,$PWD/runtime/bin -lm
```

## 4 错误处理

### 4.1 返回码

除了两个返回引擎句柄的函数，每个函数都返回 `int`，0 是成功，负数是失败。返回码的含义：

| 返回码 | 值 | 含义 |
|---|---|---|
| `PSUM_OK` | 0 | 成功 |
| `PSUM_ERR_ARG` | -1 | 空指针，或者参数的取值不对 |
| `PSUM_ERR_NOT_FOUND` | -2 | 名字下没有这个对象 |
| `PSUM_ERR_EXISTS` | -3 | 已经有一个完全相同的对象；或者一件只能做一次的事已经做过 |
| `PSUM_ERR_UNSUPPORTED` | -4 | 这个宇宙里没有这种类型；或者求解器后端建不起来 |
| `PSUM_ERR_BACKEND` | -5 | 线性求解器后端在求解时出错 |
| `PSUM_ERR_OVERFLOW` | -6 | 设备上的一个缓冲装满了 |
| `PSUM_ERR_IO` | -7 | 文件读写失败 |
| `PSUM_ERR_CONFLICT_TYPE` | -8 | 同名对象存在，但 TYPE 不变量不同 |
| `PSUM_ERR_CONFLICT_VALUE` | -9 | 同名对象存在，TYPE 相同，但 VALUE 不变量不同 |
| `PSUM_ERR_EXCEPTION` | -10 | 库内部的其它异常 |

### 4.2 失败信息

通过 `psum_engine_last_error_take` 能获取更详细的失败信息。引擎会记住最近一次失败的文字说明。
一次调用里如果有多层各报了一句，它们用“; ”连起来。例如：

```text
invalid argument in field about on_h; + PSUM_ERR_ARG in field about c
```

在“取走”失败信息之前，引擎会持续向其中添加新的信息。应当尽早取走失败信息。

### 4.3 读取最近一次失败的三个函数

| 函数 | 作用 |
|---|---|
| `psum_engine_last_error(e, &err)` | 把最近一次失败抄进调用者的 `psum_error`：码 `status`，加一句最长 1024 字节的说明 `message`。不改变引擎的状态 |
| `psum_engine_last_error_take(e, &failure)` | 把最近一次失败的码和全部说明取走，引擎随即忘掉它。`psum_failure` 里 `status` 是码，`count` 是说明的句数，`notes` 是每句的字符串，`lengths` 是每句的长度。这些内存是引擎分配的 |
| `psum_engine_last_error_release(e, &failure)` | 仅用于释放 `take` 分配的内存 |

### 4.4 推荐写法

```c
static int check(psum_engine_t e, int code, const char* what) {
    if (code == PSUM_OK) return 0;
    psum_error err;
    psum_engine_last_error(e, &err);
    printf("%s failed: %s: %s\n", what, psum_status_name(code), err.message);
    return 1;
}
```

## 5 接口参考

本节对接口做简要分类并介绍其功能，及失败时常见的原因。

### 5.1 引擎

| 函数 | 做什么 |
|---|---|
| `psum_engine_create` | 建一个引擎。失败返回 `NULL`，没有别的说明 |
| `psum_engine_destroy` | 销毁引擎，连同它持有的全部对象 |
| `psum_engine_universe_info` | 填 `psum_universe_info`：支持的维度、标量类型、插值阶数、是否回绕、粒子自带哪些属性 |
| `psum_engine_queue_info` | 填 `psum_queue_info`：设备名、厂商、平台、设备类型、队列是否按序执行 |
| `psum_engine_save` | 把引擎里所有可保存的对象写进一个 mas 文件 |
| `psum_engine_restore` | 从 `psum_engine_save` 写的文件建一个引擎 |

mas 文件是 PSuM 自己的归档格式，一个文件里可以放多个带名字的对象。凡对象描述符（`psum_obj_*_desc`）可指称的内容, 均可存于mas中, 并可由restore恢复.
泊松求解、边界条件等，属于设置项，无法存于mas中。
- 引擎会和它恢复用的文件保持关联，之后把对象存进这个文件会被拒绝，返回 `PSUM_ERR_IO`。也就是必须save到不同的文件中。

`universe_info` 里：`dim_mask` 是位掩码，最低位是 1 维，第二位是 2 维，第三位是 3 维，8 表示全都支持；
`pos_scalar` 和 `vel_scalar` 是 0 表示 double，1 表示 float；
`e_order` 和 `b_order` 是推进和沉积用的插值阶数。
`queue_info` 里的 `kind` 是 0 主机、1 CPU、2 GPU、3 加速器。

### 5.2 网格

| 函数 | 做什么 |
|---|---|
| `psum_engine_grid_create(e, &g)` | 按描述符建网格。名字已被占用时返回 `PSUM_ERR_EXISTS` 或 `CONFLICT_*`，并把描述符改成那个已有网格的真实值 |
| `psum_engine_grid_desc_get(e, "g", &g)` | 按名字查出网格的描述符 |

描述符里的 `lower`、`upper`、`cell_count` 各填 `dim` 个数。**`cell_count` 是每个方向的格子数，节点数比它大 1。** 例如 `cell_count = 100` 的方向上有 101 个节点，第 i 个节点在 `lower + i × (upper − lower) / 100`。网格要求每个方向至少一个格子，下界小于上界。

### 5.3 场

#### 建立与查询

| 函数 | 做什么 |
|---|---|
| `psum_engine_field_create(e, &f, &g)` | 在网格 `g` 上建场。`f->dim` 需与网格的维度相同，或取0，填了不同的值返回 `PSUM_ERR_ARG`。建好后 `f` 里填上了从网格复制来的范围和节点数 |
| `psum_engine_field_desc_get` | 按名字查描述符 |
| `psum_engine_field_shape` | 填 `psum_field_shape`。这里的 `node_counts` 是节点数，与网格描述符的 `cell_count` 差 1 |

描述符里要自己填的是 `name`、`on_device`（1 在设备上，0 在主机上）、`quantity_size`（每个节点几个分量; 1 维场只能是 1）、`scalar_kind`（`PSUM_SCALAR_DOUBLE` 或 `PSUM_SCALAR_FLOAT`，float 需要宇宙允许）。`on_device` 不填就是 0，也就是主机场。推进和沉积只读设备上的场。

#### 整体赋值与运算

| 函数 | 做什么 |
|---|---|
| `psum_engine_field_fill(e, &f, v)` | 每个节点的每个分量设成 v |
| `psum_engine_field_fill_vector(e, &f, values)` | 每个节点设成同样的 `quantity_size` 个值 |
| `psum_engine_field_set_zero` | 全部置 0 |
| `psum_engine_field_add(e, &f, v)` | 每个节点加 v |
| `psum_engine_field_axpby(e, a, &x, b, &y)` | 每个节点计算 y = a·x + b·y。x 可以就是 y |
| `psum_engine_field_copy(e, &dst, &src)` | 逐节点拷贝，double 和 float 之间会转换 |
| `psum_engine_field_reduce(e, &f, op, out)` | 对所有节点求和、最大值或最小值（`PSUM_REDUCE_SUM` / `MAX` / `MIN`），每个分量一个结果 |
| `psum_engine_field_integral(e, &f, geometry, boundary, out)` | 体积积分，每个分量一个结果。体积的算法与下面 `psum_engine_field_deposit_to_density` 的相同 |
| `psum_engine_field_deposit_to_density(e, &f, geometry, boundary, scale)` | 沉积量转密度，见下 |
| `psum_engine_field_potential_to_e(e, &phi, &e_field, boundary_kinds)` | 中心差分求电场 $E = -\nabla\phi$，见下 |

`axpby` 和 `copy` 要求两个场的维度、分量数、节点总数相同。主机场和设备场可以混用。注意它们只比节点总数，不要求网格完全相同。

`psum_engine_field_deposit_to_density` 把场乘上 `scale` 再除以每个节点代表的体积，于是每个格子里的电荷变成电荷密度。体积的算法由两个参数选择，需要显式给出：

- `geometry`：`PSUM_GEOMETRY_CARTESIAN` 是笛卡尔坐标；`PSUM_GEOMETRY_AXISYMMETRIC` 是轴对称，只能用于 2 维场，体积里含 2πr 因子。
- `boundary`：`PSUM_BOUNDARY_FULL_VOLUME` 给边界上的节点整个格子的体积；`PSUM_BOUNDARY_HALF_VOLUME` 给半个。它只影响边界上的节点。

`psum_engine_field_potential_to_e` 用于动量守恒 PIC，由标量电势场 `phi`（`quantity_size == 1`）按二阶中心差分计算电场 `e_field`（须与 `phi` 同网格几何、`quantity_size >= dim`，如 2 维可写 `QS = 2` 或 `QS = 3`，超出维度的分量置 0；不可同名原地别名；支持主机/设备场）。`boundary_kinds` 为长度 `2 * dim` 的数组，下标按 `PSUM_FACE_*`（传 `NULL` 表示全部面用一阶单侧差分）：

- `PSUM_DIFF_ONE_SIDED_1ST`：一阶单侧差分（默认）。
- `PSUM_DIFF_ONE_SIDED_2ND`：二阶单侧差分（仅 1 个格子时退化为一阶）。
- `PSUM_DIFF_PERIODIC`：周期中心差分，端节点跨重叠端点差分且 $E(0) = E(N)$；同一轴的两面须成对指定。
- `PSUM_DIFF_SYMMETRIC`：镜像对称，法向电场置 0（适用于 2 维轴对称 `PSUM_FACE_2D_S` 轴面与齐次 Neumann 对称面）。

#### 读取与写出

| 函数 | 做什么 |
|---|---|
| `psum_engine_field_get_node(e, &f, idx, v)` | 读一个节点，`idx` 每个方向一个下标，`v` 有 `quantity_size` 个数 |
| `psum_engine_field_get_block(e, &f, out)` | 整个场写进调用者的数组：节点按 C 顺序排列，最后一个方向最快；每个节点 `quantity_size` 个数。大小用 `psum_engine_field_shape` 查 |
| `psum_engine_field_set_block(e, &f, in)` | 从调用者的数组整个写入场 |
| `psum_engine_field_interp(e, &f, order, points, count, out)` | 求场在一列点上的值，见下 |
| `psum_engine_field_plot(e, &f, file, names, time)` | 写成一个 plt 格式的文本文件，可以用 Tecplot 一类的软件读。`names` 是各分量的名字，用逗号分开 |

`interp` 的参数：`points` 是 `count × dim` 个数，每个点 `dim` 个坐标。`out` 得到 `count × quantity_size` 个数。`order` 是插值阶数：0 取最近节点上的值；1 到 4 是 B 样条。传入的两个指针都需要是普通的主机数组。落在网格范围之外的点被拒绝，返回 `PSUM_ERR_ARG`。

#### 文件

| 函数 | 做什么 |
|---|---|
| `psum_engine_field_save_mas(e, &f, file)` | 把场写进一个 mas 文件，文件里只有这一个对象。已有同名文件会被覆盖 |
| `psum_engine_field_load_mas(e, &f, file)` | 从文件读入场的内容 |

`load_mas` 只作用于已经存在的对象，**不会**建新对象，但load过程可能会使得描述符过时。此时将返回 `PSUM_ERR_CONFLICT_*`，需要用 `desc_get` 重新获取真实描述符。

### 5.4 标量

| 函数 | 做什么 |
|---|---|
| `psum_engine_scalar_create(e, &s)` | 建标量。描述符里填 `name` 和 `kind`（`PSUM_SCALAR_*` 之一） |
| `psum_engine_scalar_desc_get` | 按名字查描述符 |
| `psum_engine_scalar_get_int` / `_get_double` | 读值。标量的类型不是这种类型时返回 `PSUM_ERR_CONFLICT_TYPE` |
| `psum_engine_scalar_set_int` / `_set_double` | 写值。同样要求类型一致。不会建新对象 |
| `psum_engine_scalar_get` / `_set` | 不限类型的读写，值放在联合体 `psum_scalar_value` 里 |

标量的主要用途是让求解器、边界条件等中的标量参数可以修改和储存。例如泊松方程的导体电势存在一个标量里，外部修改这个标量后，下一次求解会使用新值。

### 5.5 粒子

#### 种群

| 函数 | 做什么 |
|---|---|
| `psum_engine_species_create(e, &s)` | 建一个粒子种群。描述符里填 `name`、`dim`，以及三个全局常数：`has_global_mass` / `global_mass`、`has_global_charge` / `global_charge`、`has_global_weight` / `global_weight`。某个 `has_` 为 0 表示不为这个种群提供该项的全局值 |
| `psum_engine_species_desc_get` | 按名字查描述符 |
| `psum_engine_species_count(e, &s, &n)` | 有效粒子的个数 |
| `psum_engine_species_compress(e, &s)` | 把已经失效的粒子从数组里去掉 |
| `psum_engine_species_save_mas` / `species_load_mas` | 把整个种群的粒子写进一个 mas 文件，或从文件读回来。规则与场的相同 |

#### 粒子的进出

| 函数 | 做什么 |
|---|---|
| `psum_engine_species_import(e, &s, &data, &dep, &accepted)` | 从主机结构数组 `psum_particles_import` 导入一批粒子到种群（支持当前宇宙绑定的全部属性）。`dep` 可为 `NULL`（纯追加）；非 `NULL` 时按 `dep`（`psum_opt_deposit_desc`）先做网格门控，存活粒子一步沉积并插入，`accepted`（可为 `NULL`）返回实际加入个数 |
| `psum_engine_species_append(e, &s, count, pos, vel, &dep, &accepted)` | 仅传 `pos`/`vel`（各 `count × dim` 个数）批量追加到种群（仅无拓展绑定属性的宇宙可用，否则返回 `PSUM_ERR_UNSUPPORTED`）。`dep` 与 `accepted` 均可为 `NULL`，聚合沉积语义与 `species_import` 一致 |
| `psum_engine_species_size(e, &s, &n, &dim)` | 有效粒子的个数和维度，用来准备数组 |
| `psum_engine_species_export(e, &s, &data)` | 读出全部有效粒子，紧密排列 |
| `psum_engine_leave_buffer_get(e, &s, &out)` | 读出上一次推进中离开计算区域的粒子，见 5.6 |

粒子推动时，可能发生删除。粒子的删除是延迟的：离开计算区域或被边界吸收的粒子只是被标记为失效，不会立即释放对应的内存空间; 在某些粒子数持续减少的情况下，这可能导致性能损失。此时可以用 `compress` 显式发起回收。
- `count`、`export` 都只算有效的粒子，读出来的数据是紧密排列的，不受标记失效的粒子的影响。

读出函数用 `psum_particles_export`，导入函数用对应的 `psum_particles_import`（各数组指针为 `const`）。导出时调用者先只问个数（把所有数组指针设为 `NULL`），按个数准备数组，再调一次：

```c
psum_particles_export data = {0};
psum_engine_species_export(e, &s, &data);         /* 只填 count 和 dim */
double* pos = malloc(data.count * data.dim * sizeof(double));
data.pos = pos;
psum_engine_species_export(e, &s, &data);         /* 填 pos */
```

数组需是调用者的主机内存。导出时 `mass`、`charge`、`weight`、`random_seed` 只有在这个宇宙绑定了相应属性时才能置为非 `NULL`，否则返回 `PSUM_ERR_ARG`。导入时除遵循同样约束外，当 `count > 0` 时 `pos`、`vel` 以及当前宇宙绑定的全部属性都必须提供非 `NULL` 数组（`dim` 填 0 则按目标对象维度，填非 0 则核对一致）。

#### 通过粒子向量导入导出

粒子向量是独立的一批粒子，它主要作为粒子数据的缓冲区而存在。

| 函数 | 做什么 |
|---|---|
| `psum_engine_particle_vector_create(e, &v)` | 建一个空的粒子向量，描述符里填 `name`、`dim`、`on_device`（1 在设备上，0 在主机上） |
| `psum_engine_particle_vector_desc_get` | 按名字查描述符 |
| `psum_engine_particle_vector_count` | 粒子个数 |
| `psum_engine_particle_vector_export` | 读出全部粒子，用法同上 |
| `psum_engine_particle_vector_import(e, &v, &data)` | 从 `psum_particles_import` 追加一批粒子到粒子向量（支持主机与设备向量） |
| `psum_engine_particle_vector_clear` | 清空 |
| `psum_engine_species_insert(e, &s, &v, &dep, &accepted)` | 把向量里的粒子追加到种群里，向量本身不清空。两者的维度必须相同。`dep` 为 `NULL` 时纯插入；非 `NULL` 时聚合门控与沉积（设备向量零拷贝直入核），`accepted`（可为 `NULL`）返回存活个数 |
| `psum_engine_particle_vector_load_mas` / `_save_mas` | 和 mas 文件交互 |
| `psum_engine_particle_mas_prototype(e, dim, file)` | 写出一个 mas 文件，里面是一个带全部属性的默认粒子。它是给外部程序看的模板，对照模板文件填充数据区后，可以作为粒子数据安全读入 |
| `psum_engine_particle_vector_mas_prototype(e, dim, file)` | 同上，里面是一个空的粒子向量 |

`species_import`、`species_append` 与 `species_insert` 的聚合沉积直接复用 `psum_opt_deposit_desc`（均可将 `dep` 置 `NULL` 表示纯插入、不沉积不门控）：其中 `species` 置 `NULL` 或空串时默认沿用目标种群名，非空时须与目标种群名一致（否则返回 `PSUM_ERR_ARG`）；`field`（设备端 double 标量场名）、`e_id`、`weight`、`kind`（`weight` 为 `NAN` 时取 `PSUM_DEPOSIT_CHARGE` 或 `PSUM_DEPOSIT_COUNT`）含义与 `psum_engine_deposit` 一致。落在沉积场网格外的候选粒子不会被加入种群（也不进入 leave buffer）。

粒子边界中的record型材质，也会将记录的粒子数据放置到粒子向量中。外部可以通过 `particle_vector_export` 这样的接口获取粒子，并在外部完成runtime尚不支持的粒子边界处理行为。

### 5.6 沉积与推进

四个操作各用一个操作描述符。

| 函数 | 做什么 | 描述符 |
|---|---|---|
| `psum_engine_deposit` | 把整个种群的粒子沉积到场上，粒子不动 | `psum_opt_deposit_desc` |
| `psum_engine_drift` | 自由飞行，x += v·dt。可以附带沉积 | `psum_opt_drift_desc` |
| `psum_engine_leapfrog` | 一步 leapfrog：先用电场改变速度，再移动。可以附带沉积 | `psum_opt_leapfrog_desc` |
| `psum_engine_boris` | 一步 Boris：电场和磁场一起作用。可以附带沉积 | `psum_opt_boris_desc` |

#### 沉积的方式

PIC中常见的粒子沉积, 有沉积电荷（权重 * 粒子电荷量）和沉积数量（权重）两种；前者可用于计算电荷密度贡献，后者用于计算数密度。

- 推进时附带的沉积（`deposit_field`）一律沉积权重乘电荷。
- 单独的 `psum_engine_deposit`（以及 `species_import` / `species_append` / `species_insert` 传入 `psum_opt_deposit_desc` 时）：如 `weight` 给了具体的数，就把它原样加上；`weight` 是 `NAN` 时由 `kind` 决定：
  - `PSUM_DEPOSIT_CHARGE`：权重乘电荷。
  - `PSUM_DEPOSIT_COUNT`：只加权重，得到的是每个格子里的粒子数。

沉积调用中，计算前不会自动清空场量。

#### `weight`、`deposit_weight`、`q_m` 的取值

引擎按下面的顺序裁决使用什么值：

1. 如果不是NaN，使用描述符里给的值。
2. 否则，种群的全局值（`has_global_*` 为 1 的那些）。
3. 否则，尝试使用粒子自带的属性（但只有绑定了该属性的宇宙才有）。

三处都没有时返回 `PSUM_ERR_ARG`。

#### 策略编号 `e_id`、`b_id`

策略编号说明怎样读这个场：

| 编号 | 值 | 含义 |
|---|---|---|
| `PSUM_E_GRADIENT_CARTESIAN` | 0 | `e_field` 是电势 φ，电场取 −∇φ；笛卡尔坐标 |
| `PSUM_E_GRADIENT_AXISYM` | 1 | `e_field` 是电势；轴对称坐标，场是 2 维的 (z, r)，粒子必须是 3 维的 |
| `PSUM_E_DIRECT_CARTESIAN` | 2 | `e_field` 就是电场 E；笛卡尔坐标 |
| `PSUM_E_DIRECT_AXISYM` | 3 | `e_field` 就是电场 E；轴对称坐标 |
| `PSUM_B_CARTESIAN` | 0 | `b_field` 就是磁场 B；笛卡尔坐标 |
| `PSUM_B_AXISYM` | 1 | `b_field` 就是磁场 B；轴对称坐标 |

笛卡尔策略下，场的维度不能超过粒子的维度，粒子在自己有的方向上读场。
- 不是所有组合都有实现。例如，1 维的粒子无法旋转，因此不支持 boris。没有实现的组合返回 `PSUM_ERR_ARG`。

#### 场的类型

电场 `e_field`、磁场 `b_field` 和沉积场 `deposit_field` 都必须是设备上的场。

- `e_id` 使用电势输入时，它必须是标量场；把电场当作电场本身用时，它可以有 1 到粒子维度个分量。
- 沉积场必须是 double 类型的标量场。对 leapfrog 和 boris，如果传入沉积场，它的维度要和电场（电势）输入相同。
- 2 维的 boris 要求 `b_field` 是标量场。

#### 离开计算区域的粒子

粒子移动后可能落到场的网格之外，几种操作的处理不一样：

- `psum_engine_deposit`：只读粒子，不动它们。落在网格外的粒子被跳过。
- 宇宙配置了自动回绕时，出界的粒子从另一边回来，没有“落在网格外”的概念。轴对称与自动回绕不兼容。
- 粒子打到设置的粒子边界时，由边界材质决定粒子的去向。
- `leapfrog`、`boris`，以及带 `deposit_field` 的 `drift`：粒子移动后如果落到网格外，将被标记为失效且不沉积；移动后的状态被记进这个种群的 leave buffer。leapfrog 和 boris 没有沉积场时，按电场的网格判断。不带 `deposit_field` 的 `drift` 不会检查粒子是否出界。
  - 简而言之，根据“使用的最后一个场”进行出界判定。

leave buffer 由 `psum_engine_leave_buffer_get(e, &s, &out)` 读出，用法同 `psum_particles_export`。它每次推进之前被清空，所以读到的是最近一次调用中离开的粒子。这个种群还没有推进过（且未预先手动创建同名向量）时，返回 `PSUM_ERR_NOT_FOUND`。底层上它是名为 `<species>_leave_buffer` 的设备端 `particle_vector`，同样可用 `particle_vector_*` / `species_insert` 操作；若同名对象已被不兼容（主机或异维）的粒子向量占用，推进会返回 `PSUM_ERR_CONFLICT_TYPE`。

leave buffer 按“粒子数的五分之一，至少 1024”预留空间。离开的粒子超过了这个空间导致溢出时，将在最近一次调用返回 `PSUM_ERR_OVERFLOW`。
- 这是目前的一个限制：溢出以后没有接口能把它恢复；我们没有找到良好的、恢复溢出前状况的办法。不过，在适当的时间步长下，它几乎总不会成为问题。

### 5.7 泊松方程

#### 初始化

`psum_engine_poisson_init(e, &p)` 按描述符 `psum_opt_poisson_desc` 配置一个求解器。引擎为一维、二维、三维情形分别准备了一个实例，称之为槽位。`solver_kind` 有四个值，二维的笛卡尔和轴对称共用二维的槽，只能选其中之一。每个槽只能初始化一次，再次初始化返回 `PSUM_ERR_EXISTS`：

| `solver_kind` | 槽 |
|---|---|
| `PSUM_POISSON_1D` | 1 维 |
| `PSUM_POISSON_2D_CARTESIAN` | 2 维，笛卡尔坐标 |
| `PSUM_POISSON_2D_AXISYMMETRIC` | 2 维，轴对称坐标 |
| `PSUM_POISSON_3D` | 3 维 |

描述符的各栏：

| 栏 | 填什么 |
|---|---|
| `solver_kind` | 上表之一 |
| `grid` | 求解器所在网格的名字。必须是已经建好的、维度相符的网格 |
| `bc_kinds` | 每个边界面一个 `PSUM_BC_*`：`PERIODIC`、`DIRICHLET`、`ROBIN`、`NEUMANN`，下标可用 `PSUM_FACE_*` 常量。1 维两个面：`PSUM_FACE_1D_L`/`R`（左、右）；2 维四个面：`PSUM_FACE_2D_N`/`S`/`E`/`W`；3 维六个面：`PSUM_FACE_3D_XPOS`/`XNEG`/`YPOS`/`YNEG`/`ZPOS`/`ZNEG` |
| `robin_center` | Robin 条件的参考点，`dim` 个数；不用 Robin 条件时填 `NULL` |
| `epsilon` | 电介质体以外的介电常数 |
| `backend`、`options` | 求解器后端的名字和选项。`NULL` 或空串表示内置求解器和默认选项 |
| `bodies` | 一列 STL 文件，见下 |
| `conductor_bodies`、`dielectric_bodies` | 导体和电介质体，各自用下标指称 `bodies` 里的一项 |
| `body_mapping` | 2 维笛卡尔的槽怎样读 3 维的 STL 文件：`PSUM_BODY_SLICE` 取一个截面，`PSUM_BODY_PROJECT` 取竖直投影，见下。不填就是 `PSUM_BODY_SLICE` |
| `body_slice_z` | `PSUM_BODY_SLICE` 取的截面的高度。不填就是 0 |

几条规则：

- 至少要有一个面是 Dirichlet 或 Robin，或者有一个导体。全是周期或 Neumann 时电势没有唯一的值，将导致错误。
- 轴对称的槽里，落在对称轴上的那个面（S）总是 Neumann 条件，不论 `bc_kinds` 填了什么。
- `backend` 填了一个没有注册的名字时，引擎改用内置求解器，并在标准错误输出上提示。
- 1 维的槽不接受bodies输入。

导体和电介质体用 STL 文件描述。每个体指向 `bodies` 里的一个文件，可以加缩放和平移：

```c
const psum_opt_stl_geometry body[] = {{"cube.stl", 0.0, NULL}};         /* 缩放填 0 或 1 表示不变；第三项是平移向量，填入 3 个数或NULL */
const psum_opt_poisson_conductor_body_desc conductor[] = {{0, "cube", 5.0}};
psum_opt_poisson_desc p = {0};
p.solver_kind = PSUM_POISSON_2D_CARTESIAN; p.grid = "g"; p.epsilon = 1.0;
p.bodies.items = body; p.bodies.count = 1;
p.conductor_bodies = conductor; p.conductor_body_count = 1;
```

导体这一栏的三项：`body` 是bodies中的下标；`name` 是一个 double 标量的名字，导体的电势存在这个标量里，没有就建一个，后续可以继续修改它；`value` 是电势的初始值。`value` 填 `NAN` 表示沿用标量当前的值，这时这个标量必须已经存在。电介质体只需填 `body` 和内部的介电常数 `epsilon`。

在泊松求解器设置中，STL 文件必须是一个封闭的曲面，否则会被拒绝。

2 维笛卡尔的槽读 3 维的 STL 文件有两种方式，由 `body_mapping` 选择：`PSUM_BODY_SLICE` 只取 `body_slice_z` 这个高度上的截面；`PSUM_BODY_PROJECT` 保留每一条竖直线与体相交的 (x, y)。轴对称的槽只有一种读法，`body_mapping` 不起作用。

#### 使用

| 函数 | 做什么 |
|---|---|
| `psum_engine_poisson_set_bc_value(e, kind, face, v)` | 改一个面的边界值，不用重新初始化。`face` 是上面顺序里的下标。周期性的面和没有初始化的槽返回 `PSUM_ERR_NOT_FOUND` |
| `psum_engine_poisson_set_body_value(e, &s, v)` | 改导体的电势，也就是写标量 `s`。`s` 必须是初始化时某个导体的名字 |
| `psum_engine_poisson_solve(e, kind, &rho, &phi)` | 解 ρ → φ。`rho` 和 `phi` 必须都是 double 标量场，维度相同，而且都在设备上或都在主机上。主机上的场要求有主机端的后端 |

- 导体的电势值在初始化后可以修改，因为它可以作为线性系统求解时的右端项。电介质的相对介电常数则不能，因为它出现在线性系统的稀疏矩阵中，重建的成本很高。

### 5.8 粒子边界与材质

粒子边界用一组 STL 文件描述几何，这里STL可以不是封闭曲面。每个STL需指定一种材质。打到曲面上的粒子由材质决定去向。

#### 第一步：登记 population

一种材质对电子、原子和离子通常有完全不同的行为。因此在定义粒子边界前，还需声明粒子边界系统将某个species视作哪一类粒子。

只注册一种的例子：

```c
const psum_obj_species_desc species[] = {electrons};
const int populations[] = {PSUM_POPULATION_ELECTRON}; // 注册为电子
psum_engine_population_register(e, species, populations, 1);
```

注册多种的例子：

```c
const psum_obj_species_desc species[] = {electrons, argon_ions, argon_dimers, argon_atoms};
const int populations[] = {PSUM_POPULATION_ELECTRON, PSUM_POPULATION_ION, PSUM_POPULATION_ION, PSUM_POPULATION_ATOM}; // 依次为电子、离子、离子和原子
psum_engine_population_register(e, species, populations, 4);
```

登记的规则：

- 只能登记一次，再登记返回 `PSUM_ERR_EXISTS`。
- 只能是 2 维或 3 维，而且所有种群的维度相同。
- 电子种群最多一个，原子种群最多一个，离子种群可以有多个。
- 每个种群都要有质量、权重（全局值，或粒子数据自带）；原子以外的种群还要有电荷。

只有登记过的种群会打到边界。没有登记的种群推进时不理会边界。

#### 第二步：初始化边界

```c
const psum_opt_stl_geometry stls[] = {{"wall.stl", 0.0, NULL}, {"probe.stl", 0.0, NULL}};
psum_opt_material_desc materials[2] = {0};
materials[0].kind = PSUM_MATERIAL_CONDUCTOR; materials[0].diffuse_policy = PSUM_DIFFUSE_KEEP_SPEED; materials[0].stl = 0;
materials[0].wall_temperature = NAN; materials[0].voltage_threshold = NAN;
materials[1].kind = PSUM_MATERIAL_DIELECTRIC; materials[1].diffuse_policy = PSUM_DIFFUSE_KEEP_SPEED; materials[1].stl = 1;
materials[1].wall_temperature = NAN; materials[1].voltage_threshold = NAN;
materials[1].charge_field = "rho";
const psum_opt_particle_boundary_set_desc set = {{stls, 2}, materials, 2};
psum_engine_particle_boundary_init(e, &set);
```

规则：

- 先登记 population，再初始化边界。顺序反了将返回 `PSUM_ERR_ARG`。
- 一个引擎只能有一个边界。
- 一个 STL 文件对应一种材质。材质的编号就是它在 `materials` 里的下标，`stl` 一栏是它的曲面在 `stls` 里的下标。

材质有七种：

| `kind` | 值 | 打到它的粒子 | 累计什么 |
|---|---|---|---|
| `PSUM_MATERIAL_CONDUCTOR` | 0 | 电子和离子被吸收。离子被吸收时，如果登记了原子种群，就产生原子，个数按离子权重与原子权重之比确定，权重相同就是一个。原子打到它被漫反射 | 电荷 |
| `PSUM_MATERIAL_DIELECTRIC` | 1 | 与导体相同。另外电子和离子把权重乘电荷沉到 `charge_field` 指的场上 | 电荷 |
| `PSUM_MATERIAL_DOWNSTREAM` | 2 | 电子的动能 ½mv² 低于 `voltage_threshold` × 电荷时被镜面反射。其余情况，包括离子和原子，被吸收 | 电荷 |
| `PSUM_MATERIAL_COUNT` | 3 | 所有粒子被吸收 | 五项统计量 |
| `PSUM_MATERIAL_TRANSPARENT_COUNT` | 4 | 所有粒子照常穿过 | 五项统计量 |
| `PSUM_MATERIAL_RECORD` | 5 | 所有粒子被吸收，并记下这个粒子 | 五项统计量 |
| `PSUM_MATERIAL_TRANSPARENT_RECORD` | 6 | 所有粒子照常穿过，并记下这个粒子 | 五项统计量 |

`DOWNSTREAM` 比较的是 ½mv² 与阈值乘电荷。电子的电荷是负的，阈值也要填负数，乘积才为正，电子才会被反射。

除了 `kind` 和 `stl`，材质描述符还有这几栏，按需填：

- `diffuse_policy`：原子怎样离开壁面。0 是 `PSUM_DIFFUSE_KEEP_SPEED`，保持速率不变；1 是 `PSUM_DIFFUSE_WALL_TEMPERATURE`，按壁温重新抽样速率。
- `wall_temperature_name`、`wall_temperature`：壁温所在的 double 标量，和要写进去的值。名字给了、标量不存在时会创建。值填 `NAN` 表示不改标量现有的值，填了数就覆盖对应的标量对象。只在 `diffuse_policy` 为 `PSUM_DIFFUSE_WALL_TEMPERATURE` 时起作用。
- `voltage_threshold_name`、`voltage_threshold`：`DOWNSTREAM` 用的阈值，填法相同。
- `charge_field`：`DIELECTRIC` 沉积电荷的场。必须是已经建好的、设备上的 double 标量场。
- `record_vector`：`RECORD` 和 `TRANSPARENT_RECORD` 记粒子用的粒子向量的名字。这个名字在初始化时不能已经被占用，引擎会自己建这个向量。

#### 读回结果

| 函数 | 做什么 |
|---|---|
| `psum_engine_material_collected_get(e, material, population, &c)` | 读一个材质累计的量。`material` 是材质的编号，`population` 是 population 的编号，填 −1 表示全部 |
| `psum_engine_material_collected_reset(e, material, population)` | 把累计清零 |

`psum_material_collected` 有五项：粒子数、电荷（权重乘电荷之和）、质量（权重乘质量之和）、动量（三个方向）、碰撞时能量。累计值跨时间步保存，直到 `reset`。

导体、电介质、下游三种材质只累计电荷，其余四项永远是 0。

record 材质记下的粒子被追加到 `record_vector` 指的粒子向量里，位置放在打到边界的地方。引擎不会自动清空这个向量，需要手动清空.

```c
psum_obj_particle_vector_desc rec;
psum_engine_particle_vector_desc_get(e, "hits", &rec);     // 获得对象描述符以便使用
/* ... 每个时间步 */
/* ... 使用 particle_vector_export 读出来并处理 */
psum_engine_particle_vector_clear(e, &rec); // 清空
```