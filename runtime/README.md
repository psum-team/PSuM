### runtime 子项目的目标

该子项目的目标是为PSuM框架提供：
- 细粒度的 c-api，从而形成PIC的 modeling language 及实现
- 基于上一点，形成动态链接库形态的 runtime（psumrt.so）
- 基于动态链接库，形成 python 绑定层，使PSuM支持 python 调度（pypsum）

### 基本设计

子项目形成的主要代码对象是：
- psum_runtime_api.h: 一组可移植的c函数接口和结构体定义，用以表达 modeling language 和必要的I/O及资源生命周期的控制
- psum_engine.hpp: 一个c++类型，用于简化c-api的对应实现，亦可作应用框架之用
- psum_runtime.cpp: 通过对engine的浅封装实现c-api；psumrt.so的编译单元

其中, psum_runtime.cpp 依赖PSuM编译工具链，而形成so后使用不超过c++11的标准编译工具链可使用PSuM框架的主要功能。

runtime支持基础场量上的PSuM的全部功能，包括推动、沉积、场求解、一般性粒子边界几何和常见材质；batch-PIC, multi-patch field 等实验性特性暂时不进入路线图。

- 功能特性
[x] 一般性的场量/粒子种群 管理
[x] 标准PIC沉积与推动
[x] 标准的泊松方程求解能力，需支持几何文件导入
[x] 常见材质支持和一般性粒子边界几何
[] 粒子初始化函数
[] 一组常用的MCC模型
[] 一组常用的DSMC模型

- 非功能特性
[x] 宏或枚举管理
[] 高性能的数据接口，支持 numpy/cupy
[] 接近 object-manager 的通用的对象管理能力
[] 回调函数接口
[] 标准的拓展接口
[] 更完整的 runtime 测试体系

### 构建与测试

`config.mk` 里 `USE_RUNTIME=1` 时, `source env_load.sh && ./build.sh` 会编译主项目和 `runtime/bin/psumrt.so` 及runtime 的接口检查。runtime 还有若干编译期需要确定的配置，称之为宇宙参数，通过 `make UNIVERSE_FLAGS="-D..."` 传入。测试使用 `cd runtime/test && make check` 编译并运行。

用户文档见 [docs/runtime.md](../docs/runtime.md)。