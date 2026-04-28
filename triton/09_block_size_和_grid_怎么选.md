# 第 9 章：附录 —— BLOCK_SIZE 和 grid 到底怎么选

> **本章干什么**：前面 1~8 章你写的每一个 kernel 里都有两个"魔法数字"：`BLOCK_SIZE`（每个 program 处理多大一块数据）和 `grid`（一共启动多少个 program）。第 3 章直接写 `BLOCK_SIZE = 1024`、第 4 章用 `triton.next_power_of_2(N)`、第 5 章交给 `triton.autotune`。这些选法到底是怎么想出来的？换一个 GPU、换一个 shape，要不要重选？这一章把这些"调参经验"系统讲一遍，做成一张你以后随时能翻的速查表。
>
> 本章节内容：
>
> - 9.1：先复盘一下硬件：SM、warp、寄存器、occupancy 这几个概念跟 BLOCK_SIZE 的关系。
> - 9.2：BLOCK_SIZE 的**硬性约束**（必须满足，不然要么编译报错、要么算错）。
> - 9.3：BLOCK_SIZE 的**软性建议**（常见数值范围、按访存/计算瓶颈分类、按数据形状分类）。
> - 9.4：grid 怎么选 —— 启动多少个 program 才合适？为什么"program 总数远大于 SM 数"是好事？
> - 9.5：二维 grid 的进阶 trick：L2 cache locality / pid swizzle。
> - 9.6：`triton.autotune` 是终极答案吗？什么时候不该用它？
> - 9.7：vLLM 真实算子里的取值是多少 —— 拿真实数字佐证前面的经验。
> - 9.8：一张速查表 + 调参流程图 + 思考题。

---

## 9.1 硬件先验：你必须先理解的 5 个概念

这部分不是 GPU 体系结构课，只讲跟 `BLOCK_SIZE / grid` 决策直接相关的东西。

### 9.1.1 SM（Streaming Multiprocessor，流式多处理器）

GPU 的物理核心。一张 NVIDIA GPU 有几十到一百多个 SM：

| GPU 型号 | SM 数量 | 备注 |
|---|---|---|
| RTX 3090 | 82 | Ampere |
| RTX 4090 | 128 | Ada |
| A100 (80GB) | 108 | Ampere，数据中心 |
| H100 (SXM) | 132 | Hopper |
| L40S | 142 | Ada，推理常用 |
| L4 | 58 | Ada，小卡 |

**关键事实**：**一个 Triton program 在硬件上就是一个 CUDA thread block，被调度到某一个 SM 上跑**。所以"你启动了多少个 program"直接决定"GPU 上能并行干多少件事"。

### 9.1.2 Warp（线程束）

一个 warp = 32 个连续 thread，是 GPU 调度的最小单位。一个 SM 同时能驻留的 warp 数量是有限的（比如 H100 是 64 个）。

> **跟 Triton 程序员的关系**：你不用直接写 thread，但你写的 `num_warps=4` 就是说"我这个 program 内部用 4 个 warp（= 128 个 thread）一起干"。num_warps 太小，program 内部并行度低；太大，每个 warp 分到的活太少、调度开销反而吃掉了收益。

### 9.1.3 寄存器（Register）和共享显存（Shared Memory）

每个 SM 上有一块固定大小的寄存器堆 + 一块共享显存：

| 资源 | A100 / H100 上的总量 | 一个 program 能用多少 |
|---|---|---|
| 寄存器 | 64 KB / SM（即 65536 个 32 位寄存器） | 看 BLOCK_SIZE × num_warps，用完 → 寄存器溢出到 local memory（很慢） |
| Shared Memory | 100~228 KB / SM（不同代不一样） | Triton 自动分配，BLOCK_SIZE 越大占越多 |

**这两条直接限制 BLOCK_SIZE 不能无限大**。

举一个粗糙的估算：第 4 章 softmax 里一个 program 要把"一整行"装进寄存器，行长 = `BLOCK_SIZE`，数据类型 fp32，那么仅"那一行数据"就要占 `BLOCK_SIZE × 4` 字节的寄存器空间。`BLOCK_SIZE = 16384` 时光这一行就 64 KB，再加上中间变量、累加器，一个 program 直接吃完整个 SM 的寄存器预算 → occupancy 暴跌、性能反而变差。

### 9.1.4 Occupancy（占用率）

`occupancy = 当前驻留 warp 数 / SM 理论最多驻留 warp 数`。

直觉上越高越好（更多 warp 在飞 → 越能掩盖访存延迟），但也有反例：在**计算密集**（比如大矩阵乘）场景下，**低 occupancy + 大 BLOCK_SIZE** 反而更快，因为大块能更好地复用片上数据。

经验法则：

- **访存密集（vector-add、softmax、RMSNorm 这种）**：占用率优先 → BLOCK_SIZE 适中（512 ~ 2048）。
- **计算密集（matmul、attention 的 QK^T）**：复用率优先 → BLOCK_SIZE 大（128×128 甚至 256×128）。

### 9.1.5 内存合并访问（Memory Coalescing）

一个 warp 里 32 个 thread 同时发起内存请求时，如果它们访问的地址恰好在**同一个 128 字节 cache line 内**，硬件会把这 32 次请求合并成 1 次事务 —— 这就是"合并访问"，对带宽利用率至关重要。

跟 Triton 程序员的关系：**让 `tl.arange(0, BLOCK_SIZE)` 沿着张量的 stride=1 那个维度展开，自然就合并了**。第 2 章 2.3.4 节"用 stride 算偏移"那一节就是为了这个事 —— 别把 stride 写死，否则一旦上游传进来的张量是 transpose 过的，访问就会变成"跨 cache line 的散步"，带宽暴跌。

---

## 9.2 BLOCK_SIZE 的硬性约束

下面这些约束是**必须满足**的，不满足要么编译期报错、要么运行时 crash、要么结果错。

### 9.2.1 必须是 2 的幂次（最强硬约束）

```python
tl.arange(0, BLOCK_SIZE)
```

这个 API 要求 `BLOCK_SIZE` 是编译期常量、且是 2 的幂次。合法的取值是：`16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384`。**1000、1500、3000 这种都不行**。

为什么？因为 Triton 编译器要把 `tl.arange` 静态展开到 SIMD 寄存器里，按 2 的幂次切分能直接走硬件向量化指令；非 2 的幂次需要补丁逻辑、性能差、实现也复杂，所以干脆不让你写。

> **如果数据维度不是 2 的幂次怎么办？** 用第 4 章 softmax 的套路：`BLOCK_SIZE = triton.next_power_of_2(n_cols)`，向上取到最近的 2 的幂次，然后用 mask 把 `[n_cols, BLOCK_SIZE)` 这段越界位置遮蔽。

### 9.2.2 必须 ≥ 数据上你要"原子化处理"的最小单位

举几个例子，体会"原子化处理"的意思：

| 算子 | "一个 program 的最小工作单元" | 对 BLOCK_SIZE 的下限要求 |
|---|---|---|
| 向量加法 | 任意一段连续元素 | 没有特殊下限（甚至 16 也能跑），主要看带宽 |
| Softmax（一行装进 program） | **一整行** | `BLOCK_SIZE ≥ n_cols` 必须成立 |
| 矩阵乘法 | C 的一个 (BLOCK_M × BLOCK_N) 块 | BM、BN、BK 各自 ≥ 16（`tl.dot` 要求） |
| FlashAttention（一块 Q 行） | 一块 Q（块内做 attention） | `BLOCK_M ≥ 16`（`tl.dot`）；BLOCK_N 是 KV 块尺寸，一般 32~128 |

### 9.2.3 寄存器和共享显存的预算上限

理论上限你可以用一个粗糙公式估：

```
寄存器占用 ≈ BLOCK_SIZE × (累加器 + 中间变量数) × 数据宽度 × num_warps
```

实际不需要精确算，**用经验值 + 编译报错反推**：

- 如果 Triton 编译时报 `out of resource: shared memory` 或 `out of resource: registers` → BLOCK_SIZE 太大了，砍一半。
- 如果跑起来 `nvidia-smi` 看 GPU 利用率才 30%、但 BLOCK_SIZE 已经很大了 → 可能是 BLOCK_SIZE 撑爆了 occupancy，砍一半试试。

### 9.2.4 `tl.dot` 对 BLOCK_M / BLOCK_N / BLOCK_K 的要求

写 matmul 或 attention 时会用到 `tl.dot(a, b)`，它只接受 **每个维度 ≥ 16** 的 2D 块，并且每个维度都得是 2 的幂次。所以以下是非法的：

```python
# 非法
a = tl.zeros((8, 64), dtype=tl.float16)   # 第 0 维 < 16
b = tl.zeros((48, 128), dtype=tl.float16) # 48 不是 2 的幂次
```

**合法的最常见块尺寸**：

```
BLOCK_M ∈ {16, 32, 64, 128, 256}
BLOCK_N ∈ {16, 32, 64, 128, 256}
BLOCK_K ∈ {16, 32, 64, 128}     ← K 一般小一点，因为它是循环维度
```

---

## 9.3 BLOCK_SIZE 的软性建议（经验值）

硬性约束之内，有一大片合法值区间。这一节告诉你"在区间里挑哪个"。

### 9.3.1 按算子类型分类的经验值

下表是从大量开源代码（OpenAI Triton 教程、PyTorch、vLLM、Mamba、xFormers）里总结出来的"默认值"，先记住、不会出大错：

| 算子类型 | 典型 BLOCK_SIZE | 典型 num_warps | 说明 |
|---|---|---|---|
| **逐元素**（add、mul、activation） | 1024 ~ 4096 | 4 | 纯访存，BLOCK 太小浪费启动开销，太大压寄存器 |
| **行级归约**（softmax、layernorm、RMSNorm） | `next_power_of_2(N)`，N 为列数 | 4 ~ 16，跟 BLOCK_SIZE 走 | N 越大 num_warps 越大 |
| **小矩阵乘**（M、N、K 都 ≤ 1024） | (64, 64, 32) | 4 | 大块吃不满 grid，反而 SM 闲置 |
| **大矩阵乘**（M、N ≥ 4096） | (128, 128, 64) 或 (128, 256, 64) | 8 | 复用率优先 |
| **Attention（FlashAttention）** | `BLOCK_M = 64 ~ 128`，`BLOCK_N = 32 ~ 128` | 4 ~ 8 | KV 块（BLOCK_N）小一点能放更多组 KV 在 SRAM 里 |
| **写 KV Cache / scatter** | 64 ~ 256 | 4 | 一般是逐 token 操作 |

### 9.3.2 "一维数据" vs "矩阵" 时的不同思路

**情况 A：处理一维向量（例如 vector-add、ReLU、量化）**

```python
N = x.numel()                   # 总元素数（运行时变量）
BLOCK_SIZE = 1024               # 固定值最简单
grid = (triton.cdiv(N, BLOCK_SIZE),)
```

`BLOCK_SIZE` 跟 `N` 解耦，固定 1024 / 2048 / 4096 都行，**唯一目的是让 grid 里 program 数量足够多**（见 9.4 节）。

**情况 B：处理矩阵的"一行" / "一列"（例如 softmax、layernorm、RMS Norm）**

```python
M, N = x.shape
BLOCK_SIZE = triton.next_power_of_2(N)   # ★ 必须 ≥ N
grid = (M,)                              # 一行一个 program
```

`BLOCK_SIZE` **被 N 牵着走**：列数 N=4096，BLOCK_SIZE 就得 ≥ 4096。如果 N 实在太大（比如 vocab 100K），单 program 装不下，就要改用第 4 章 4.7 节那种"多 program 协作处理一行"的写法。

**情况 C：二维分块（matmul、attention）**

```python
BLOCK_M = 128
BLOCK_N = 128
BLOCK_K = 64
grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
```

三个 BLOCK 维度独立调，最优值跟 GPU 型号、shape 都有关 → **强烈建议交给 `triton.autotune`**（见 9.6 节）。

### 9.3.3 num_warps 怎么跟着 BLOCK_SIZE 一起调

回顾第 4 章那张表：

| BLOCK_SIZE 总数据量 | num_warps | thread 总数 = num_warps × 32 |
|---|---|---|
| ≤ 512 | 4 | 128 |
| 1024 ~ 2048 | 8 | 256 |
| 4096 ~ 8192 | 16 | 512 |
| ≥ 16384 | 32（上限） | 1024 |

**直观理解**：BLOCK_SIZE 是"工作量"，num_warps 是"工人数"。工作量翻倍，工人也翻倍才合理；工人多了一倍但工作不变，反而每个工人闲一半，调度开销吃利润。

实际工程：能 autotune 就 autotune，自己拍脑袋的话照上表填即可。

### 9.3.4 num_stages：流水线深度

第 5 章 5.5 节出现过这个参数：`num_stages=3`。它控制"在等当前 K 迭代加载 A、B 时，编译器能提前发起多少个未来 K 迭代的预取"。

| num_stages | 适用场景 |
|---|---|
| 1 | 没有 K 维循环（softmax、向量加法）。其实可以省略不写。 |
| 2 | 小矩阵乘，或者寄存器/SMEM 紧张 |
| 3 ~ 4 | A100 / H100 上的大矩阵乘、attention 的标配 |
| 5 ~ 7 | 极少数情况（K 维很长、HBM 延迟大）才有收益 |

**一个反直觉的事实**：num_stages 越大不一定越快。每多一个 stage，shared memory 用量翻倍，可能直接把 occupancy 砍到地板。所以这是个"向上找拐点"的参数。

---

## 9.4 grid 怎么选 —— program 总数的取舍

跟 BLOCK_SIZE 比起来，grid 简单很多：**grid 由数据形状和 BLOCK_SIZE 直接算出来，几乎没有自由度**。但有几个原则要心里有数。

### 9.4.1 program 总数：宁多勿少

**经验法则**：grid 里 program 总数 ≥ SM 数 × 4 ~ 8。

为什么不是"刚好 = SM 数"？因为：

1. **program 间是异步调度的**：早结束的 program 释放出 SM，调度器立刻拉一个未启动的 program 上来。program 多 → 调度有的玩、SM 一直忙。
2. **掩盖尾部效应**：最后那批 program 可能耗时不均（比如某行数据非零元素特别多），多余的 program 能补上空缺。

举例：A100 有 108 个 SM。处理 `N = 100`、`BLOCK_SIZE = 1024` 的小数据 → grid = (1,)，**107 个 SM 闲置**！这种 case 下要么把 BLOCK_SIZE 砍小让 grid 大起来，要么改成多个 program 协作（9.4.3 节会讲）。

### 9.4.2 一维 grid vs 二维 grid

什么时候用二维 grid？

| 场景 | grid 维度 | 例子 |
|---|---|---|
| 数据本身是一维（向量、token 流） | 1D | `(cdiv(N, BS),)` |
| 数据是 2D，每行/每列独立 | 1D | softmax `(M,)`、RMSNorm `(M,)` |
| 数据是 2D，要在两维都分块 | 2D | matmul `(cdiv(M, BM), cdiv(N, BN))` |
| 数据是 3D，比如 (batch, head, seq) | 3D（不超过 3 维） | attention `(num_heads, num_seqs, ?)` |

**写多维 grid 的技巧**：能合并就合并。比如 attention kernel 里，`(num_seqs, num_heads, num_q_blocks)` 这三维如果只是循环展开、没有数据共享，完全可以拍平成一维 `(num_seqs * num_heads * num_q_blocks,)`，反正硬件不在乎几维。但**保持多维有一个好处**：可以用 `tl.program_id(axis=0)` 直接拿到"我是第几条序列"、`axis=1` 拿到"我是第几个 head"，写起来直观。

### 9.4.3 一行装不下：改成"多个 program 协作处理一行"

第 4 章 4.7 节提了一嘴 split-K 风格，现在展开讲一下。当一行 N 太大装不进单 program 时：

```python
N_BLOCKS_PER_ROW = triton.cdiv(N, BLOCK_SIZE)
grid = (M, N_BLOCKS_PER_ROW)            # 二维 grid！

@triton.jit
def softmax_partial_kernel(...):
    row = tl.program_id(0)
    block_n = tl.program_id(1)          # 这个 program 处理这一行的第几块
    # 每个 program 算自己那块的 partial max / partial sum
    # 写到一个临时 buffer 里
    ...
```

然后再开第二个 kernel 把每行的 partial 合并起来。这就是 **split-K reduction 模式**，vLLM 里的 `unified_attention` 也是这个思路（一个长序列被多个 program 协作分摊）。

### 9.4.4 用 lambda 写 grid：autotune 友好

第 3 章见过这种写法：

```python
grid = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE"]),)
```

**为什么要写成 lambda 而不是直接 tuple？** 因为 autotune 会在多个候选 BLOCK_SIZE 之间搜，每个候选对应的 grid 都不一样。lambda 让 grid 在 launch 时**根据 autotune 当前选中的 meta 参数动态算出来**，否则就只能写一个固定 grid，但 autotune 配置里的 BLOCK_SIZE 又千变万化 → 直接死给你看。

**记住这个套路**：只要你打算用（或将来可能用）autotune，**就把 grid 写成 lambda**。不影响性能，但省去未来的麻烦。

---

## 9.5 二维 grid 进阶：L2 cache locality / pid swizzle

这一节是**第 5 章矩阵乘法和第 7 章 vLLM attention 里都用了的优化**，但前面我们没展开讲。现在把它讲清楚。

### 9.5.1 问题：朴素的 (pid_m, pid_n) 顺序对 L2 不友好

回忆 5.4 节的二维 grid。GPU 把 grid = (M_blocks, N_blocks) 里的所有 (pid_m, pid_n) 按"行优先"顺序调度（先 (0,0), (0,1), (0,2), ..., (0,N-1), (1,0), (1,1), ...）。这意味着**同时跑的那一批 program 全部 pid_m 相同、但 pid_n 各异**。

那它们要读什么？

```
program (0, 0) 要读 A[0:BM, :]、B[:, 0:BN]
program (0, 1) 要读 A[0:BM, :]、B[:, BN:2*BN]
program (0, 2) 要读 A[0:BM, :]、B[:, 2*BN:3*BN]
...
```

`A[0:BM, :]` 是同一片数据 → **被很多 program 共享，L2 cache 命中率极高**。但 `B[:, j*BN:(j+1)*BN]` 全部不同 → **每个 program 要独立从 HBM 读自己的 B 块**。

如果同时跑 N_blocks 个 program，那这一批要从 HBM 拉 `N_blocks × BK × BN × sizeof(fp16)` 字节的 B 数据。这就限制了 L2 cache 能容纳的 B 块数量。

### 9.5.2 解决方案：把 (pid_m, pid_n) 重排成 "L 形/Z 形"

**思路**：让"同时跑的那一批 program"在 (m, n) 二维平面上**集中在一小片矩形里**，而不是排成一长条。这样它们读到的 A 块、B 块都互相重叠 → L2 命中率双双提高。

这个技巧叫 **swizzle** 或 **block reordering**，标准写法长这样（出自 OpenAI 官方 Triton tutorial 的 matmul，几乎所有生产级 matmul 都抄它）：

```python
@triton.jit
def matmul_kernel(..., GROUP_SIZE_M: tl.constexpr):
    pid = tl.program_id(axis=0)         # ★ 注意：现在用一维 grid！
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)

    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    # 后面用 pid_m / pid_n 算偏移，跟原来一样
```

**对应的 grid**：变成一维。

```python
grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
matmul_kernel[grid](..., GROUP_SIZE_M=8)
```

**直观图解**（GROUP_SIZE_M = 4，N_blocks = 6）：

```
朴素顺序（行优先）              swizzle 后（按 4×6 的 group 走）
┌───┬───┬───┬───┬───┬───┐      ┌───┬───┬───┬───┬───┬───┐
│ 0 │ 1 │ 2 │ 3 │ 4 │ 5 │      │ 0 │ 4 │ 8 │ 12│ 16│ 20│
├───┼───┼───┼───┼───┼───┤      ├───┼───┼───┼───┼───┼───┤
│ 6 │ 7 │ 8 │ 9 │10 │11 │      │ 1 │ 5 │ 9 │ 13│ 17│ 21│
├───┼───┼───┼───┼───┼───┤      ├───┼───┼───┼───┼───┼───┤
│12 │13 │14 │15 │16 │17 │      │ 2 │ 6 │10 │ 14│ 18│ 22│
├───┼───┼───┼───┼───┼───┤      ├───┼───┼───┼───┼───┼───┤
│18 │19 │20 │21 │22 │23 │      │ 3 │ 7 │11 │ 15│ 19│ 23│
└───┴───┴───┴───┴───┴───┘      └───┴───┴───┴───┴───┴───┘
        每行先扫完                每 4 行一个 group，组内列优先
```

格子里的数字是 `pid` 的调度顺序。看 swizzle 后，连续的 `pid = 0, 1, 2, 3` 都在同一列（共享同一片 B 数据），`pid = 0, 4, 8, ...` 都在同一行（共享同一片 A 数据）—— 不管哪种共享路径，L2 命中率都比朴素版本高。

**实测收益**：在 4096×4096×4096 的 fp16 matmul 上，A100 / H100 上 swizzle 能再贡献 **10%~20%** 的性能。

### 9.5.3 GROUP_SIZE_M 怎么选

经验值：

- A100 / RTX 30 系：`GROUP_SIZE_M = 8`
- H100：`GROUP_SIZE_M = 8 ~ 16`
- 小 GPU（L4、3060 这种 SM 数 < 80）：`GROUP_SIZE_M = 4`

也可以丢给 autotune 搜。这个参数不影响正确性、只影响 cache 行为，所以可以无脑加进 autotune 候选。

### 9.5.4 Attention kernel 里同样有这个 trick

第 7 章 vLLM 的 `kernel_unified_attention` 里，`grid` 写成的是这种结构：

```
grid = (
    triton.cdiv(seq_len, BLOCK_M),    # Q 块号
    num_seqs * num_kv_heads,          # 哪条序列、哪个 KV head
)
```

第二维**故意把 (seq, kv_head) 拍平**，让 GPU 调度器以"先扫 Q 块、再扫 head"的顺序跑 —— 这样同一个 head 的不同 Q 块连续被调度，KV cache 在 L2 里热度高。同样是 cache locality 优化，只是没有像 matmul 那样写得那么复杂。

---

## 9.6 `triton.autotune` 是终极答案吗？

**不是**。autotune 在某些场景神效，在某些场景反而是坑。这一节讲清楚什么时候用、什么时候不用。

### 9.6.1 适合用 autotune 的场景

| 场景 | 为什么 autotune 有效 |
|---|---|
| 矩阵乘法 / Attention | 最优 BLOCK_M / BLOCK_N / BLOCK_K / num_warps / num_stages 组合在不同 shape 上差异极大，手动列不全 |
| 形状有限、调用频繁 | 第一次跑慢点没事，之后命中缓存 |
| 多 GPU 部署 | 一份代码在不同卡上自动适配，不用为每张卡手写一份配置 |

### 9.6.2 不适合用 autotune 的场景

| 场景 | 为什么不用 |
|---|---|
| 形状每次调用都不一样，且每次都不同 | 每次都重跑 autotune，缓存命不中 → 第一次延迟巨大 |
| Kernel 里参数个数多到组合爆炸 | autotune 候选 N 个，每个都要编译 + 跑一次。N=20 时第一次启动 5 秒不算夸张 |
| 在线推理低延迟场景 | 第一次"暖机"延迟用户感知到了，体验差。要么离线跑一遍 autotune 把结果硬编码进代码，要么用启发式 |
| 简单算子（向量加法、逐元素） | autotune 跑 5 个 config 不会比手填快多少，但启动开销不值 |

### 9.6.3 `key=` 参数：autotune 缓存的"指纹"

```python
@triton.autotune(configs=[...], key=['M', 'N', 'K'])
```

`key` 是"哪些参数变了就重新搜"。

- **不要把 stride 放进 key**：stride 经常是 1 或者跟 shape 强相关，放进 key 会导致频繁 invalidate。
- **要把控制功能开关的 constexpr 放进 key**：比如 `USE_FP8`、`USE_ALIBI`，因为这俩取值不同 → 走的代码路径完全不同 → 最优配置不同。
- **shape 维度（M / N / K / seq_len / head_dim）一般要放进 key**。

### 9.6.4 离线 autotune：把搜索结果硬编码进代码

vLLM 这种生产框架的常见做法：

```python
# benchmark.py（离线一次性跑）
@triton.autotune(configs=[...], key=['M', 'N'])
@triton.jit
def my_kernel(...):
    ...

# 跑一圈所有可能的 (M, N)，记录每个 (M, N) 的最优配置

# kernel.py（线上代码）
def get_best_config(M, N):
    if (M, N) == (1024, 4096): return {'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, ...}
    if (M, N) == (2048, 4096): return {'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, ...}
    # 一张大表，覆盖所有 LLM 实际会遇到的 shape
    ...
```

这样**线上没有 autotune 的运行时开销**，但每个常见 shape 都享受到了"搜出来的最优配置"。vLLM 的某些 fused kernel 就是这样手工调出来的，你打开能看到一大段 if-elif 表。

---

## 9.7 vLLM 真实算子里到底用了多少

理论说了一堆，看几个真实数字踏实多了。这些都是从 vLLM 源码里抠出来的（v0.6 ~ v0.7 时期的版本）。

### 9.7.1 `_rms_norm_kernel`（第 7 章见过）

```python
# vllm/model_executor/layers/batch_invariant.py
HIDDEN_SIZE = x.shape[-1]                    # 比如 LLaMA-3-8B 是 4096
BLOCK_SIZE = triton.next_power_of_2(HIDDEN_SIZE)  # 4096
# num_warps：8（手填，没有用 autotune）
grid = (n_rows,)                             # 一行一个 program
```

**对照本章经验**：行级归约 + N=4096 不算大 → 单 program 装一行可行 → BLOCK_SIZE = next_power_of_2 → 完全是第 4 章 softmax 的套路。

### 9.7.2 `reshape_and_cache_flash_kernel`（第 7 章见过）

```python
# vllm/v1/attention/ops/triton_reshape_and_cache_flash.py
n_elem_per_token = num_heads * head_size      # 比如 32 * 128 = 4096
TILE_SIZE = min(2048, triton.next_power_of_2(n_elem_per_token))
grid = (num_tokens, triton.cdiv(n_elem_per_token, TILE_SIZE))
# num_warps：4
```

**对照本章经验**：写 KV cache 是逐 token + 把每个 token 的 4096 个元素切成 2 块（2048 一块）。每个 token 启动 ~2 个 program → 总 program 数 ≈ num_tokens × 2，对一个 batch 内几千 token 来说 grid 上万，**远超 SM 数**，调度有得是。

### 9.7.3 `kernel_unified_attention_2d`（第 7 章主角）

```python
# vllm/v1/attention/ops/triton_unified_attention.py
# 有 autotune，但 vLLM 选的是 manual config（写死）：

BLOCK_M = 64                            # 每个 program 处理 64 个 Q
BLOCK_N = 32                            # 内层 KV 循环每次处理 32 个 KV token
HEAD_SIZE = 128                         # constexpr，跟模型走（LLaMA = 128）
TILE_SIZE = HEAD_SIZE                   # 累加 V 时一行的尺寸
num_warps = 4
num_stages = 2

grid = (
    triton.cdiv(num_q_blocks_total, 1),        # ~= 总 Q 块数
    num_kv_heads,                              # 每个 KV head 一个维度
)
```

**对照本章经验**：典型 attention 块尺寸 BLOCK_M = 64 / BLOCK_N = 32，符合 9.3.1 节那张表。**为什么不用 autotune**？因为 vLLM 是在线推理，shape 每次都不一样（seq_len 受请求决定），autotune 没法缓存命中 → 用经验值写死更稳。

### 9.7.4 OpenAI Triton 官方 matmul tutorial

```python
configs = [
    triton.Config({'BLOCK_M': 128, 'BLOCK_N': 256, 'BLOCK_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
    triton.Config({'BLOCK_M': 64,  'BLOCK_N': 256, 'BLOCK_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
    triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
    triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64,  'BLOCK_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
    triton.Config({'BLOCK_M': 64,  'BLOCK_N': 128, 'BLOCK_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
    triton.Config({'BLOCK_M': 128, 'BLOCK_N': 32,  'BLOCK_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
    triton.Config({'BLOCK_M': 64,  'BLOCK_N': 32,  'BLOCK_K': 32, 'GROUP_SIZE_M': 8}, num_stages=5, num_warps=2),
]
```

可以看到候选配置基本就在我们 9.3.1 节那张表的范围内，`GROUP_SIZE_M=8` 全部一致（9.5.3 节）。

---

## 9.8 速查表 + 调参流程图 + 思考题

### 9.8.1 速查表（推荐打印贴在屏幕边上）

| 算子 | BLOCK_SIZE 选法 | grid | num_warps | num_stages | 用 autotune？ |
|---|---|---|---|---|---|
| 向量加法 / 逐元素 | 1024（固定） | `(cdiv(N, 1024),)` | 4 | 1 | 不用 |
| Activation / 量化 | 1024 ~ 4096 | `(cdiv(N, BS),)` | 4 ~ 8 | 1 | 不用 |
| Softmax / LayerNorm / RMSNorm | `next_power_of_2(N)` | `(M,)` | 4 ~ 16（按 BLOCK_SIZE 分档） | 1 | 可不用 |
| 矩阵乘法（小，M,N,K ≤ 1024） | (64, 64, 32) | `(cdiv(M,64), cdiv(N,64))` | 4 | 2 | 推荐 |
| 矩阵乘法（大） | (128, 128, 64) 或 (128, 256, 64) | `(cdiv(M,BM)*cdiv(N,BN),)` + swizzle | 8 | 3 ~ 4 | 强烈推荐 |
| Attention（FlashAttention） | BLOCK_M = 64, BLOCK_N = 32 ~ 128 | `(cdiv(seq, BM), num_heads, num_seqs)` | 4 ~ 8 | 2 ~ 3 | 看场景（在线推理用经验值） |
| KV Cache 写入 / scatter | 256 | `(num_tokens,)` | 4 | 1 | 不用 |

### 9.8.2 调参流程图

```
                        要写一个新 kernel
                              │
                ┌─────────────┴─────────────┐
                ▼                           ▼
        是逐元素 / 一维数据？           是矩阵 / 多维分块？
                │                           │
        BLOCK_SIZE = 1024            BLOCK_M = 64 ~ 128
        grid = (cdiv(N, 1024),)      BLOCK_N = 64 ~ 128
        num_warps = 4                BLOCK_K = 32 ~ 64
        ☞ 跑起来基本就快              num_warps = 4 ~ 8
                                     ☞ 写 7 ~ 10 组 config 丢给 autotune
                                              │
                                              ▼
                                     还需要再快？
                                              │
                                              ▼
                                     加 swizzle (GROUP_SIZE_M)
                                              │
                                              ▼
                                     还需要再快？
                                              │
                                              ▼
                                     用 nsight-compute 看
                                     occupancy / mem throughput
                                     针对性调
```

### 9.8.3 调参时容易踩的坑（按踩坑频率排序）

1. **BLOCK_SIZE 不是 2 的幂次** → 编译期报错。`triton.next_power_of_2` 救命。
2. **num_warps × 32 不能整除 BLOCK_SIZE** → Triton 会报"thread count vs block size 不匹配"。改 num_warps。
3. **stride 写死成 N** → transpose / view 后的张量算错。**把 stride 作为参数显式传**（第 2 章 2.2.4 反复说过）。
4. **grid 太小**（比如 only 8 个 program 但 GPU 有 100+ SM）→ GPU 利用率才 8% 但你以为是其他问题。先看 grid 的元素个数。
5. **autotune 的 `key` 没包含会影响最优解的参数** → 命中错误的缓存，结果对但慢。
6. **num_stages 太大** → SMEM 用爆，编译器报 `out of resource`。砍小试试。
7. **想给 BLOCK_SIZE 一个非 constexpr 值** → 写法错误。BLOCK_SIZE 必须 `: tl.constexpr`，host 侧用关键字传 `BLOCK_SIZE=1024`。
8. **二维分块时 BLOCK_M × BLOCK_N 太大撑爆寄存器** → 比如 256×256 一个 block，光累加器就 256×256×4=256 KB > 单 SM 容量。控制 `BLOCK_M × BLOCK_N ≤ 128*256` 即可。

### 9.8.4 思考题

1. 假设你要写一个 RoPE（Rotary Position Embedding）kernel，输入 shape 是 `(num_tokens, num_heads, head_size)`，`head_size = 128`，每个 (token, head) 内部独立做一次旋转变换。你会选什么 BLOCK_SIZE / grid？为什么？
2. 在 `kernel_unified_attention` 里 vLLM 选 `BLOCK_M = 64, BLOCK_N = 32`。如果改成 `BLOCK_M = 128, BLOCK_N = 64`（块更大）会发生什么？哪些资源会先吃紧？
3. 9.5.3 节说"小 GPU 用 GROUP_SIZE_M = 4"，背后逻辑是什么？（提示：每个 group 同时 active 的 program 数 = `GROUP_SIZE_M × N_blocks`，要跟 SM 数匹配）
4. autotune 第一次跑会触发"编译 + 跑一遍"所有候选 config。如果你有 20 个候选 config、每个 kernel 编译 + 跑一次要 0.3 s，第一次 launch 要多久？这意味着什么？怎么避免？
5. 写一个小实验：拿第 3 章的 `vector_add_kernel`，BLOCK_SIZE 取 64、256、1024、4096、16384、65536 各跑一次，画出 BLOCK_SIZE vs 耗时的曲线。是不是单调？拐点在哪？为什么？

---

## 9.9 一句话总结

> **BLOCK_SIZE 决定"一个 program 的工作量"，grid 决定"一共有多少 program"**。先按 9.8.1 那张表填默认值，跑通；觉得慢再做两步：(a) `triton.autotune` 搜分块；(b) 二维 matmul/attention 加 swizzle。剩下的优化（流水线、warp specialization、async copy）都是小数点后的事，前两步占 90% 收益。

读到这里，你已经具备了**自己设计一个 Triton kernel 的所有调参直觉**。回头再看第 7 章 vLLM 的 `kernel_unified_attention` 那一长串 constexpr 和 grid，你应该能看着代码就脑补出"作者为什么这么选"了。
