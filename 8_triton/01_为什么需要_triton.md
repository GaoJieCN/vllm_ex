# 第 1 章：为什么需要 OpenAI Triton？

> **本章干什么**：在你认真学一个新工具之前，最该问的问题是 "为什么不用我已经会的那个？"。本章就把"PyTorch 已经够用了吧""那为什么不直接写 CUDA"这两个最常见的疑问彻底回答清楚。读完本章你会知道：在大语言模型（Large Language Model，简称 LLM）推理这种场景下，**用 PyTorch 搭出来的算子为什么慢**，**用 CUDA C++ 写又为什么贵**，以及 OpenAI Triton 是如何在两者之间精确卡住一个甜点位的。
>
> 本章节内容：
>
> - 1.1：先回顾 LLM 推理时一个 Layer 是怎么算的，看清楚"瓶颈在哪"。
> - 1.2：用 PyTorch 直接搭算子的两个根本问题：访存爆炸 + 不能精细控制硬件。
> - 1.3：用 CUDA C++ 写算子的痛：代码量大、心智负担重、迭代慢。
> - 1.4：OpenAI Triton 是怎么定位自己的：保留"块级"控制权，把"线程级"细节交给编译器。
> - 1.5：一组真实数字感受一下差距。

---

## 1.1 先看一下 LLM 推理时到底在算什么

我们以阿里通义千问的 Qwen 系列大语言模型为例。当一条用户请求进入 vLLM 后，模型一层一层往前推，每一层（Layer）大致由这些算子组成：

```
   Token Embedding
        │
        ▼
 ┌─────────────────────────────┐
 │      Decoder Layer × N      │   N 通常是 32、48、80……
 │  ┌────────────────────────┐ │
 │  │   RMSNorm（归一化）     │ │
 │  ├────────────────────────┤ │
 │  │   Q/K/V Projection     │ │   线性层（矩阵乘）
 │  ├────────────────────────┤ │
 │  │   RoPE（位置编码）      │ │
 │  ├────────────────────────┤ │
 │  │   Attention            │ │   ★ 计算瓶颈
 │  ├────────────────────────┤ │
 │  │   Output Projection    │ │
 │  ├────────────────────────┤ │
 │  │   RMSNorm              │ │
 │  ├────────────────────────┤ │
 │  │   MLP（含 SiLU/GeLU）   │ │
 │  └────────────────────────┘ │
 └─────────────────────────────┘
        │
        ▼
   Logits → Sampling → 下一个 Token
```

里面任何一个方块都是一个"算子"（Operator）。其中**注意力（Attention）算子**是最关键的：

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)\,V
$$

它由若干步"矩阵乘 + 数学运算 + 矩阵乘"组成，并且伴随着大量对显存（HBM，全称 High Bandwidth Memory）的访问。

> **为什么注意力是瓶颈？**
>
> 因为 LLM 推理是**自回归**（autoregressive）的：每生成一个新 token，都得拿这个新 token 的 query 跟"前面所有 token 的 key、value"做一次注意力。前面 token 的 key、value 是一边生成一边累计的，叫 **KV Cache**。会话越长，KV Cache 越大，注意力算子就越是被"读 KV Cache"这件事 dominated（主宰）。这种被访存而不是被算力卡住性能的现象，专门有个名字叫 **memory-bound**（访存瓶颈）。

如果一个算子被访存卡住，那它跑得快不快不取决于"GPU 算得多快"，而取决于"HBM 一秒能搬多少字节、以及你能不能在搬一次的同时算尽可能多的东西"。这就是后面要反复出现的 **算子融合（kernel fusion）** 的物理基础。

---

## 1.2 直接用 PyTorch 搭算子，问题出在哪？

你可能会想："不就是矩阵乘加上 softmax 嘛，PyTorch 写起来一行的事啊"。我们先来看 ref 里给出的 PyTorch 原生 softmax 实现（针对二维张量按行做 softmax）：

```python
import torch

def naive_softmax(x):
    """
    输入：x，shape = (M, N)
    输出：y，对每一行做 softmax，shape = (M, N)
    """
    x_max = x.max(dim=1)[0]            # 读 MN 个元素，写 M 个元素
    z = x - x_max[:, None]             # 读 MN+M 个元素，写 MN 个元素
    numerator = torch.exp(z)           # 读 MN 个元素，写 MN 个元素
    denominator = numerator.sum(dim=1) # 读 MN 个元素，写 M 个元素
    ret = numerator / denominator[:, None]  # 读 MN+M 个元素，写 MN 个元素
    return ret
```

每一行注释里都标了"这一步要从 HBM 读多少个元素 / 写多少个元素回去"。把它们加起来：

| 操作 | 读 (read) | 写 (write) |
|---|---|---|
| `x.max(dim=1)` | MN | M |
| `x - x_max[:, None]` | MN + M | MN |
| `torch.exp(z)` | MN | MN |
| `numerator.sum(dim=1)` | MN | M |
| `numerator / denominator[:, None]` | MN + M | MN |
| **总计** | **5MN + 2M** | **3MN + 2M** |

也就是这条 `naive_softmax`，每生成一行 N 维输出，要跟 HBM 来回搬 **8MN + 4M** 个元素。

**问题在哪儿？** —— 这一段计算理论上你只需要 **读一遍 x、写一遍 y**（即读 MN、写 MN，合计 2MN），就够了。但是 PyTorch 中的每一句代码（`x.max`、`x - x_max[:, None]`、`torch.exp`……）都对应一个独立的 GPU kernel；每个 kernel 启动时数据要从 HBM 读进 GPU 寄存器、计算完再写回 HBM，**中间结果不可避免地反复在 HBM 与寄存器之间来回搬运**。

这就引出了第一个根本痛点：

> **PyTorch 算子是"组合式"的，每个组件都默认 "我读一次 HBM、算一下、写回 HBM"，无法在 HBM 这一层做 kernel 融合。**

> 注意：PyTorch 2.x 提供了 `torch.compile` / `torch.jit.script` / Inductor 这些自动融合工具。它们能干一部分活，但是：
>
> - 复杂控制流、复杂 mask 经常被它放弃；
> - 它生成出来的 kernel 没法"由人"在分块大小、warp 数、流水线深度这些维度上做精细调优；
> - 涉及到 KV Cache 这种带"分页"和"非连续物理布局"的特殊访存模式时，它也不敢碰。

第二个根本痛点是：

> **你拿不到对硬件的精细控制权**：分块大小（tile size）、SIMD（单指令多数据）的载入粒度、计算与访存的流水线重叠、占用多少 warp（线程束）、用不用 TensorCore（张量计算单元）……这些 PyTorch 都包得严严实实。**你想精调？做不到。**

而恰恰这些对推理性能而言都是命门。

---

## 1.3 那直接用 CUDA C++ 写不就行了？

理论上行，但是"贵"。让我们看看 CUDA C++ 写一个 softmax kernel 大概要操心什么：

```c++
// 伪代码
__global__ void softmax_kernel(const float* x, float* y, int M, int N) {
    int row = blockIdx.x;                      // ← 我是哪一行？
    int tid = threadIdx.x;                     // ← 在 thread block 里我是第几个 thread？
    int block_size = blockDim.x;               // ← thread block 的大小是多少？

    extern __shared__ float shared_buf[];      // ← 申请 shared memory
    // 1. 协作加载这一行到 shared memory
    for (int i = tid; i < N; i += block_size) {
        shared_buf[i] = x[row * N + i];
    }
    __syncthreads();                           // ← 手动同步！

    // 2. 每个 thread 算一个局部最大值
    float local_max = -INFINITY;
    for (int i = tid; i < N; i += block_size) {
        local_max = fmaxf(local_max, shared_buf[i]);
    }
    // 3. warp shuffle 做 warp 级 reduce → block 级 reduce → 全局最大值
    //    要写一堆 __shfl_xor_sync 之类的代码，还要分 warp 内 / warp 间两层
    ...

    // 4. 同样的套路再做一次 sum
    ...

    // 5. 还要操心 N 不是 32 的整数倍时怎么处理边界
    // 6. 还要操心数值稳定性（先减最大值再 exp）
    // 7. 还要操心 shared memory bank conflict（共享内存银行冲突）
    // 8. 还要操心是用 ldg.128 还是 ldg.32 来加载，对齐怎么办
    ...
}
```

把这堆活全部写正确并不难，但要写**得跟 cuBLAS 一样快**就非常难。问题是：

| 痛点 | 描述 |
|---|---|
| 心智负担重 | thread / warp / block / grid 四级层级，再加 shared memory / register 两层片上存储，再加 sync / shuffle / atomic 三种通信原语 |
| 代码量爆炸 | 一个 attention kernel 写下来轻松上千行 |
| 调优靠手感 | 每换一种 GPU 架构（A100、H100、L40、4090……）最优分块大小都不一样 |
| 迭代周期长 | 一个新算子从想法到 SOTA 性能往往要几周 |
| 对 Python 不友好 | 你要把 .cu 文件编译成 .so，再用 pybind11/ctypes 包一层；Python 改一行就要 rebuild |

---

## 1.4 OpenAI Triton 的定位：把"线程级"还给编译器，把"块级"留给你

OpenAI Triton（后文都简称 Triton）想解决的问题是："能不能让我用 Python 写一个性能接近 cuBLAS 的 GPU 算子？"它给出的答案分两步：

**第一步**：**算子的最小编程单元从"thread"提升到"block"（也叫 tile，分块）**。

```
 CUDA 的视角                       Triton 的视角
 ┌─────────────────┐               ┌─────────────────┐
 │ grid            │               │ grid            │
 │  ┌─block─┐...   │               │  ┌─program─┐... │
 │  │ warp  │      │               │  │ ─────── │    │
 │  │ ┌──┐  │      │               │  │ 一次处理  │    │
 │  │ │T │  │      │               │  │  一整个  │    │
 │  │ │T │  │      │               │  │  数据块  │    │
 │  │ └──┘  │      │               │  │ ─────── │    │
 │  └───────┘      │               │  └─────────┘    │
 │ (T = thread)    │               │ 你不直接写线程     │
 └─────────────────┘               └─────────────────┘
```

CUDA 让你写"一个线程要做什么"，Triton 让你写"一个 program 要把这一整块数据怎么处理掉"。一个 program 内部到底拆成多少 warp（线程束，一组 32 个 thread 协同执行的硬件单元）、每个 warp 怎么协作 —— 编译器替你想。

**第二步**：**保留"块级"的精细控制权**。

下面这些你**还是有权利控制**的：

| 你能控制的 | Triton 中怎么写 |
|---|---|
| 一个 program 处理多大的数据块（tile size） | 在 kernel 签名里把 `BLOCK_SIZE` 标成 `tl.constexpr`，外面调用时传 |
| 总共启动多少个 program（grid 维度） | 启动 kernel 时传 `kernel[(grid_x, grid_y, ...)]` |
| 一个 program 用多少个 warp（影响并行度和占用率） | `kernel[grid](..., num_warps=4)` |
| 流水线深度（计算和访存的重叠层数） | `kernel[grid](..., num_stages=3)` |
| 数据从 HBM 怎么加载、是否用 mask | `tl.load(ptr, mask=..., other=0.0)` |
| 是否走 TensorCore | 写 `tl.dot(a, b)`，编译器自动用 |

而下面这些细节 Triton 帮你接管掉了：

| Triton 替你想的 | 解释 |
|---|---|
| 线程怎么排布 | 一个 program 里的 N 个 thread 怎么分工，编译器决定 |
| 内存合并访问（coalescing） | 同一个 warp 的 32 个 thread 一次访存最好落在连续 128 字节内，由编译器保证 |
| 自动同步 | warp 间和线程间的同步点编译器自动插入 |
| 共享显存（shared memory）的分配 | 需要的时候编译器自动开 |
| Bank conflict（共享显存银行冲突） | 编译器优化掉 |

一句话总结：

> **CUDA 让你做"显微镜级"的微观调优，每个 thread 都得管；Triton 让你做"分块级"的宏观调优，写起来像 NumPy，跑起来像 cuBLAS。**

---

## 1.5 一组真实数字

以 ref 里给的 softmax 性能比较为例（输入 shape = 1024 × 1024）：

| 实现 | 耗时 |
|---|---|
| PyTorch 原生（`torch.softmax`） | 0.672 ms |
| Triton（手写 V1，~30 行核心代码） | 0.163 ms |
| **加速比** | **4.11×** |

为什么能快 4 倍？回到 1.2 里那张表：PyTorch 原生版本要从 HBM 来回搬 ~8MN 个元素，Triton 的"融合 softmax"版本只需要搬 ~2MN（读一次 x、写一次 y）。**理论上限就是 8/2 = 4 倍，Triton 几乎跑满了这个上限。**

而代码量和心智负担呢？**比 PyTorch 原生版本只多了不到 30 行**。这就是 Triton 的甜点位。

---

## 1.6 一句话总结

| 选项 | 性能上限 | 心智负担 | 适合的人 |
|---|---|---|---|
| PyTorch 原生算子 | 约 cuBLAS 的 25% ~ 60% | 极低（写公式） | 训练阶段、模型搭建、不卡推理性能的场景 |
| `torch.compile` / Inductor | 约 cuBLAS 的 50% ~ 80% | 低（加一行装饰器） | 大部分场景的"自动加速"，无法精调 |
| **OpenAI Triton** | **约 cuBLAS 的 80% ~ 100%** | **中（30~300 行 Python）** | **LLM 推理框架、自定义算子、研究性 kernel** |
| CUDA C++ | 100%+（极致优化下能超 cuBLAS） | 高（500~5000 行 .cu） | 库作者、硬件厂商、研究 SOTA kernel |

LLM 推理框架要的是"足够快、写得快、改得快"，所以 Triton 几乎是默认答案。下一章我们就来看 Triton 究竟怎么"以块为单位"看 GPU。
