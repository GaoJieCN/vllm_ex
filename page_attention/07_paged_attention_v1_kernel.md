# 第 7 章：PagedAttention v1 Kernel —— 行级解析

## 这一章在解决什么？

前面的章节我们走完了 KV cache 的"上下游"：

- 第 4 章讲了 Python 端怎么管 KV block（分配、释放、前缀复用）；
- 第 5 章讲了调度器怎么给 GPU 准备 `block_table`（块表）和 `slot_mapping`（写入槽位映射）；
- 第 6 章讲了 `reshape_and_cache_kernel` 怎么把"刚算好的 K/V"按槽位写进 KV cache。

到这里，KV cache 里已经躺着这条序列从第 0 个 token 到上一步生成的那个 token 的全部 Key、Value 向量。**这一章要讲的就是 decode 阶段最关键的一步：拿当前这个 token 的 Query，去和 KV cache 里所有历史 Key、Value 做 attention，算出 output。**

主角是 vLLM `csrc/attention/attention_kernels.cuh` 里那个约 500 行的 `paged_attention_kernel` 模板。它有两个对外的实例：

| 实例 | 路径 | 何时使用 |
|------|------|---------|
| `paged_attention_v1_kernel` | `csrc/attention/paged_attention_v1.cu` | 中等序列长度，shared memory 装得下整条序列的 logits |
| `paged_attention_v2_kernel` | `csrc/attention/paged_attention_v2.cu` | 长序列，单个 CUDA 线程块装不下整条 logits，要分 partition 算 |

> 名词速查：
> - **Query / Key / Value（Q / K / V）**：Transformer attention 的三个核心张量。Q 是当前要算 attention 的 token 的"问句向量"，K、V 来自 KV cache 是历史 token 的"键向量 / 值向量"。完整公式 $\text{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\dfrac{Q K^{\top}}{\sqrt{d}}\right) V$，其中 $d = \text{head\_size}$。
> - **logits**：softmax 之前的那串原始注意力分数 `Q · K^T / sqrt(d)`，每个历史 token 一个 fp32 数。
> - **partition**：把一条很长的序列沿时间轴切成若干段，每段单独算 partial softmax，最后再用 [online softmax](../%E5%90%8D%E8%AF%8D%E8%A7%A3%E9%87%8A.md) 合并。v1 不分 partition，v2 分。
> - 其他术语（warp / lane / shared memory / thread group / coalesced 访存 / fp16 / SM …）请配合 `名词解释.md` 阅读。

本章只讲 **v1 这条不带 partition 的路径**。读完之后下一章再看 v2 怎么把同一个模板改造成"分 partition + 在线归约"。

---

## 本章导航

| 小节 | 主角 | 一句话讲什么 |
|------|------|---------------------------------------------|
| **7.1** | grid / 线程组织的心智模型 | 一个 CUDA 线程块在干嘛、`THREAD_GROUP_SIZE` 等模板参数怎么算出来的 |
| **7.2** | 工作流程总览 | 用伪代码 + 一张端到端流程图把 6 个 phase 串起来 |
| **7.3** | Phase 1：把 Query 拉进 shared memory | `q_vecs` 在 shared memory 里的"奇怪"摆法是为后面的 dot 服务 |
| **7.4** | Phase 2：算 logits = QK^T | 怎么按 KV block 遍历、怎么查页表、怎么用 `Qk_dot` 在 thread group 内 reduce |
| **7.5** | Phase 3：求 qk_max | 为什么要做线程块级 reduce、`red_smem[2 * NUM_WARPS]` 前后两半各干嘛 |
| **7.6** | Phase 4：softmax 归一化 | 用 max-trick 算稳定的 softmax，`block_sum` 求 exp_sum |
| **7.7** | Phase 5：算 output = softmax · V | warp 内 lane 怎么分配 head_size 的"行"，每个线程的 partial sum 含义 |
| **7.8** | Phase 6：跨 lane 与跨 warp 的 reduce → 写出 | warp 内 reduce → 树形跨 warp reduce → warp 0 写到 global memory |
| **7.9** | launcher 的几个细节 | `shared_mem_size` 怎么算、为什么 v1 长序列会装不下 |
| **7.10** | 总结：v1 的优势与局限 | 什么时候选 v1、什么时候必须切到 v2 |

读完之后你应该能回答：

- [ ] 一个 CUDA 线程块（128 个 CUDA 线程）是怎么把"一条序列、一个 head 的 attention"分给 4 个 warp 协作算的？
- [ ] 为什么 K cache 要拆成 `[..., head_size/x, block_size, x]` 这种 5 维形状？kernel 是怎么利用它做 coalesced 访存的？
- [ ] `THREAD_GROUP_SIZE`、`NUM_VECS_PER_THREAD`、`NUM_V_VECS_PER_ROW`、`NUM_ROWS_PER_THREAD` 分别是什么、值怎么算的？
- [ ] Phase 6 的"树形 reduce"为什么写一半线程读一半线程？为什么用 `lane % NUM_V_VECS_PER_ROW == 0` 当过滤条件？
- [ ] 为什么这条路径叫 "v1"？它在多长的序列上会出问题？

> ⚠️ 撞名提醒：本章会高频出现两种"block"——
> - **CUDA 线程块（thread block）**：CUDA 编程概念，128 个 CUDA 线程组成的协作单位，跑在同一个 SM（Streaming Multiprocessor，流式多处理器）上、共享一块 shared memory。
> - **KV block（KV 页）**：vLLM PagedAttention 的存储单位，一页装 `BLOCK_SIZE`（vLLM 默认 16）个 token 的 K/V 向量。
>
> 本章约定：所有 GPU 编程意义上的 block 都写成 **CUDA 线程块** 或 **thread block**；所有 vLLM 存储意义上的 block 都写成 **KV block**；单字 "block" 不出现。模板参数 `BLOCK_SIZE` 永远表示 KV 页大小，与 CUDA 线程块大小（`NUM_THREADS = 128`）无关。

---

## 7.1 心智模型：一个 CUDA 线程块（thread block）在干嘛

### 7.1.1 grid / block 配置

`paged_attention_v1_kernel` 由 host 端 launcher 启动，grid 配置在这里：

```86:90:vllm/csrc/attention/paged_attention_v1.cu
  dim3 grid(num_heads, num_seqs, 1);          // 网格三维：(注意力头数, 序列数, 1)
  dim3 block(NUM_THREADS);                    // 每个 CUDA 线程块默认 128 个线程
  const at::cuda::OptionalCUDAGuard device_guard(device_of(query));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
```

含义：

- **x 维 `num_heads`**：每个 attention 头互相独立，各开一个 CUDA 线程块；
- **y 维 `num_seqs`**：每条 decode 子序列互相独立，各开一个 CUDA 线程块（这里 `num_seqs` 是这一步要做 attention 的子序列数，decode 阶段就是 batch 中正在 decode 的请求数）；
- **z 维 = 1**：v1 不分 partition，所以 z 永远是 1。`paged_attention_v2_kernel` 会让 z 维等于 partition 数；
- **每个 CUDA 线程块 `NUM_THREADS = 128`**（v1 默认值）→ 4 个 warp（每个 warp 32 个 CUDA 线程）。

所以**每个 CUDA 线程块对应到任务上是这么一句话**：

> "**给定一个 `(seq_idx, head_idx)` 对，对该序列的所有 KV block 做一次完整的 attention：先算 logits（Q·K^T），再算 softmax，再算 output（softmax · V）。**"

这一坨工作要在一个 CUDA 线程块内完成，所以核心问题是：**怎么让这 128 个 CUDA 线程协作处理一个序列的所有 KV block？**

### 7.1.2 线程组织：thread → thread group → warp → thread block

vLLM 在 `attention_kernels.cuh` 里定义了一组关键模板常量。下面以 `BLOCK_SIZE=16`（KV 页大小）、`HEAD_SIZE=128`（每头维度）、`scalar_t = fp16` 这套主流配置为例算清楚：

```133:163:vllm/csrc/attention/attention_kernels.cuh
  constexpr int THREAD_GROUP_SIZE = MAX(WARP_SIZE / BLOCK_SIZE, 1);
  constexpr int NUM_THREAD_GROUPS =
      NUM_THREADS / THREAD_GROUP_SIZE;             // 注意：这里假设 THREAD_GROUP_SIZE 整除 NUM_THREADS
  assert(NUM_THREADS % THREAD_GROUP_SIZE == 0);
  constexpr int NUM_TOKENS_PER_THREAD_GROUP =
      DIVIDE_ROUND_UP(BLOCK_SIZE, WARP_SIZE);
  constexpr int NUM_WARPS = NUM_THREADS / WARP_SIZE;
  const int thread_idx = threadIdx.x;
  const int warp_idx = thread_idx / WARP_SIZE;
  const int lane = thread_idx % WARP_SIZE;
  ...
  // 一个向量类型，存放 Key 或 Query 的一段。
  // 向量大小这样设计：让一个 thread group 里所有线程合起来一次正好取 16 字节。
  // 例如 thread_group=4、scalar_t=half 时，VEC_SIZE = 16 / (4 * sizeof(half)) = 2。
  constexpr int VEC_SIZE = MAX(16 / (THREAD_GROUP_SIZE * sizeof(scalar_t)), 1);
  using K_vec = typename Vec<scalar_t, VEC_SIZE>::Type;
  using Q_vec = typename Vec<scalar_t, VEC_SIZE>::Type;
  using Quant_vec = typename Vec<cache_t, VEC_SIZE>::Type;

  constexpr int NUM_ELEMS_PER_THREAD = HEAD_SIZE / THREAD_GROUP_SIZE;
  constexpr int NUM_VECS_PER_THREAD = NUM_ELEMS_PER_THREAD / VEC_SIZE;
```

代入 `WARP_SIZE=32, BLOCK_SIZE=16, NUM_THREADS=128, HEAD_SIZE=128, sizeof(fp16)=2`，逐个算出来：

| 概念（变量名） | 计算公式 | 默认值 | 含义（普通话版） |
|---------------|---------|--------|----------------|
| `THREAD_GROUP_SIZE` | `max(WARP_SIZE / BLOCK_SIZE, 1)` | `max(32/16, 1) = 2` | 处理"一个 token 的 Q·K 点积"时一组协作的 CUDA 线程数 |
| `NUM_THREAD_GROUPS` | `NUM_THREADS / THREAD_GROUP_SIZE` | `128/2 = 64` | 一个 CUDA 线程块里一共有多少个 thread group |
| `NUM_TOKENS_PER_THREAD_GROUP` | `ceil(BLOCK_SIZE / WARP_SIZE)` | `ceil(16/32) = 1` | 一个 thread group 单次循环处理几个 token |
| `NUM_WARPS` | `NUM_THREADS / WARP_SIZE` | `128/32 = 4` | 一个 CUDA 线程块里有几个 warp |
| `VEC_SIZE` | `max(16 / (THREAD_GROUP_SIZE × sizeof(scalar_t)), 1)` | `max(16/(2×2), 1) = 4` | 每个 CUDA 线程一次读取的元素个数（半精度 fp16 时是 4 个，凑够 8 字节） |
| `NUM_ELEMS_PER_THREAD` | `HEAD_SIZE / THREAD_GROUP_SIZE` | `128/2 = 64` | 同 group 里每个线程负责 head_size 中的多少个元素 |
| `NUM_VECS_PER_THREAD` | `NUM_ELEMS_PER_THREAD / VEC_SIZE` | `64/4 = 16` | 每个线程要拿几"组" `VEC_SIZE` 元素的向量来覆盖完它在 head_size 上的份额 |

**用一句话理解 thread group**：一个 token 的 Q 向量长 `head_size = 128`，太大了一个 CUDA 线程拿不动，所以 `THREAD_GROUP_SIZE = 2` 个线程组成一个 thread group，**两个线程平分这 128 维**，每个线程拿 64 维（拆成 16 个长度为 4 的 fp16 向量）。同一个 thread group 一起 dot 出**同一个 token** 的 `q · k` 标量。

### 7.1.3 一张关系图

```
                       一个 CUDA 线程块（128 个 CUDA 线程，4 个 warp）
   ┌─────────────────────────────────────────────────────────────────────────────┐
   │ warp 0 (lane 0..31)        warp 1                  warp 2          warp 3   │
   │ ┌─────────────┐ ┌──────┐                                                    │
   │ │ thread group│ │ ...  │   ← 16 个 thread group / warp（16 = 32/2）          │
   │ │  lane 0,1   │ │      │     每个 group 一次算一个 token 的 q·k 标量           │
   │ └─────────────┘ └──────┘                                                    │
   └─────────────────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼ 4 个 warp 把这条序列的 KV block 轮流抢着算
   KV block 索引：  0   1   2   3   4   5   6   7   8   9   10  11  ...
   被 warp 处理：   w0  w1  w2  w3  w0  w1  w2  w3  w0  w1  w2   w3
                    └─ block_idx % 4 == warp_idx（v1 路径下 start_block_idx = 0） ─┘
```

整张图的关键信息：

- **CUDA 线程块的"外部并行维度"** = `(num_heads, num_seqs)`：每对 (head, seq) 各一个 CUDA 线程块；
- **CUDA 线程块的"内部协作维度"** = 4 个 warp 在 KV block 维度上"轮流值班"，1个 warp 1次处理1个 KV block, warp 内的 16 个 thread group 各自负责本 KV block 中的一个 token；
- **每个 thread group 又用 2 个 CUDA 线程** 把那个 token 的 Q·K 点积按 head_size 维平分。

后面所有 phase 都在围绕这套"3 层嵌套"展开。

---

## 7.2 工作流程总览（伪代码 + 图）

### 7.2.1 端到端伪代码

```python
# ===== 一个 CUDA 线程块对应 (seq_idx, head_idx) =====
warp_idx, lane = ...
thread_group_idx, thread_group_offset = ...

# Phase 1: 每个 CUDA 线程把自己负责的 q 段加载到 shared memory 的 q_vecs
load q_vecs from q to shared mem

# Phase 2: 遍历这条序列的所有 KV block，算出每个历史 token 的 logit = q·k * scale
qk_max = -INF
for kv_block_idx in range(num_seq_blocks):
    if kv_block_idx % NUM_WARPS != warp_idx:
        continue                                  # 4 个 warp 之间分配 KV block
    physical_kv_block_id = block_table[kv_block_idx]   # 页表查询：逻辑 → 物理

    for token in tokens_in(KV_block):             # thread group 协作算一个 token 的 q·k
        load k_vecs from key_cache[physical_kv_block_id, ..., token, ...]
        qk = q . k * scale                        # 点积，组内 reduce
        if thread_group_offset == 0:
            logits[token_idx] = qk                # 写到 shared memory
            update qk_max                         # 顺手维护本线程见过的最大值

# Phase 3: 线程块级 reduce，把所有 CUDA 线程见过的 qk_max 汇总成全局最大值
__syncthreads()
qk_max = block_reduce_max(qk_max)

# Phase 4: 用 max-trick 算稳定的 softmax
for token_idx in tokens:
    logits[token_idx] = exp(logits[token_idx] - qk_max)
exp_sum = block_reduce_sum(logits[*])
for token_idx in tokens:
    logits[token_idx] /= exp_sum                  # logits 现在变成 softmax 概率

# Phase 5: 再次遍历 KV block，这次取的是 V，做 sum(softmax * V)
accs[NUM_ROWS_PER_THREAD] = 0
for kv_block_idx in range(num_seq_blocks):
    if kv_block_idx % NUM_WARPS != warp_idx:
        continue
    physical_kv_block_id = block_table[kv_block_idx]
    load v_vec from value_cache[physical_kv_block_id, ..., token, ...]
    accs += logits_vec * v_vec                    # 每个线程累加自己负责的 head_size 行

# Phase 6: 跨 lane / 跨 warp reduce 把每个 head_size 行的累加值合并起来
out[head_size] = reduce_across_warps(accs)
write to global memory
```

### 7.2.2 端到端流程图

```
                      paged_attention_v1_kernel  端到端流程

  ┌─ Phase 1 ──────────────────────────────────────────────────────────────┐
  │ Q[seq, head, :]  ──load──►  shared_mem.q_vecs[group_offset][vec_idx]   │
  └────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
  ┌─ Phase 2 ──────────────────────────────────────────────────────────────┐
  │ for each KV block (warp 间分担):                                       │
  │   block_table[kv_block_idx] → physical_kv_block_id                     │
  │   for each token in KV block (thread group 间分担):                    │
  │     k_vecs = K_cache[physical_kv_block_id, kv_head, :, token]          │
  │     qk = Qk_dot(q_vecs, k_vecs) * scale     ← group 内 shfl reduce     │
  │     shared_mem.logits[token_idx] = qk       ← 只 group leader 写       │
  │     qk_max = max(qk_max, qk)                                           │
  └────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
  ┌─ Phase 3 ──────────────────────────────────────────────────────────────┐
  │ qk_max = block_reduce_max(qk_max)            ← 用 red_smem[0..NUM_WARPS]│
  └────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
  ┌─ Phase 4 ──────────────────────────────────────────────────────────────┐
  │ logits[i] = exp(logits[i] - qk_max)                                    │
  │ exp_sum = block_sum(logits[*])               ← 用 red_smem[NUM_WARPS..2N]│
  │ logits[i] /= exp_sum                          ← 现在 logits = softmax 值│
  └────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
  ┌─ Phase 5 ──────────────────────────────────────────────────────────────┐
  │ for each KV block (warp 间分担):                                       │
  │   block_table[kv_block_idx] → physical_kv_block_id                     │
  │   v_vec = V_cache[physical_kv_block_id, kv_head, row_idx, token]       │
  │   accs[i] += dot(logits_vec, v_vec)          ← 每个 lane 自己累加       │
  └────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
  ┌─ Phase 6 ──────────────────────────────────────────────────────────────┐
  │ warp 内：相邻 lane shfl_xor 求和（合并同一行不同列）                    │
  │ 跨 warp：树形 reduce（warp 3→warp 1, warp 2→warp 0, warp 1→warp 0）     │
  │ warp 0 把 accs[i] 写到 out[seq, head, :]（fp32 → fp16）                 │
  └────────────────────────────────────────────────────────────────────────┘
```

带着这张图我们看代码就快得多。

---

## 7.3 Phase 1：把 Query 拉进 shared memory

### 7.3.1 这一步在干嘛

**目标**：把当前 (seq, head) 这条 query 向量（长度 = `head_size`，例 128）从 global memory 搬到 shared memory，让后面 Phase 2 反复读它的时候命中 shared memory（约 100× 快于全局显存）。

### 7.3.2 源码

```168:184:vllm/csrc/attention/attention_kernels.cuh
  // 把 query 加载到寄存器和 shared memory。
  // 同一个 thread group 的不同 CUDA 线程持有 query 中不同的段。
  // 例如 thread_group_size=4 时，组内第 1 个线程持有 query 的第 0、4、8、… 个 vec，
  // 第 2 个线程持有 query 的第 1、5、9、… 个 vec，依次类推。
  // NOTE(woosuk): q 是从 qkv 张量切出来的，不一定是连续内存。
  const scalar_t* q_ptr = q + seq_idx * q_stride + head_idx * HEAD_SIZE;
  __shared__ Q_vec q_vecs[THREAD_GROUP_SIZE][NUM_VECS_PER_THREAD];
#pragma unroll
  for (int i = thread_group_idx; i < NUM_VECS_PER_THREAD;
       i += NUM_THREAD_GROUPS) {
    const int vec_idx = thread_group_offset + i * THREAD_GROUP_SIZE;
    q_vecs[thread_group_offset][i] =
        *reinterpret_cast<const Q_vec*>(q_ptr + vec_idx * VEC_SIZE);
  }
  __syncthreads();   // TODO(naed90): 也许可以换成更轻量的 memory wall 提升一点性能
```

### 7.3.3 要点

1. **`q_ptr` 直接定位到当前 `(seq_idx, head_idx)` 这一行 query**：
   - `q` 的形状是 `[num_seqs, num_heads, head_size]`；
   - 偏移 = `seq_idx * q_stride + head_idx * HEAD_SIZE`，其中 `q_stride = num_heads * head_size`（host 端计算好传进来，见 `paged_attention_v1.cu` 第 58 行）。

2. **shared memory 的二维数组 `q_vecs[THREAD_GROUP_SIZE][NUM_VECS_PER_THREAD]`**：每个线程负责的向量都按 `(thread_group_offset, vec_position)` 摆放（fp16 + group=2 + head_size=128 时是 `[2][16]` 共 128 个 fp16 向量，每个向量 4 个 fp16 元素）。

3. **循环 `for (i = thread_group_idx; i < NUM_VECS_PER_THREAD; i += NUM_THREAD_GROUPS)`**：64 个 thread group 协作把 16 个 vec 加载完。**同一个 group 里的两个线程都参与拷贝**——只是各自拷自己负责的那个 `thread_group_offset`。

4. **为什么要这么"奇怪"的摆法？**

   后面 Phase 2 算 `qk = Q · K`时，**每个 thread group 拿同一组 K vec**（同一个 token 的 K），而 group 里 2 个线程各自手上的 q 是「q 向量被沿 head_size 切成 2 段后的不同那一段」。这样 dot 就自然变成：

   ```text
   group leader  (thread_group_offset = 0)：算 q[0..63]·k[0..63]
   group worker  (thread_group_offset = 1)：算 q[64..127]·k[64..127]
                     │                              │
                     └──── shfl_xor reduce ─────────┘
                                  │
                                  ▼
                        完整的 q·k = sum 这俩
   ```

   `q_vecs` 的二维下标 `[thread_group_offset][vec_position]` 让"组内第 i 号线程"能直接在 `q_vecs[i]` 里找到自己手上的全部 q 向量段，完美配合 Phase 2 的内层循环。

5. **`__syncthreads()`** 保证所有线程都完成 q_vecs 的写入，再进 Phase 2 读。

---

## 7.4 Phase 2：算 logits = QK^T

这是整个 kernel 最长、最复杂的一段，做的事情：**遍历这条序列的所有 KV block，把每个历史 token 的 `q · k * scale` 算出来塞进 shared memory 的 `logits[token_idx]`，顺便维护当前线程见过的最大值 `qk_max`。**

### 7.4.1 准备工作：shared memory 规划 + warp 间分配

```186:202:vllm/csrc/attention/attention_kernels.cuh
  // shared memory 规划（动态分配的部分由启动参数给定大小）。
  extern __shared__ char shared_mem[];
  // NOTE(woosuk): 用 fp32 存 softmax logits 以保证精度。
  float* logits = reinterpret_cast<float*>(shared_mem);
  // reduction 用的临时空间（前一半给 qk_max，后一半给 exp_sum）。
  __shared__ float red_smem[2 * NUM_WARPS];

  // x == THREAD_GROUP_SIZE * VEC_SIZE
  // 一个 thread group 一次从 K cache 拿 x 个元素。
  constexpr int x = 16 / sizeof(cache_t);
  float qk_max = -FLT_MAX;

  // 遍历这条序列的所有 KV block。
  // 每次循环，一个 warp 拿一个 KV block；
  // 一个 warp 里的所有 thread group 协作处理这个 KV block 内的 token。
  const int* block_table = block_tables + seq_idx * max_num_blocks_per_seq;
```

要点：

- **`logits`** 在 shared memory，长度 = `padded_max_seq_len`（向上对齐到 KV `BLOCK_SIZE` 的整数倍），每个 token 一个 fp32。这是 v1 路径**只能服务中等序列长度**的根本原因（见 7.9）。

- **`red_smem[2 * NUM_WARPS]`** 是给 reduce 用的临时空间，长度只有 `2 × 4 = 8` 个 fp32。**为什么是 2 倍？**
  - 前半 `red_smem[0..NUM_WARPS-1]`：Phase 3 求 `qk_max` 时每个 warp leader 把自己 warp 的 max 写到这里（见 7.5 第 313 行）；
  - 后半 `red_smem[NUM_WARPS..2*NUM_WARPS-1]`：Phase 4 求 `exp_sum` 时 `block_sum<NUM_WARPS>(&red_smem[NUM_WARPS], ...)` 用这一半（见 7.6 第 334 行）。
  - 两个 reduce 不重叠使用同一段，故必须各占 NUM_WARPS 个 slot。

- **`x = 16 / sizeof(cache_t)`**：fp16 时 `x = 8`，fp8 时 `x = 16`。这个 `x` 就是第 3 章讲过的 K cache 的"内层向量化维度"——下面会详细解释。

### 7.4.2 K cache 的 5 维布局回顾

K cache 在显存里是这种 5 维形状（详见第 3 章 3.4 节）：

```text
key_cache.shape = [num_blocks, num_kv_heads, head_size / x, block_size, x]
                       │           │             │              │       │
                       │           │             │              │       └─ 内部最快变化的轴：x 个元素 = 16 字节
                       │           │             │              └─ 一个 KV block 里的 token 槽位编号
                       │           │             └─ head_size 被切成 head_size/x 段（chunk）
                       │           └─ 哪个 KV head（GQA 下若干 query head 共用一个 KV head）
                       └─ 物理 KV block 编号
```

为什么把 `head_size` 拆成 `(head_size/x, ..., x)` 这两段、中间夹一个 `block_size`？

**目的**：让"一个 thread group 一次访问"在显存里恰好落在连续 16 字节上，凑齐一次 128-bit 向量化访存。

更直观的画法（fp16、`block_size=16`、`head_size=128`、`x = 16/2 = 8`）：

```
                  block_size = 16 列（token 槽位）
                  ◄─────────────────────────────────────────►
   head_size      ┌──── chunk 0 ────┐ ┌──── chunk 1 ────┐ ...   ◄── head_size/x = 16 段
   = 128 行       │  ┌─token 0 ─┐   │ │  ┌─token 0 ─┐   │
   被切成 16      │  │ 8 elem   │←──┼─┼──┤ 8 elem   │   │
   个 chunk       │  └──────────┘   │ │  └──────────┘   │
                  │  ┌─token 1 ─┐   │ │   ...           │
                  │  │ 8 elem   │   │ │                 │
                  │  └──────────┘   │ │                 │
                  │   ...           │ │                 │
                  └─────────────────┘ └─────────────────┘
                  ▲                ▲
                  └─ 同一 chunk 内同一 token 的 8 个元素是物理上连续的 16 字节
                     一个 thread group 一次拿这 16 字节就完事
```

这样 **同一个 warp 的 32 个 thread**（也就是 16 个 thread group，每组 2 线程）同时访问连续地址，硬件可以用一次 transaction 完成 —— 这就是 [coalesced 访存](../%E5%90%8D%E8%AF%8D%E8%A7%A3%E9%87%8A.md#coalesced-%E8%AE%BF%E5%AD%98%E5%90%88%E5%B9%B6%E8%AE%BF%E5%AD%98)，是 GPU 全局内存带宽利用率的关键。

### 7.4.3 主循环：拿 K vec、算点积、写 logits

```222:303:vllm/csrc/attention/attention_kernels.cuh
  for (int block_idx = start_block_idx + warp_idx; block_idx < end_block_idx;
       block_idx += NUM_WARPS) {
    // NOTE(woosuk): block_table 里存的是 int32 的 KV block 编号。
    // 这里 cast 到 int64 是因为之后要乘 kv_block_stride，可能溢出 int32。
    // （略去 blocksparse 分支的 mask 处理，本章只看普通 attention）
    ...
    const int64_t physical_block_number =
        static_cast<int64_t>(block_table[block_idx]);

    // 把 key 加载到寄存器。同一 thread group 内不同线程持有 key 的不同段。
    for (int i = 0; i < NUM_TOKENS_PER_THREAD_GROUP; i++) {
      const int physical_block_offset =
          (thread_group_idx + i * WARP_SIZE) % BLOCK_SIZE;
      const int token_idx = block_idx * BLOCK_SIZE + physical_block_offset;
      K_vec k_vecs[NUM_VECS_PER_THREAD];

#pragma unroll
      for (int j = 0; j < NUM_VECS_PER_THREAD; j++) {
        const cache_t* k_ptr =
            k_cache + physical_block_number * kv_block_stride +
            kv_head_idx * kv_head_stride + physical_block_offset * x;
        const int vec_idx = thread_group_offset + j * THREAD_GROUP_SIZE;
        const int offset1 = (vec_idx * VEC_SIZE) / x;        // 在哪个 chunk
        const int offset2 = (vec_idx * VEC_SIZE) % x;        // chunk 内偏移

        if constexpr (KV_DTYPE == Fp8KVCacheDataType::kAuto) {
          k_vecs[j] = *reinterpret_cast<const K_vec*>(
              k_ptr + offset1 * BLOCK_SIZE * x + offset2);
        } else {
          // fp8 量化路径：先按 fp8 读出，再用 k_scale 反量化成 fp16/bf16。
          ...
        }
      }

      // 算点积。函数内部包含一次 thread group 内的归约。
      // 此时返回的是已经 reduce 完的完整 q·k 标量。
      float qk = scale * Qk_dot<scalar_t, THREAD_GROUP_SIZE>::dot(
                             q_vecs[thread_group_offset], k_vecs);
      // 如果给了 ALiBi 斜率，加上线性位置偏置项。
      qk += (alibi_slope != 0) ? alibi_slope * (token_idx - seq_len + 1) : 0;

      if (thread_group_offset == 0) {
        // 把"组内归约后的"结果写进 shared memory。
        // NOTE(woosuk): padding 出来的槽位必须写 0，避免污染后面的 softmax。
        const bool mask = token_idx >= seq_len;
        logits[token_idx - start_token_idx] = mask ? 0.f : qk;
        // 顺手维护本线程见过的最大 qk。
        qk_max = mask ? qk_max : fmaxf(qk_max, qk);
      }
    }
  }
```

逐项解释：

1. **KV block 在 warp 间的分配**：
   ```cpp
   for (block_idx = start_block_idx + warp_idx; block_idx < end_block_idx; block_idx += NUM_WARPS)
   ```
   v1 路径里 `start_block_idx = 0`，所以 4 个 warp 各处理 `block_idx % 4 == warp_idx` 的 KV block。**每个 warp 都在干活，没人闲着**，4 个 warp 完美分摊整个序列。

2. **`physical_block_number = block_table[block_idx]`**：这就是**关键的"页表查询"**——把序列里第 `block_idx` 个逻辑 KV block 翻译成物理 KV block 编号。这一步对应第 4、5 章建立起来的 block_table 数据结构。

3. **`physical_block_offset = (thread_group_idx + i * WARP_SIZE) % BLOCK_SIZE`**：
   - `BLOCK_SIZE = 16`、`NUM_TOKENS_PER_THREAD_GROUP = 1` 时（默认），i 永远是 0；
   - `thread_group_idx` 取值 0..63，对 16 取模后是 0..15 循环；
   - 所以**第 0..15 号 thread group 各负责本 KV block 中的一个 token**（warp 0 内的 16 个 group 处理完一个 KV block 的 16 个 token）；
   - 余下 48 个 group（warp 1..3 的 group）处理别的 KV block 中的 token——这一点和上面 warp 间分配呼应。

4. **取 K vec 的指针计算**（这是整个 kernel 最让人头疼的一段）：
   ```cpp
   k_ptr = k_cache + physical_block_number * kv_block_stride
                   + kv_head_idx * kv_head_stride
                   + physical_block_offset * x;          // 选定 token 槽位
   const int offset1 = (vec_idx * VEC_SIZE) / x;          // chunk index
   const int offset2 = (vec_idx * VEC_SIZE) % x;          // chunk 内偏移
   k_vecs[j] = *(K_vec*)(k_ptr + offset1 * BLOCK_SIZE * x + offset2);
   ```
   翻译回 K cache 的 5 维下标：
   ```text
   k_cache[physical_block_number, kv_head_idx, offset1, physical_block_offset, offset2 .. offset2+VEC_SIZE-1]
   ```
   也就是从"chunk = `offset1`、token = `physical_block_offset`、chunk 内起点 = `offset2`"开始连续读 `VEC_SIZE` 个元素。**因为 K cache 的特殊布局，warp 内 16 个 group 同时访问的位置正好落在连续 256 字节里**，硬件做 coalesced + L1 cache 命中。

5. **`Qk_dot<scalar_t, THREAD_GROUP_SIZE>::dot(...)`**（定义在 `csrc/attention/attention_utils.cuh`）做的事：
   - 每个 CUDA 线程算 `q_vecs[thread_group_offset][j] · k_vecs[j]`（共 `NUM_VECS_PER_THREAD` 个 vec）的 partial sum；
   - 然后对 mask = `THREAD_GROUP_SIZE/2, ..., 1` 做 `__shfl_xor_sync` 把 group 内 partial sum 加到一起；
   - 返回完整的 `q · k` 标量（注意：thread group 是 warp 的子集，shfl 指令只在 warp 内有效，所以这里没问题）。

6. **`scale * qk`**：`scale = 1/sqrt(head_size)`（host 端预先算好），实现注意力公式里那个 `q·k / sqrt(d)`。

7. **`alibi_slope * (token_idx - seq_len + 1)`**：可选的 [ALiBi](../%E5%90%8D%E8%AF%8D%E8%A7%A3%E9%87%8A.md) 位置偏置。ALiBi 是一种**线性距离衰减**的相对位置编码方法（Press et al. 2022），不需要 RoPE 那种旋转矩阵，直接在 attention score 上加一个负的、随距离增长的偏置。`alibi_slope = 0` 时分支被编译器消掉，零开销。

8. **mask 的含义**：序列长度不一定恰好是 `BLOCK_SIZE` 的整数倍，最后一个 KV block 的后面几个槽位是空闲的（padding）。`token_idx >= seq_len` 就是这种"越界"槽位，对应的 logit 写 0 防止后面 softmax 被污染。

9. **`thread_group_offset == 0` 才写 logits**：因为 `Qk_dot::dot` 完后只有 group 内 lane-0（即 `thread_group_offset == 0` 的那个线程）持有的 `qk` 是完整结果，让一个就够了。

---

## 7.5 Phase 3：求 qk_max（CUDA 线程块级 reduce）

### 7.5.1 这一步在干嘛

Phase 2 结束后，每个**写过 logits 的线程**（即每个 thread group 的 leader）手上的 `qk_max` 只是它自己处理过的那些 token 的最大 q·k。**整个序列的全局 qk_max** 必须把这些 partial max 合并起来，才能在 Phase 4 里做数值稳定的 softmax（max-trick）。

合并要做两件事：
1. **warp 内**：32 个 lane 的 partial max 合并成一个 warp 级的 max；
2. **跨 warp**：4 个 warp 级的 max 再合并成线程块级的 max，最后广播给所有 128 个线程。

### 7.5.2 源码

```304:325:vllm/csrc/attention/attention_kernels.cuh
  // 在同一个 warp 内做 reduce，得到这个 warp 自己的 qk_max（还没跨 warp）。
  // 注意：每个 thread group 的 0 号线程已经在 Phase 2 里 reduce 过了，
  //       所以这里 mask 从 WARP_SIZE/2 一直减到 THREAD_GROUP_SIZE 就够，再小没意义。
#pragma unroll
  for (int mask = WARP_SIZE / 2; mask >= THREAD_GROUP_SIZE; mask /= 2) {
    qk_max = fmaxf(qk_max, VLLM_SHFL_XOR_SYNC(qk_max, mask));
  }
  if (lane == 0) {
    red_smem[warp_idx] = qk_max;          // warp leader 把本 warp 的 max 写到 shared memory
  }
  __syncthreads();

  // TODO(woosuk): 这一段还能简化。
  // 把 4 个 warp 的 max 合并成全序列的 max。
  qk_max = lane < NUM_WARPS ? red_smem[lane] : -FLT_MAX;
#pragma unroll
  for (int mask = NUM_WARPS / 2; mask >= 1; mask /= 2) {
    qk_max = fmaxf(qk_max, VLLM_SHFL_XOR_SYNC(qk_max, mask));
  }
  // 把全局 qk_max 广播给线程块内每个 CUDA 线程。
  qk_max = VLLM_SHFL_SYNC(qk_max, 0);
```

### 7.5.3 经典两阶段 reduce

1. **warp 内**：循环里 `mask` 从 `WARP_SIZE/2 = 16` **递减**到 `THREAD_GROUP_SIZE = 2`（mask 每步除以 2，即 16 → 8 → 4 → 2），每步用 `__shfl_xor_sync` 把 lane 和 lane^mask 的值取 max。
   - 之所以下界停在 `THREAD_GROUP_SIZE = 2` 而不是 1：Phase 2 末尾只有 group leader 写了 logits、维护了 `qk_max`，group 内非 leader 线程的 `qk_max` 是初值 `-FLT_MAX`。所以从 `mask = 1` 开始的 reduce 会把这些 `-FLT_MAX` 合进来——没坏，但也没用，浪费一步指令。

2. **每个 warp 的 lane 0** 写 `red_smem[warp_idx]`，得到 4 个 warp 各自的 max。

3. **`__syncthreads()`** 后让 lane 0..3（如果 `NUM_WARPS = 4` 的话）从 `red_smem` 里加载这 4 个值，再在 warp 内做一次 `__shfl_xor_sync` reduce。

4. **`VLLM_SHFL_SYNC(qk_max, 0)`** 把 lane 0 的最终结果广播到所有 lane。最终所有 128 个线程都拿到同一个 `qk_max`。

> 这里 `VLLM_SHFL_XOR_SYNC` 和 `VLLM_SHFL_SYNC` 是 vLLM 在 `csrc/cuda_compat.h` 里定义的宏，分别对应 CUDA 的 `__shfl_xor_sync` / `__shfl_sync`（NVIDIA GPU）和 `__shfl_xor` / `__shfl`（AMD ROCm）。它们都是 warp 内的 shuffle 指令——**不经过共享内存，直接在 32 个 lane 的寄存器之间交换数据**，是 warp 内 reduce 最快的写法。

---

## 7.6 Phase 4：softmax 归一化

### 7.6.1 这一步在干嘛

把 Phase 2 写到 `logits[]` 里的原始注意力分数转成 softmax 概率。直接算 `softmax(x_i) = exp(x_i) / Σ exp(x_j)` 容易因为 `exp(x_i)` 溢出（fp32 极限是 e^88.7 ≈ 3.4e38）。所以用**数值稳定的 max-trick**：

$$\mathrm{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}} = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}, \quad m = \max_j x_j$$

每个 `x_i - m ≤ 0`，所以 `exp(x_i - m) ∈ (0, 1]`，永远不会溢出。Phase 3 里已经把全局 `m = qk_max` 算出来广播给所有线程了，正好接上。

### 7.6.2 源码

```327:341:vllm/csrc/attention/attention_kernels.cuh
  // 算 exp(logits - qk_max) 并求和。
  float exp_sum = 0.f;
  for (int i = thread_idx; i < num_tokens; i += NUM_THREADS) {
    float val = __expf(logits[i] - qk_max);    // __expf 是快速 fp32 exp
    logits[i] = val;                           // 用减完最大值后的 exp 覆盖原 logit
    exp_sum += val;
  }
  exp_sum = block_sum<NUM_WARPS>(&red_smem[NUM_WARPS], exp_sum);

  // 真正算 softmax：除以 exp_sum。
  const float inv_sum = __fdividef(1.f, exp_sum + 1e-6f);   // +1e-6 避免除 0
  for (int i = thread_idx; i < num_tokens; i += NUM_THREADS) {
    logits[i] *= inv_sum;
  }
  __syncthreads();
```

### 7.6.3 要点

1. **`for (i = thread_idx; i < num_tokens; i += NUM_THREADS)`**：128 个线程按 stride 切分 `num_tokens` 个 logit，每个线程处理 `ceil(num_tokens / 128)` 个。

2. **`block_sum<NUM_WARPS>(&red_smem[NUM_WARPS], exp_sum)`**：定义在 `attention_kernels.cuh` 文件开头第 44-77 行。逻辑和 Phase 3 的两阶段 reduce 几乎一样：
   - warp 内用 `__shfl_xor_sync` 把 32 个 lane 的 partial sum 加到一起；
   - warp leader 写 `red_smem[warp_idx]`；
   - `__syncthreads()` 后用一个 warp 把 4 个 warp 的 sum 再 reduce 一次；
   - 广播给所有线程。
   - 这里**用的是 `red_smem` 的后半段**（`&red_smem[NUM_WARPS]` 指针偏移 `NUM_WARPS` 个 fp32），和 Phase 3 用的前半段不冲突。这就是 7.4.1 里说"前一半给 qk_max、后一半给 exp_sum"的原因。

3. **`__expf`**：CUDA 的快速近似 `exp` 指令（精度比 `expf` 略低，速度快 ~10×）。

4. **第二个循环把 `logits[i]` 原地除以 `exp_sum`**，乘以 `inv_sum` 比直接除快。这一步之后，`logits[i]` 就不是原来的 q·k 了，而是该 token 在 softmax 分布里的概率值。

5. **末尾的 `__syncthreads()`**：保证 Phase 5 读 `logits[]` 时，所有线程都已经把自己负责的那一段除完了。

---

## 7.7 Phase 5：算 output = softmax · V

### 7.7.1 这一步在干嘛

attention 公式的最后一步：把 softmax 概率当权重，对 V cache 里所有历史 token 的 V 向量做加权求和，得到这一个 (seq, head) 对应的 output 向量（长度 = `head_size`）。

数学上：

$$\mathrm{output}[h] = \sum_{t=0}^{\text{seq\_len}-1} \mathrm{softmax\_logits}[t] \cdot V[t, h], \quad h = 0, 1, \ldots, \text{head\_size}-1$$

### 7.7.2 V cache 的布局回顾

V cache 比 K cache 简单一点，只有 4 维：

```text
value_cache.shape = [num_blocks, num_kv_heads, head_size, block_size]
                                                  │           │
                                                  │           └─ 这个 KV block 里 16 个 token 的 V 值
                                                  └─ head_size 维度（不切 chunk）
```

每个 KV head 内部：**外层是 `head_size = 128` 行，内层是 `block_size = 16` 列**（每列一个 token）。可以画成一张 `128 × 16` 的矩阵：

```
                   block_size = 16 列 (token)
                  ◄────────────────────────────────►
   head_size=128  ┌────┬────┬────┬─ … ─┬────┬────┐
        行        │row0│v0,0│v0,1│     │    │    │
                  ├────┼────┼────┼─ … ─┼────┼────┤
                  │row1│v1,0│v1,1│     │    │    │
                  ├────┼────┼────┼─ … ─┼────┼────┤
                  │ …  │    │    │     │    │    │
                  └────┴────┴────┴─ … ─┴────┴────┘
```

Phase 5 要做的就是：从这个矩阵里读 V 元素，按 `softmax_logits[token]` 加权累加到一个长度为 `head_size` 的 output 向量。

### 7.7.3 lane → row 的分配规则

```354:364:vllm/csrc/attention/attention_kernels.cuh
  // 每个 CUDA 线程一次从 V cache 拿 16 字节。
  constexpr int V_VEC_SIZE = MIN(16 / sizeof(scalar_t), BLOCK_SIZE);
  using V_vec = typename Vec<scalar_t, V_VEC_SIZE>::Type;
  using L_vec = typename Vec<scalar_t, V_VEC_SIZE>::Type;
  using V_quant_vec = typename Vec<cache_t, V_VEC_SIZE>::Type;
  using Float_L_vec = typename FloatVec<L_vec>::Type;

  constexpr int NUM_V_VECS_PER_ROW = BLOCK_SIZE / V_VEC_SIZE;
  constexpr int NUM_ROWS_PER_ITER = WARP_SIZE / NUM_V_VECS_PER_ROW;
  constexpr int NUM_ROWS_PER_THREAD =
      DIVIDE_ROUND_UP(HEAD_SIZE, NUM_ROWS_PER_ITER);
```

代入 fp16、`block_size=16`、`head_size=128`：

| 模板常量 | 计算 | 值 | 含义 |
|---------|------|----|----|
| `V_VEC_SIZE` | `min(16/sizeof(fp16), 16) = min(8, 16)` | **8** | 一个 CUDA 线程一次从 V cache 读 8 个 fp16（= 16 字节，凑满一次向量化访存） |
| `NUM_V_VECS_PER_ROW` | `BLOCK_SIZE / V_VEC_SIZE = 16/8` | **2** | 一行（一个 head_size 维度）有 16 个元素，按 V_VEC_SIZE 切就是 2 个 vec |
| `NUM_ROWS_PER_ITER` | `WARP_SIZE / NUM_V_VECS_PER_ROW = 32/2` | **16** | warp 内 32 个 lane 一次能覆盖 16 行（每行 2 个 lane） |
| `NUM_ROWS_PER_THREAD` | `ceil(HEAD_SIZE / NUM_ROWS_PER_ITER) = ceil(128/16)` | **8** | 每个 CUDA 线程要循环 8 次，才覆盖完 head_size 全部 128 行 |

可视化：

```
                  block_size = 16 列（token 槽位）
                  ◄──── lane 偶数取左半 8 列 ────► ◄──── lane 奇数取右半 8 列 ────►
                  ┌────────────────────────────────┬────────────────────────────────┐
   head_size=128  │ row 0   ◄── lane 0 ─────────► │ ◄── lane 1 ─────────► │       │ ← 第 0 轮 (i=0) 处理 row 0..15
        行        │ row 1   ◄── lane 2 ─────────► │ ◄── lane 3 ─────────► │       │
                  │ row 2   ◄── lane 4 ─────────► │ ◄── lane 5 ─────────► │       │
                  │ ...                            │                       │       │
                  │ row 15  ◄── lane 30 ────────► │ ◄── lane 31 ────────► │       │
                  ├────────────────────────────────┴───────────────────────┴───────┤
                  │ row 16  ◄── lane 0 ─────────► │ ◄── lane 1 ─────────► │       │ ← 第 1 轮 (i=1) 处理 row 16..31
                  │ ...                                                            │
                  │ row 112 ◄── lane 0 ─────────► │ ◄── lane 1 ─────────► │       │ ← 第 7 轮 (i=7) 处理 row 112..127
                  └────────────────────────────────────────────────────────────────┘
```

具体规则（来自源码）：

```cpp
const int physical_block_offset = (lane % NUM_V_VECS_PER_ROW) * V_VEC_SIZE;
                                   //  └─ 偶数 lane：0；奇数 lane：8
const int row_idx = lane / NUM_V_VECS_PER_ROW + i * NUM_ROWS_PER_ITER;
                       //  └─ lane / 2，0..15
                                                     //  └─ 这是循环变量 i 的偏移
```

**简单理解**：32 个 lane 排成一个 `(16 行 × 2 列)` 的矩阵，每个 lane 占据 V cache 矩阵中"第 row_idx 行、第 physical_block_offset 起的 8 列"那个 16-byte 小块；`NUM_ROWS_PER_THREAD = 8` 轮循环，每轮处理 16 行，最后正好覆盖完 128 行。

### 7.7.4 主循环

```366:429:vllm/csrc/attention/attention_kernels.cuh
  // NOTE(woosuk): 累加器用 fp32 保证精度。
  float accs[NUM_ROWS_PER_THREAD];
#pragma unroll
  for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
    accs[i] = 0.f;
  }

  scalar_t zero_value;
  zero(zero_value);
  for (int block_idx = start_block_idx + warp_idx; block_idx < end_block_idx;
       block_idx += NUM_WARPS) {
    // （略去 blocksparse 分支）
    ...
    const int64_t physical_block_number =
        static_cast<int64_t>(block_table[block_idx]);
    const int physical_block_offset = (lane % NUM_V_VECS_PER_ROW) * V_VEC_SIZE;
    const int token_idx = block_idx * BLOCK_SIZE + physical_block_offset;
    L_vec logits_vec;
    from_float(logits_vec, *reinterpret_cast<Float_L_vec*>(logits + token_idx -
                                                           start_token_idx));

    const cache_t* v_ptr = v_cache + physical_block_number * kv_block_stride +
                           kv_head_idx * kv_head_stride;
#pragma unroll
    for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
      const int row_idx = lane / NUM_V_VECS_PER_ROW + i * NUM_ROWS_PER_ITER;
      if (row_idx < HEAD_SIZE) {
        const int offset = row_idx * BLOCK_SIZE + physical_block_offset;
        V_vec v_vec;

        if constexpr (KV_DTYPE == Fp8KVCacheDataType::kAuto) {
          v_vec = *reinterpret_cast<const V_vec*>(v_ptr + offset);
        } else {
          // fp8 量化路径：先按 fp8 读出，再用 v_scale 反量化。
          ...
        }
        if (block_idx == num_seq_blocks - 1) {
          // NOTE(woosuk): 最后一个 KV block 末尾的 padding 槽位可能含 NaN，
          // 必须显式置零。否则参与 dot 后会污染 accs。
          // 详见 https://github.com/vllm-project/vllm/issues/641
          scalar_t* v_vec_ptr = reinterpret_cast<scalar_t*>(&v_vec);
#pragma unroll
          for (int j = 0; j < V_VEC_SIZE; j++) {
            v_vec_ptr[j] = token_idx + j < seq_len ? v_vec_ptr[j] : zero_value;
          }
        }
        accs[i] += dot(logits_vec, v_vec);
      }
    }
  }
```

每次循环（处理一个 KV block）：

1. **取 `logits_vec`**：从 `logits[token_idx - start_token_idx]` 起读 `V_VEC_SIZE = 8` 个 softmax 概率（fp32 → 转成 fp16 vec，省寄存器）。

2. **取 `v_vec`**：从 V cache 读这 8 个 token 在 `row_idx` 这一行的 V 值。
   - 偏移 `row * BLOCK_SIZE + physical_block_offset`，正好对应 V cache 的 `[..., row_idx, physical_block_offset:+V_VEC_SIZE]` 切片，是连续 16 字节。

3. **`accs[i] += dot(logits_vec, v_vec)`**：8 个 softmax 概率分别乘以对应位置的 V 元素，再求和，得到一个 fp32 数。`accs[i]` 是 fp32 数组，长度 `NUM_ROWS_PER_THREAD = 8`，对应这个线程要处理的 8 行 head_size。

4. **last KV block 处理 NaN**：因为最后一个 KV block 可能没填满，里面可能有未初始化的 NaN 值。逐元素手动清零（参考 [vllm-project/vllm#641](https://github.com/vllm-project/vllm/issues/641)）。

每个 CUDA 线程的 `accs[i]` 最终就是 **它负责的那一行 head_size 的 partial sum**——partial 是因为：
- 同一行的 `NUM_V_VECS_PER_ROW = 2` 个 lane 各自分摊了 `BLOCK_SIZE = 16` 列中的一半（lane 偶数管前 8 列、lane 奇数管后 8 列），需要在 7.8.1 warp 内 reduce；
- 不同 warp 处理了不同的 KV block，需要在 7.8.2 跨 warp reduce。

---

## 7.8 Phase 6：跨 lane 与跨 warp 的 reduce → 写出

### 7.8.1 warp 内 reduce（合并同一行不同列的 partial sum）

**目的**：把 lane 偶数和 lane 奇数手上"同一行 row_idx 的两个 partial sum"加到一起，得到 warp 级别的"该行 partial sum"。

```431:441:vllm/csrc/attention/attention_kernels.cuh
  // warp 内做 reduce：把同一行不同列 lane 的 partial sum 合并。
#pragma unroll
  for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
    float acc = accs[i];
#pragma unroll
    for (int mask = NUM_V_VECS_PER_ROW / 2; mask >= 1; mask /= 2) {
      acc += VLLM_SHFL_XOR_SYNC(acc, mask);
    }
    accs[i] = acc;
  }
```

`NUM_V_VECS_PER_ROW = 2` 时只 reduce 1 步：相邻 lane（lane 0 ↔ lane 1, lane 2 ↔ lane 3, ...）xor 加起来。结果 **同一行的 2 个 lane 都拿到 warp 级 partial sum**（值相同，但还要继续跨 warp reduce 才是全局结果）。

### 7.8.2 跨 warp reduce（树形归并）

**目的**：4 个 warp 各自处理了不同的 KV block，每个 warp 内只是这个 warp 处理过的那部分 KV block 的累加。要把 4 个 warp 的累加值再加起来，才是这一行 head_size 的最终 sum。

跨 warp 没法直接 shfl，必须用 shared memory 中转。这里把原本装 logits 的 shared memory **重用**为 `out_smem`：

```442:476:vllm/csrc/attention/attention_kernels.cuh
  // NOTE(woosuk): 这里需要一个 barrier，因为 logits 占用的 shared memory
  // 马上要被 reuse 成 output 的临时空间。
  __syncthreads();

  // 跨 warp reduce。
  float* out_smem = reinterpret_cast<float*>(shared_mem);
#pragma unroll
  for (int i = NUM_WARPS; i > 1; i /= 2) {
    int mid = i / 2;
    // 上半的 warp 把自己的 accs 写到 shared memory。
    if (warp_idx >= mid && warp_idx < i) {
      float* dst = &out_smem[(warp_idx - mid) * HEAD_SIZE];
#pragma unroll
      for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
        const int row_idx = lane / NUM_V_VECS_PER_ROW + i * NUM_ROWS_PER_ITER;
        if (row_idx < HEAD_SIZE && lane % NUM_V_VECS_PER_ROW == 0) {
          dst[row_idx] = accs[i];
        }
      }
    }
    __syncthreads();

    // 下半的 warp 从 shared memory 读，累加到自己的 accs。
    if (warp_idx < mid) {
      const float* src = &out_smem[warp_idx * HEAD_SIZE];
#pragma unroll
      for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
        const int row_idx = lane / NUM_V_VECS_PER_ROW + i * NUM_ROWS_PER_ITER;
        if (row_idx < HEAD_SIZE && lane % NUM_V_VECS_PER_ROW == 0) {
          accs[i] += src[row_idx];
        }
      }
    }
    __syncthreads();
  }
```

**注意 shared memory 复用切换的真正位置**：是在 Phase 5 之后、Phase 6.2 之前的这个 `__syncthreads()`（第 444 行），不是 Phase 4 末尾。Phase 5 还在读 `logits` 当 softmax 概率用，所以那时还不能 reuse；用完了才能切。

**`NUM_WARPS = 4` 的树形 reduce 流程**：

```
轮次 1 (i = 4, mid = 2):
  warp 0  warp 1  warp 2  warp 3
    │       │       │       │
    │       │     (写 smem) (写 smem)
    │       │       │       │
    │       │       └───────┘
    │       │           │
    │       │       smem[0..1*HEAD_SIZE]
    │       │           │
    └───────┴── (读 smem 加到自己 accs) ──┘
    │       │
    ▼       ▼

轮次 2 (i = 2, mid = 1):
  warp 0  warp 1
    │       │
    │     (写 smem)
    │       │
    └─ (读 smem 加到 accs) ─┘
    │
    ▼
  warp 0 ← 持有 accs 的最终值
```

**为什么用 `lane % NUM_V_VECS_PER_ROW == 0` 当过滤条件？**

7.8.1 的 warp 内 reduce 之后，**同一行的 2 个 lane 手上 `accs[i]` 是相同值**（重复的）。如果不过滤，2 个 lane 都会写到 `dst[row_idx]`（race condition 但结果相同），或者读两次造成累加翻倍。所以让 `lane % 2 == 0`（偶数 lane）当代表，每行只让一个 lane 写/读。

### 7.8.3 写出结果到 global memory

```478:490:vllm/csrc/attention/attention_kernels.cuh
  // 把最终结果写出。
  if (warp_idx == 0) {
    scalar_t* out_ptr =
        out + seq_idx * num_heads * max_num_partitions * HEAD_SIZE +
        head_idx * max_num_partitions * HEAD_SIZE + partition_idx * HEAD_SIZE;
#pragma unroll
    for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
      const int row_idx = lane / NUM_V_VECS_PER_ROW + i * NUM_ROWS_PER_ITER;
      if (row_idx < HEAD_SIZE && lane % NUM_V_VECS_PER_ROW == 0) {
        from_float(*(out_ptr + row_idx), accs[i]);    // fp32 → 原始 dtype（如 fp16）
      }
    }
  }
```

要点：

1. **只让 warp 0 写**：因为树形 reduce 的最终结果都汇集到 warp 0；其他 warp 的 `accs[i]` 是中间状态，丢弃。

2. **`lane % NUM_V_VECS_PER_ROW == 0`**：同 7.8.2 的解释，每行只让一个 lane 负责写出。

3. **`from_float(...)`** 把 fp32 累加器转回原始 dtype（典型是 fp16）。

4. **`out_ptr` 偏移**：`paged_attention_v1_kernel` 里 `partition_idx = 0`、`max_num_partitions = 1`，化简后正是 `output[seq_idx, head_idx, :]`。在 v2 路径下这个偏移会包含 partition 维度，详见下一章。

---

## 7.9 launcher 里几个值得注意的点

```77:90:vllm/csrc/attention/paged_attention_v1.cu
  const int NUM_WARPS = NUM_THREADS / WARP_SIZE;
  int padded_max_seq_len =
      DIVIDE_ROUND_UP(max_seq_len, BLOCK_SIZE) * BLOCK_SIZE;
  int logits_size = padded_max_seq_len * sizeof(float);
  int outputs_size = (NUM_WARPS / 2) * head_size * sizeof(float);
  // Python 端的 vllm.worker.worker._check_if_can_support_max_seq_len 也要保持一致！
  int shared_mem_size = std::max(logits_size, outputs_size);

  dim3 grid(num_heads, num_seqs, 1);
  dim3 block(NUM_THREADS);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(query));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
```

要点：

1. **`padded_max_seq_len`**：把 `max_seq_len` 向上对齐到 `BLOCK_SIZE` 的整数倍。因为 kernel 里 logits 是按"整个 KV block 都参与计算"算的（最后一个 block 不满的部分用 mask 写 0），所以要预留这个对齐后的空间。

2. **`logits_size`**：Phase 2 写 logits 时占的 shared memory，每个 token 一个 fp32。

3. **`outputs_size = (NUM_WARPS / 2) * head_size * sizeof(float)`**：Phase 6.2 树形 reduce 第一轮要用 `NUM_WARPS / 2 = 2` 个长度为 `head_size` 的 fp32 数组（warp 2、warp 3 各写一份给 warp 0、warp 1 读），所以预留这么大。

4. **`shared_mem_size = max(logits_size, outputs_size)`**：因为 Phase 5 末尾的 `__syncthreads()` 之后 logits 不再被读，可以**复用同一段 shared memory** 给 Phase 6.2 的 `out_smem`。两者不同时存在，所以取 max 而非和。

5. **动态 shared memory**：`shared_mem` 在 kernel 里用 `extern __shared__ char shared_mem[];` 声明，启动时通过 `<<<grid, block, shared_mem_size, stream>>>` 第三个参数传大小（见 `paged_attention_v1.cu` 第 34 行 `LAUNCH_PAGED_ATTENTION_V1` 宏）。

6. **A100/H100 每个 SM 大约有 ~228KB shared memory**，给一个 CUDA 线程块分太多会限制并发数（同时能跑几个 CUDA 线程块在一个 SM 上），降低占用率。所以当 `max_seq_len` 大到一定程度让 `logits_size` 装不下，必须切换到 `paged_attention_v2_kernel`——这就是 v1 / v2 分家的根本原因。

---

## 7.10 总结：`paged_attention_v1_kernel` 的优势与局限

### 优势

- **一次 kernel 调用就搞定整套 attention**，启动开销小；
- **在 shared memory 里完整做 softmax**，数值稳定，逻辑简单（不需要 online softmax 的合并逻辑）；
- **KV `block_size = 16` + `head_size = 128` 这种主流配置非常好优化**，warp 内的 lane 分配天然对齐到向量化访存。

### 局限

- **shared memory 大小线性正比于 seq_len**：`logits_size = padded_seq_len × 4` 字节。比如 32K seq → 128KB shared memory，**单 CUDA 线程块装不下**（A100 单 block 上限 ~163KB）。
- **每个 (seq, head) 只用一个 CUDA 线程块**：当 batch 小、head 也少时（比如 batch_size=1、num_heads=32 的小模型 decode），`grid = (32, 1, 1)` 只能开 32 个 CUDA 线程块，远少于 GPU 上 SM 数（A100 是 108 个 SM），**SM 闲置严重**。长序列又没法靠并行 partition 来吃满硬件。

### 何时选 v1 / v2

| 场景 | 推荐 | 原因 |
|------|------|------|
| 序列长度 < ~8K，batch 适中 | v1 | shared memory 够用，少一次 reduce kernel 调用 |
| 序列长度 ≥ ~8K | v2（必须） | shared memory 装不下整条 logits |
| batch 很小、序列又长 | v2 | partition 维度可以填满 SM，提高并行度 |

vLLM 在 host launcher 里有自动选择逻辑（在 `csrc/attention/paged_attention_v2.cu` 和 Python 端的 backend 选择里），用户层面通常不需要手动指定。

---

下一章我们看 `paged_attention_v2_kernel` 是怎么用 partition + 在线归约（online softmax）解决这两个问题的。它复用了本章 90% 的代码（同一个 `paged_attention_kernel` 模板，只是 `PARTITION_SIZE > 0`），主要新增的是 `paged_attention_v2_reduce_kernel`——把 partition 间的 partial softmax 结果合并起来。
