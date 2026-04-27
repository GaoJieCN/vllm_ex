# 第 8 章：PagedAttention v2 Kernel —— 长序列优化

> `paged_attention_v2_kernel` 在 `paged_attention_v1_kernel` 的基础上引入 **序列方向的 partition + 双 CUDA kernel 在线归约**（计算 kernel `paged_attention_v2_kernel` + 归约 kernel `paged_attention_v2_reduce_kernel`），本质就是 FlashAttention 那套"把 softmax 拆成块算"的思路落到 paged attention 上。
>
> 术语提醒（沿用第 7 章约定）：本章里 **CUDA 线程块（thread block）** 和 **KV block** 是两种不同的 "block"，下文严格区分；单说"v1"/"v2"指的是 `paged_attention_v1_kernel`/`paged_attention_v2_kernel`。

## 8.1 v1 vs v2 一眼对比

| | `paged_attention_v1_kernel` | `paged_attention_v2_kernel` |
|---|---|---|
| Grid | `(num_heads, num_seqs, 1)` | `(num_heads, num_seqs, max_num_partitions)` |
| 涉及的 CUDA kernel 数 | 1（自身） | 2（`paged_attention_v2_kernel` 计算 + `paged_attention_v2_reduce_kernel` 归约） |
| shared mem 大小 | 与 seq_len 成正比 | 与 PARTITION_SIZE 成正比（默认 512） |
| 长序列友好度 | 差 | 好 |
| 输出 | 直接 `[num_seqs, num_heads, head_size]` | 中间 `tmp_out`、`exp_sums`、`max_logits`，最后由 `paged_attention_v2_reduce_kernel` 合成 |

`PARTITION_SIZE = 512` 这个常量写死在 launcher：

```43:46:vllm/csrc/attention/paged_attention_v2.cu
template <typename T, typename CACHE_T, int BLOCK_SIZE,
          vllm::Fp8KVCacheDataType KV_DTYPE, bool IS_BLOCK_SPARSE,
          int NUM_THREADS = 128, int PARTITION_SIZE = 512>
void paged_attention_v2_launcher(
```

意味着每个序列被切成若干 512-token 的 partition，每个 partition 独立做局部 attention，最后把结果合并。

---

## 8.2 计算 kernel `paged_attention_v2_kernel`：复用 v1 大部分代码

`paged_attention_v2_kernel` 直接 `paged_attention_kernel<..., PARTITION_SIZE>(...)`，传入 `PARTITION_SIZE > 0`：

```525:557:vllm/csrc/attention/attention_kernels.cuh
template <typename scalar_t, typename cache_t, int HEAD_SIZE, int BLOCK_SIZE,
          int NUM_THREADS, vllm::Fp8KVCacheDataType KV_DTYPE,
          bool IS_BLOCK_SPARSE,
          int PARTITION_SIZE>
__global__ void paged_attention_v2_kernel(
    float* __restrict__ exp_sums,  // [num_seqs, num_heads, max_num_partitions]
    float* __restrict__ max_logits,       // [num_seqs, num_heads,
                                          // max_num_partitions]
    scalar_t* __restrict__ tmp_out,       // [num_seqs, num_heads,
                                          // max_num_partitions, head_size]
    const scalar_t* __restrict__ q,       // [num_seqs, num_heads, head_size]
    ...
    paged_attention_kernel<scalar_t, cache_t, HEAD_SIZE, BLOCK_SIZE, NUM_THREADS,
                           KV_DTYPE, IS_BLOCK_SPARSE, PARTITION_SIZE>(
      exp_sums, max_logits, tmp_out, q, k_cache, v_cache, num_kv_heads, scale,
      block_tables, seq_lens, max_num_blocks_per_seq, alibi_slopes, q_stride,
      kv_block_stride, kv_head_stride, k_scale, v_scale, tp_rank,
      blocksparse_local_blocks, blocksparse_vert_stride, blocksparse_block_size,
      blocksparse_head_sliding_step);
}
```

里面所有的 if 判断都靠模板参数 `PARTITION_SIZE` 来 specialize。我们对照 `paged_attention_v1_kernel` 看一下 v2 模式下 `paged_attention_kernel` 的关键差异。

### 8.2.1 起止 KV block 范围

```108:131:vllm/csrc/attention/attention_kernels.cuh
  const int seq_idx = blockIdx.y;
  const int partition_idx = blockIdx.z;
  const int max_num_partitions = gridDim.z;
  constexpr bool USE_PARTITIONING = PARTITION_SIZE > 0;
  const int seq_len = seq_lens[seq_idx];
  if (USE_PARTITIONING && partition_idx * PARTITION_SIZE >= seq_len) {
    // No work to do. Terminate the thread block.
    return;
  }

  const int num_seq_blocks = DIVIDE_ROUND_UP(seq_len, BLOCK_SIZE);
  const int num_blocks_per_partition =
      USE_PARTITIONING ? PARTITION_SIZE / BLOCK_SIZE : num_seq_blocks;

  // [start_block_idx, end_block_idx) is the range of blocks to process.
  const int start_block_idx =
      USE_PARTITIONING ? partition_idx * num_blocks_per_partition : 0;
  const int end_block_idx =
      MIN(start_block_idx + num_blocks_per_partition, num_seq_blocks);
  const int num_blocks = end_block_idx - start_block_idx;

  // [start_token_idx, end_token_idx) is the range of tokens to process.
  const int start_token_idx = start_block_idx * BLOCK_SIZE;
  const int end_token_idx =
      MIN(start_token_idx + num_blocks * BLOCK_SIZE, seq_len);
  const int num_tokens = end_token_idx - start_token_idx;
```

关键就这一段：每个 CUDA 线程块不再处理 *整个序列*，只处理 **partition `partition_idx`** 内部的那些 KV block。

`num_blocks_per_partition = PARTITION_SIZE / BLOCK_SIZE = 512 / 16 = 32`（这里 `BLOCK_SIZE` 是 KV 页大小）。所以每个 CUDA 线程块最多算 32 个 KV block 的 attention。

### 8.2.2 partition 越界直接 return

如果当前 partition 的起始已经 ≥ seq_len（比如这个序列实际 800 token，分了 `ceil(800/512)=2` 个 partition，但 grid.z 是 batch 中最长那条序列定的，可能更大），直接 return 即可。

### 8.2.3 把局部 max/exp_sum 写到 global memory

在 `paged_attention_v1_kernel` 里 softmax 是 CUDA 线程块内一次性算完，结果直接喂给 phase 5 的 V 累加。

`paged_attention_v2_kernel` 中每个 CUDA 线程块算的是 **partition 内的 partial softmax**，它需要把：
- 该 partition 的局部 `qk_max`；
- 该 partition 的局部 `exp_sum`（已经减过 `qk_max`）；
- 该 partition 内 softmax · V 的局部输出（直接当成 V 的加权累加，未做最终归一化）；

写到 global memory，留给 `paged_attention_v2_reduce_kernel` 用。

```343:352:vllm/csrc/attention/attention_kernels.cuh
  // If partitioning is enabled, store the max logit and exp_sum.
  if (USE_PARTITIONING && thread_idx == 0) {
    float* max_logits_ptr = max_logits +
                            seq_idx * num_heads * max_num_partitions +
                            head_idx * max_num_partitions + partition_idx;
    *max_logits_ptr = qk_max;
    float* exp_sums_ptr = exp_sums + seq_idx * num_heads * max_num_partitions +
                          head_idx * max_num_partitions + partition_idx;
    *exp_sums_ptr = exp_sum;
  }
```

partition 输出写在 `tmp_out`：

```478:490:vllm/csrc/attention/attention_kernels.cuh
  // Write the final output.
  if (warp_idx == 0) {
    scalar_t* out_ptr =
        out + seq_idx * num_heads * max_num_partitions * HEAD_SIZE +
        head_idx * max_num_partitions * HEAD_SIZE + partition_idx * HEAD_SIZE;
    ...
```

注意这里的 `out_ptr` —— 在 `paged_attention_v2_kernel` 里它指向的就是 `tmp_out[seq_idx, head_idx, partition_idx, :]`。

每个 partition 的 `tmp_out` 当下"还没归一化"——即这就是 $\frac{\text{logits}_{partition}}{\sum \text{logits}_{partition}} \cdot V$，分母只是这个 partition 内部的 sum。`paged_attention_v2_reduce_kernel` 要做的就是用 max/exp_sum 把这些"局部归一化"调整成"全局归一化"。

---

## 8.3 归约 kernel `paged_attention_v2_reduce_kernel`：合并 partitions

```562:664:vllm/csrc/attention/attention_kernels.cuh
template <typename scalar_t, int HEAD_SIZE, int NUM_THREADS,
          int PARTITION_SIZE>
__global__ void paged_attention_v2_reduce_kernel(
    scalar_t* __restrict__ out,            // [num_seqs, num_heads, head_size]
    const float* __restrict__ exp_sums,    // [num_seqs, num_heads,
                                           // max_num_partitions]
    const float* __restrict__ max_logits,  // [num_seqs, num_heads,
                                           // max_num_partitions]
    const scalar_t* __restrict__ tmp_out,  // [num_seqs, num_heads,
                                           // max_num_partitions, head_size]
    const int* __restrict__ seq_lens,      // [num_seqs]
    const int max_num_partitions) {
  const int num_heads = gridDim.x;
  const int head_idx = blockIdx.x;
  const int seq_idx = blockIdx.y;
  const int seq_len = seq_lens[seq_idx];
  const int num_partitions = DIVIDE_ROUND_UP(seq_len, PARTITION_SIZE);
  if (num_partitions == 1) {
    // No need to reduce. Only copy tmp_out to out.
    scalar_t* out_ptr =
        out + seq_idx * num_heads * HEAD_SIZE + head_idx * HEAD_SIZE;
    const scalar_t* tmp_out_ptr =
        tmp_out + seq_idx * num_heads * max_num_partitions * HEAD_SIZE +
        head_idx * max_num_partitions * HEAD_SIZE;
    for (int i = threadIdx.x; i < HEAD_SIZE; i += blockDim.x) {
      out_ptr[i] = tmp_out_ptr[i];
    }
    // Terminate the thread block.
    return;
  }
  ...
```

`paged_attention_v2_reduce_kernel` 的 grid 是 `(num_heads, num_seqs)`，**每个 (seq, head) 一个 CUDA 线程块，作用是把这个序列在该 head 上的所有 partition 合成一个最终输出**。

### 8.3.1 fast path：只有 1 个 partition

如果序列实际只用了 1 个 partition（seq_len ≤ PARTITION_SIZE），不需要做归约，`paged_attention_v2_reduce_kernel` 直接把 `tmp_out` 拷贝到 `out` 即可。

### 8.3.2 真正归约时的两个步骤

**Step A：算"全局 max"**

```605:631:vllm/csrc/attention/attention_kernels.cuh
  float max_logit = -FLT_MAX;
  for (int i = threadIdx.x; i < num_partitions; i += blockDim.x) {
    const float l = max_logits_ptr[i];
    shared_max_logits[i] = l;
    max_logit = fmaxf(max_logit, l);
  }
  __syncthreads();

  // Get the global max logit.
  // Reduce within the warp.
#pragma unroll
  for (int mask = WARP_SIZE / 2; mask >= 1; mask /= 2) {
    max_logit = fmaxf(max_logit, VLLM_SHFL_XOR_SYNC(max_logit, mask));
  }
  if (lane == 0) {
    red_smem[warp_idx] = max_logit;
  }
  __syncthreads();
  // Reduce across warps.
  max_logit = lane < NUM_WARPS ? red_smem[lane] : -FLT_MAX;
#pragma unroll
  for (int mask = NUM_WARPS / 2; mask >= 1; mask /= 2) {
    max_logit = fmaxf(max_logit, VLLM_SHFL_XOR_SYNC(max_logit, mask));
  }
  // Broadcast the max value to all threads.
  max_logit = VLLM_SHFL_SYNC(max_logit, 0);
```

每个 partition 有自己的 `max_logit_p`，全局 max 就是所有 partition 的 max 之最大值。

**Step B：rescale 每个 partition 的 exp_sum、算全局 exp_sum**

```632:647:vllm/csrc/attention/attention_kernels.cuh
  // Load rescaled exp sums to shared memory.
  float* shared_exp_sums =
      reinterpret_cast<float*>(shared_mem + sizeof(float) * num_partitions);
  const float* exp_sums_ptr = exp_sums +
                              seq_idx * num_heads * max_num_partitions +
                              head_idx * max_num_partitions;
  float global_exp_sum = 0.0f;
  for (int i = threadIdx.x; i < num_partitions; i += blockDim.x) {
    float l = shared_max_logits[i];
    float rescaled_exp_sum = exp_sums_ptr[i] * expf(l - max_logit);
    global_exp_sum += rescaled_exp_sum;
    shared_exp_sums[i] = rescaled_exp_sum;
  }
  __syncthreads();
  global_exp_sum = block_sum<NUM_WARPS>(&red_smem[NUM_WARPS], global_exp_sum);
  const float inv_global_exp_sum = __fdividef(1.0f, global_exp_sum + 1e-6f);
```

**这段是整个 `paged_attention_v2_reduce_kernel` 的灵魂**。让我们用数学说清楚：

partition $p$ 内做的是

\[
  S_p = \sum_{i \in p} e^{x_i - m_p}, \qquad o_p = \sum_{i \in p} \frac{e^{x_i - m_p}}{S_p} v_i = \frac{1}{S_p} \sum_{i \in p} e^{x_i - m_p} v_i
\]

其中 $x_i = q \cdot k_i$，$m_p$ 是该 partition 内的最大值。

我们要的全局结果是

\[
  o = \sum_{i \in \text{all}} \frac{e^{x_i - m}}{S} v_i, \quad m = \max_p m_p, \quad S = \sum_p \sum_{i \in p} e^{x_i - m}
\]

其中 $S = \sum_p S_p \cdot e^{m_p - m}$（这就是 `rescaled_exp_sum = exp_sums[p] * expf(l - max_logit)` 的来源）。

而 partition 内的 $\sum_{i \in p} e^{x_i - m_p} v_i = S_p \cdot o_p$（因为我们在写 `tmp_out` 的时候已经除掉过一次 $S_p$）。

所以最终：

\[
  o = \frac{1}{S} \sum_p \big(\sum_{i \in p} e^{x_i - m_p} v_i\big) \cdot e^{m_p - m}
    = \frac{1}{S} \sum_p (S_p \cdot o_p) \cdot e^{m_p - m}
    = \sum_p \frac{S_p \cdot e^{m_p - m}}{S} \cdot o_p
\]

也就是说，**最终 output 就是对各 partition 的 `tmp_out` 做一个加权求和**，权重 = `S_p * e^(m_p - m) / S`，正是代码里的 `shared_exp_sums[p] / global_exp_sum`。

### 8.3.3 加权累加

```650:663:vllm/csrc/attention/attention_kernels.cuh
  // Aggregate tmp_out to out.
  const scalar_t* tmp_out_ptr =
      tmp_out + seq_idx * num_heads * max_num_partitions * HEAD_SIZE +
      head_idx * max_num_partitions * HEAD_SIZE;
  scalar_t* out_ptr =
      out + seq_idx * num_heads * HEAD_SIZE + head_idx * HEAD_SIZE;
#pragma unroll
  for (int i = threadIdx.x; i < HEAD_SIZE; i += NUM_THREADS) {
    float acc = 0.0f;
    for (int j = 0; j < num_partitions; ++j) {
      acc += to_float(tmp_out_ptr[j * HEAD_SIZE + i]) * shared_exp_sums[j] *
             inv_global_exp_sum;
    }
    from_float(out_ptr[i], acc);
  }
```

每个 CUDA 线程负责 `head_size` 维度的若干个元素，遍历 `num_partitions`，做加权和。完美对应上面公式。

写完，结束。

---

## 8.4 v2 launcher 中开内存与启动两个 CUDA kernel

```70:91:vllm/csrc/attention/paged_attention_v2.cu
  T* out_ptr = reinterpret_cast<T*>(out.data_ptr());
  float* exp_sums_ptr = reinterpret_cast<float*>(exp_sums.data_ptr());
  float* max_logits_ptr = reinterpret_cast<float*>(max_logits.data_ptr());
  T* tmp_out_ptr = reinterpret_cast<T*>(tmp_out.data_ptr());
  ...
  const int NUM_WARPS = NUM_THREADS / WARP_SIZE;
  int max_num_partitions = DIVIDE_ROUND_UP(max_seq_len, PARTITION_SIZE);
  int logits_size = PARTITION_SIZE * sizeof(float);
  int outputs_size = (NUM_WARPS / 2) * head_size * sizeof(float);

  // For paged attention v2 kernel.
  dim3 grid(num_heads, num_seqs, max_num_partitions);
  int shared_mem_size = std::max(logits_size, outputs_size);
  // For paged attention v2 reduce kernel.
  dim3 reduce_grid(num_heads, num_seqs);
  int reduce_shared_mem_size = 2 * max_num_partitions * sizeof(float);

  dim3 block(NUM_THREADS);
```

注意：

- **`logits_size = PARTITION_SIZE * sizeof(float) = 2 KB`** —— 不再依赖 seq_len，shared memory 完全可控；
- `paged_attention_v2_kernel` 的 grid 多了 z 维 = `max_num_partitions`，吃满 SM；
- `paged_attention_v2_reduce_kernel` 需要 `2 * num_partitions * 4 byte` 共享内存（max_logits + exp_sums），通常很小。

调用是按宏 `LAUNCH_PAGED_ATTENTION_V2(HEAD_SIZE)`：先启动 `paged_attention_v2_kernel`，再启动 `paged_attention_v2_reduce_kernel`。两者**默认在同一个 stream 上**，自动按顺序串行：

```26:41:vllm/csrc/attention/paged_attention_v2.cu
#define LAUNCH_PAGED_ATTENTION_V2(HEAD_SIZE)                                   \
  vllm::paged_attention_v2_kernel<T, CACHE_T, HEAD_SIZE, BLOCK_SIZE,           \
                                  NUM_THREADS, KV_DTYPE, IS_BLOCK_SPARSE,      \
                                  PARTITION_SIZE>                              \
      <<<grid, block, shared_mem_size, stream>>>(                              \
          exp_sums_ptr, max_logits_ptr, tmp_out_ptr, query_ptr, key_cache_ptr, \
          value_cache_ptr, num_kv_heads, scale, block_tables_ptr,              \
          seq_lens_ptr, max_num_blocks_per_seq, alibi_slopes_ptr, q_stride,    \
          kv_block_stride, kv_head_stride, k_scale_ptr, v_scale_ptr, tp_rank,  \
          blocksparse_local_blocks, blocksparse_vert_stride,                   \
          blocksparse_block_size, blocksparse_head_sliding_step);              \
  vllm::paged_attention_v2_reduce_kernel<T, HEAD_SIZE, NUM_THREADS,            \
                                         PARTITION_SIZE>                       \
      <<<reduce_grid, block, reduce_shared_mem_size, stream>>>(                \
          out_ptr, exp_sums_ptr, max_logits_ptr, tmp_out_ptr, seq_lens_ptr,    \
          max_num_partitions);
```

---

## 8.5 简易示意

把整个流程画在一起：

```
seq_idx=0, head_idx=0
seq_len = 1500, KV BLOCK_SIZE = 16, PARTITION_SIZE = 512  →  num_partitions = 3

   ┌─────────────────── partition 0 (token 0..511) ────────────────────────────┐
   │ paged_attention_v2_kernel 的 1 个 CUDA 线程块 (gridZ=0):                   │
   │   - 跑 v1 那套对 32 个 KV block 做 attention (用了 partial softmax)        │
   │   - 写 tmp_out[0,0,0,:], exp_sums[0,0,0], max_logits[0,0,0]                │
   └────────────────────────────────────────────────────────────────────────────┘
   ┌─────────────────── partition 1 (token 512..1023) ─────────────────────────┐
   │ paged_attention_v2_kernel 的 1 个 CUDA 线程块 (gridZ=1): 同上              │
   │   写 tmp_out[0,0,1,:], exp_sums[0,0,1], max_logits[0,0,1]                  │
   └────────────────────────────────────────────────────────────────────────────┘
   ┌─────────────────── partition 2 (token 1024..1499) ────────────────────────┐
   │ paged_attention_v2_kernel 的 1 个 CUDA 线程块 (gridZ=2):                   │
   │   只算 (1500-1024)/16 = 29.75 → 30 个 KV block                            │
   │   写 tmp_out[0,0,2,:], exp_sums[0,0,2], max_logits[0,0,2]                  │
   └────────────────────────────────────────────────────────────────────────────┘

                        ▼  (paged_attention_v2_kernel 全部完成)

   ┌──────────── paged_attention_v2_reduce_kernel for (seq=0, head=0) ──────────┐
   │ 1) 取 max_logits[0..2] 找全局 max                                          │
   │ 2) rescale exp_sums[0..2] -> 算 global_exp_sum                             │
   │ 3) 对 head_size 每个元素：                                                 │
   │    out[0,0,h] = sum_p tmp_out[0,0,p,h] * exp_sums[p] / global_sum          │
   └────────────────────────────────────────────────────────────────────────────┘
```

这就是 `paged_attention_v2_kernel` + `paged_attention_v2_reduce_kernel` 的完整流程。

---

## 8.6 vLLM 如何选择 `paged_attention_v1_kernel` 还是 `paged_attention_v2_kernel`？

历史代码里有一个简单启发式："如果 `max_seq_len > 8192` 且每个 sequence 平均超过 PARTITION_SIZE 个 token 用 `paged_attention_v2_kernel`，否则 `paged_attention_v1_kernel`"——但实际默认已经倾向于 v2，因为它在大多数情况下性能更稳定。

更现代的 vLLM v1 引擎里，`paged_attention_v1_kernel` / `paged_attention_v2_kernel` 主要是给 **AMD ROCm + 非 flash backend** 用的，主路径走 FlashAttention（参见第 3 章末尾）。

如果你想看哪些 backend 调到这两个 CUDA kernel，可以在源码里搜：

```bash
rg "ops\.paged_attention_v1\(|ops\.paged_attention_v2\("
```

---

## 8.7 小结

- `paged_attention_v2_kernel` + `paged_attention_v2_reduce_kernel` = 把序列方向"分页"，每个 partition 独立做 softmax，再用 max-trick 全局归约；
- 数学上等价于 FlashAttention 的 online softmax；
- 两个 CUDA kernel 串行执行：`paged_attention_v2_kernel` 填 `tmp_out / exp_sums / max_logits`，`paged_attention_v2_reduce_kernel` 做归约；
- shared memory 占用与 `PARTITION_SIZE` 成正比而非 seq_len，长序列友好；
- 把"序列"也变成可并行维度，吃满 SM。

到这一章为止，**vLLM PagedAttention 的全部核心数据结构和 CUDA / Triton kernel 已经讲完**。最后一章我们做一个端到端的回顾。
