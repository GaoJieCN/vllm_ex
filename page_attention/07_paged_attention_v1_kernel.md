# 第 7 章：PagedAttention v1 Kernel —— 行级解析

> 本章硬核含量最高。我们把 `csrc/attention/attention_kernels.cuh` 里那个 ~500 行的 `paged_attention_kernel` 模板从头到尾讲清楚（v1 版，也就是不带 partition 的那条路径）。
>
> 为了不被代码淹没，**先建立心智模型，再看代码**。
>
> 术语提醒：本章会高频出现 **CUDA 线程块（thread block）** 和 **KV block** 这两种"block"。下文 GPU 编程概念统一写"CUDA 线程块"或"thread block"，vLLM 存储页统一写"KV block"，单字"block"不出现。

## 7.1 心智模型：一个 CUDA 线程块（thread block）干嘛

`paged_attention_v1_kernel` 的 grid 配置：

```86:87:vllm/csrc/attention/paged_attention_v1.cu
  dim3 grid(num_heads, num_seqs, 1);
  dim3 block(NUM_THREADS);
```

- **x 维 `num_heads`**：每个 head 互相独立；
- **y 维 `num_seqs`**：每条序列互相独立（这里 num_seqs 是这一步要做 attention 的"子序列"个数，decode 时 = batch 中 decode 的请求数）；
- **z 维 = 1**（`paged_attention_v2_kernel` 才大于 1）；
- **每个 CUDA 线程块 NUM_THREADS = 128**（默认）→ 4 个 warp。

所以每个 CUDA 线程块对应到任务上是：

> "**给定一个 `(seq, head)` 对，对该序列的所有 KV block 做一次完整的 attention：先算 logits（QK），再算 softmax，再算 output（softmax · V）。**"

这一坨工作要在一个 CUDA 线程块内完成，所以核心问题是 **如何让这 128 个 CUDA 线程协作处理一个序列的所有 KV block**。

线程组织如下（KV `BLOCK_SIZE=16`、`HEAD_SIZE=128` 为例；下表里的 `BLOCK_SIZE` 是 `paged_attention_v1_kernel` 的模板参数，等于 KV 页大小，**不是** 第 5 章 Triton kernel 里那个 1024 的 tile size）：

| 概念 | 大小（默认） | 含义 |
|------|------|------|
| `THREAD_GROUP_SIZE` | `max(WARP_SIZE / BLOCK_SIZE, 1) = 2` | 处理一个 token 的 K/Q 点积时一组协作的 CUDA 线程数 |
| `NUM_THREAD_GROUPS` | `NUM_THREADS / THREAD_GROUP_SIZE = 64` | 一个 CUDA 线程块里有多少个 thread group |
| `NUM_TOKENS_PER_THREAD_GROUP` | `ceil(BLOCK_SIZE / WARP_SIZE) = 1` | 一个 thread group 一次处理几个 token |
| `NUM_WARPS` | `NUM_THREADS / WARP_SIZE = 4` | 4 个 warp |
| `VEC_SIZE` | `max(16 / (THREAD_GROUP_SIZE * sizeof(T)), 1)` | 一个 CUDA 线程一次取多少个元素（fp16 + group=2 → 4） |
| `NUM_VECS_PER_THREAD` | `(HEAD_SIZE / THREAD_GROUP_SIZE) / VEC_SIZE` | 一个 CUDA 线程要拿几"组"vec 来覆盖整个 head_size |

**简单理解**：
- `Q` 向量长 `head_size`，被 `THREAD_GROUP_SIZE` 个 CUDA 线程平分；
- 每个 CUDA 线程拿 `NUM_VECS_PER_THREAD` 个 vec，每 vec `VEC_SIZE` 个元素；
- 同一个 thread group 一起 dot 出一个 token 的 `qk`；
- 一个 warp 包含多个 thread group，并行算多个 token 的 qk；
- 4 个 warp 在一个 CUDA 线程块内分摊整个序列的 KV block。

---

## 7.2 工作流程总览（伪代码）

```python
# 一个 CUDA 线程块，对应一个 (seq_idx, head_idx)
warp_idx, lane = ...
thread_group_idx, thread_group_offset = ...

# Phase 1: 每个 CUDA 线程把自己负责的 q 段加载到 shared memory 的 q_vecs
load q_vecs from q to shared mem

# Phase 2: 遍历这条序列的所有 KV block
qk_max = -INF
for kv_block_idx in range(num_seq_blocks):
    if kv_block_idx % NUM_WARPS != warp_idx:
        continue                      # warp 之间分配 KV block
    physical_kv_block_id = block_table[kv_block_idx]

    for token in tokens_in(KV block):    # thread group 协作
        load k_vecs from key_cache[physical_kv_block_id, ..., token, ...]
        qk = q . k * scale            # 点积，组内 reduce
        if thread_group_offset == 0:
            logits[token_idx] = qk    # 写到 shared memory
            update qk_max

# Phase 3: CUDA 线程块内 reduce 算出 qk_max
__syncthreads()
qk_max = block_reduce_max(qk_max)

# Phase 4: 算每个 logits 的 exp 与 exp_sum，再做 softmax
for token_idx in tokens:
    logits[token_idx] = exp(logits[token_idx] - qk_max)
exp_sum = block_reduce_sum(logits[*])
for token_idx in tokens:
    logits[token_idx] /= exp_sum

# Phase 5: 再次遍历 KV block，但这次取的是 V，做 sum(softmax * V)
accs[NUM_ROWS_PER_THREAD] = 0
for kv_block_idx in range(num_seq_blocks):
    if kv_block_idx % NUM_WARPS != warp_idx:
        continue
    physical_kv_block_id = block_table[kv_block_idx]
    load v_vec from value_cache[physical_kv_block_id, ..., token, ...]
    accs += logits_vec * v_vec       # warp 内 reduce 一部分

# Phase 6: 跨 warp reduce 把每个 head_size 维的累加值合并起来
out[head_size] = reduce_across_warps(accs)
write to global memory
```

带着这张图我们看代码就快得多。

---

## 7.3 Phase 1：把 query 拉进 shared memory

```168:184:vllm/csrc/attention/attention_kernels.cuh
  // Load the query to registers.
  // Each thread in a thread group has a different part of the query.
  // For example, if the thread group size is 4, then the first thread in
  // the group has 0, 4, 8, ... th vectors of the query, and the second thread
  // has 1, 5, 9, ... th vectors of the query, and so on. NOTE(woosuk): Because
  // q is split from a qkv tensor, it may not be contiguous.
  const scalar_t* q_ptr = q + seq_idx * q_stride + head_idx * HEAD_SIZE;
  __shared__ Q_vec q_vecs[THREAD_GROUP_SIZE][NUM_VECS_PER_THREAD];
#pragma unroll
  for (int i = thread_group_idx; i < NUM_VECS_PER_THREAD;
       i += NUM_THREAD_GROUPS) {
    const int vec_idx = thread_group_offset + i * THREAD_GROUP_SIZE;
    q_vecs[thread_group_offset][i] =
        *reinterpret_cast<const Q_vec*>(q_ptr + vec_idx * VEC_SIZE);
  }
  __syncthreads();
```

要点：
- `q_ptr` 直接定位到当前 `(seq_idx, head_idx)` 这一行 query；
- shared memory 里的 `q_vecs` 二维数组：`[THREAD_GROUP_SIZE][NUM_VECS_PER_THREAD]`，**每个线程负责的 vec 都按 `(thread_group_offset, vec_position)` 摆放**；
- 第二个循环条件是 `thread_group_idx < NUM_VECS_PER_THREAD`：所有 thread group 协作把 query 加载完毕（不同 group 加载不同位置，但同一 group 内每个线程都要把自己的那份拷一遍）。

为什么要这么 weird 的摆法？因为后面计算 `qk = Q . K` 时，**每个 thread group 拿同一组 K vec**，每个线程自己手里的 q 是「q 的第 (group_offset, vec_pos) 段」。这样 `K . Q` 自然变成 group 内每个线程 partial sum，再 warp 内 reduce。

---

## 7.4 Phase 2：算 logits = QK^T

```186:303:vllm/csrc/attention/attention_kernels.cuh
  // Memory planning.
  extern __shared__ char shared_mem[];
  // NOTE(woosuk): We use FP32 for the softmax logits for better accuracy.
  float* logits = reinterpret_cast<float*>(shared_mem);
  // Workspace for reduction.
  __shared__ float red_smem[2 * NUM_WARPS];

  // x == THREAD_GROUP_SIZE * VEC_SIZE
  // Each thread group fetches x elements from the key at a time.
  constexpr int x = 16 / sizeof(cache_t);
  float qk_max = -FLT_MAX;
  ...
  const int* block_table = block_tables + seq_idx * max_num_blocks_per_seq;
  ...

  for (int block_idx = start_block_idx + warp_idx; block_idx < end_block_idx;
       block_idx += NUM_WARPS) {
    ...
    const int64_t physical_block_number =
        static_cast<int64_t>(block_table[block_idx]);

    // Load a key to registers.
    // Each thread in a thread group has a different part of the key.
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
        const int offset1 = (vec_idx * VEC_SIZE) / x;
        const int offset2 = (vec_idx * VEC_SIZE) % x;

        if constexpr (KV_DTYPE == Fp8KVCacheDataType::kAuto) {
          k_vecs[j] = *reinterpret_cast<const K_vec*>(
              k_ptr + offset1 * BLOCK_SIZE * x + offset2);
        } else {
          ...
        }
      }

      // Compute dot product.
      // This includes a reduction across the threads in the same thread group.
      float qk = scale * Qk_dot<scalar_t, THREAD_GROUP_SIZE>::dot(
                             q_vecs[thread_group_offset], k_vecs);
      // Add the ALiBi bias if slopes are given.
      qk += (alibi_slope != 0) ? alibi_slope * (token_idx - seq_len + 1) : 0;

      if (thread_group_offset == 0) {
        // Store the partial reductions to shared memory.
        // NOTE(woosuk): It is required to zero out the masked logits.
        const bool mask = token_idx >= seq_len;
        logits[token_idx - start_token_idx] = mask ? 0.f : qk;
        // Update the max value.
        qk_max = mask ? qk_max : fmaxf(qk_max, qk);
      }
    }
  }
```

**逐项分析**（注意：下面源码里的 `block_idx` 都是 KV block 在序列里的逻辑编号；`BLOCK_SIZE` 都是 KV 页大小）：

1. **`logits` 在 shared memory**：长度等于 `padded_max_seq_len`（向上对齐到 KV `BLOCK_SIZE` 的倍数），每个 token 一个 fp32 值。这是软提示：`paged_attention_v1_kernel` 的"shared mem 装得下整个序列的 logits"是它仅适用于中等序列长度的根本原因。

2. **KV block 在 warp 间分配**：`for (block_idx = start_block_idx + warp_idx; ...; block_idx += NUM_WARPS)` —— 4 个 warp 各处理 `block_idx % 4 == warp_id` 的 KV block。这样**每个 warp 都在干活，没人闲着**。

3. **`physical_block_number = block_table[block_idx]`**：这就是**关键的"页表查询"**，把逻辑 KV block 编号翻译成物理 KV block 编号。

4. **`physical_block_offset = (thread_group_idx + i * WARP_SIZE) % BLOCK_SIZE`**（这里 `BLOCK_SIZE` 是 KV 页大小，例 16）：哪个 thread group 处理哪个 token？是按 `thread_group_idx` 平均分配。`NUM_TOKENS_PER_THREAD_GROUP=1` 时（默认）每个 group 处理一个 token。

5. **取 K vec 的指针计算**：见第 3 章。`offset1` 是 chunk index，`offset2` 是 chunk 内偏移。地址 = `k_cache[physical_block_number, kv_head_idx, offset1, physical_block_offset, offset2]`。这步因为 K cache 的特殊布局，所有 thread group 同时访存的位置是合并的（coalesced）。

6. **`Qk_dot`** 是个 helper，内部做：
   - 每个 CUDA 线程算 `q_vecs[thread_group_offset][j] · k_vecs[j]` 的 partial sum；
   - 然后用 `__shfl_xor_sync` 在 thread group 内 reduce（因为 group 是 warp 的子集，shfl 完美工作）；
   - 返回完整的 `q · k` 标量。

7. **`scale * qk`**：除以 `sqrt(head_size)`（在 host 上预先算好），实现 `qk / sqrt(d)`。

8. **ALiBi bias**：可选位置编码偏置。

9. **mask**：`token_idx >= seq_len` 时这个槽位是 padding 的（因为 KV cache 是按 KV block 对齐的，最后一个 KV block 可能只用了前几个槽位），写 0 防止后面 softmax 被污染。

10. **`thread_group_offset == 0` 才写**：因为只有 group 内 lane 0 收到了完整的点积结果。

---

## 7.5 Phase 3：求 qk_max（CUDA 线程块级 reduce）

```304:325:vllm/csrc/attention/attention_kernels.cuh
  // Perform reduction across the threads in the same warp to get the
  // max qk value for each "warp" (not across the thread block yet).
  // The 0-th thread of each thread group already has its max qk value.
#pragma unroll
  for (int mask = WARP_SIZE / 2; mask >= THREAD_GROUP_SIZE; mask /= 2) {
    qk_max = fmaxf(qk_max, VLLM_SHFL_XOR_SYNC(qk_max, mask));
  }
  if (lane == 0) {
    red_smem[warp_idx] = qk_max;
  }
  __syncthreads();

  // TODO(woosuk): Refactor this part.
  // Get the max qk value for the sequence.
  qk_max = lane < NUM_WARPS ? red_smem[lane] : -FLT_MAX;
#pragma unroll
  for (int mask = NUM_WARPS / 2; mask >= 1; mask /= 2) {
    qk_max = fmaxf(qk_max, VLLM_SHFL_XOR_SYNC(qk_max, mask));
  }
  // Broadcast the max qk value to all threads.
  qk_max = VLLM_SHFL_SYNC(qk_max, 0);
```

经典两阶段 reduce：

1. **warp 内**：从 `WARP_SIZE/2` 到 `THREAD_GROUP_SIZE` 步进做 `__shfl_xor`，因为 group 内已经在 Phase 2 reduce 过了，所以从 `THREAD_GROUP_SIZE` 之上开始才有意义；
2. **每个 warp 的 lane 0** 把结果写 `red_smem[warp_idx]`；
3. **`__syncthreads()`** 后把所有 warp 的结果让一个 warp 加载（lane 0..NUM_WARPS-1），warp 内再 reduce 一次；
4. **`__shfl_sync(0)` 广播给 CUDA 线程块内所有 CUDA 线程**。

最终所有 CUDA 线程都拿到了整个序列在该 head 上的 `qk_max`。

---

## 7.6 Phase 4：softmax 归一化

```327:341:vllm/csrc/attention/attention_kernels.cuh
  // Get the sum of the exp values.
  float exp_sum = 0.f;
  for (int i = thread_idx; i < num_tokens; i += NUM_THREADS) {
    float val = __expf(logits[i] - qk_max);
    logits[i] = val;
    exp_sum += val;
  }
  exp_sum = block_sum<NUM_WARPS>(&red_smem[NUM_WARPS], exp_sum);

  // Compute softmax.
  const float inv_sum = __fdividef(1.f, exp_sum + 1e-6f);
  for (int i = thread_idx; i < num_tokens; i += NUM_THREADS) {
    logits[i] *= inv_sum;
  }
  __syncthreads();
```

每个 CUDA 线程负责 `[thread_idx, thread_idx + NUM_THREADS, ...]` 的 stride 切片，串行做 `exp(logit - max)`、累加。然后 `block_sum` 做 CUDA 线程块级 reduce 得到 `exp_sum`。最后再 stride 一遍做 `logits[i] *= inv_sum`。

> 这里 `qk_max` 减法是 numerical stability 的标准做法：
> $\mathrm{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}} = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}$，其中 $m = \max_j x_j$，避免 `exp` 溢出。

---

## 7.7 Phase 5：算 output = softmax · V

```354:430:vllm/csrc/attention/attention_kernels.cuh
  // Each thread will fetch 16 bytes from the value cache at a time.
  constexpr int V_VEC_SIZE = MIN(16 / sizeof(scalar_t), BLOCK_SIZE);
  using V_vec = typename Vec<scalar_t, V_VEC_SIZE>::Type;
  using L_vec = typename Vec<scalar_t, V_VEC_SIZE>::Type;
  using V_quant_vec = typename Vec<cache_t, V_VEC_SIZE>::Type;
  using Float_L_vec = typename FloatVec<L_vec>::Type;

  constexpr int NUM_V_VECS_PER_ROW = BLOCK_SIZE / V_VEC_SIZE;
  constexpr int NUM_ROWS_PER_ITER = WARP_SIZE / NUM_V_VECS_PER_ROW;
  constexpr int NUM_ROWS_PER_THREAD =
      DIVIDE_ROUND_UP(HEAD_SIZE, NUM_ROWS_PER_ITER);

  // NOTE(woosuk): We use FP32 for the accumulator for better accuracy.
  float accs[NUM_ROWS_PER_THREAD];
#pragma unroll
  for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
    accs[i] = 0.f;
  }

  scalar_t zero_value;
  zero(zero_value);
  for (int block_idx = start_block_idx + warp_idx; block_idx < end_block_idx;
       block_idx += NUM_WARPS) {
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
          ...
        }
        if (block_idx == num_seq_blocks - 1) {
          // NOTE(woosuk): When v_vec contains the tokens that are out of the
          // context, we should explicitly zero out the values since they may
          // contain NaNs. ...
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

这段比较密集，要点（注意 `BLOCK_SIZE` / `block_size` 是 KV 页大小 = 16）：

- **`V_VEC_SIZE = min(16/sizeof(T), BLOCK_SIZE)`**：fp16 + KV `block_size=16` → V_VEC_SIZE=8。
- **`NUM_V_VECS_PER_ROW = BLOCK_SIZE / V_VEC_SIZE`**：一行（一个 head_size 维度）有 KV `block_size` 个元素，按 `V_VEC_SIZE` 切就是 `block_size / V_VEC_SIZE` 个 vec。例 = 16/8 = 2。
- **`NUM_ROWS_PER_ITER = WARP_SIZE / NUM_V_VECS_PER_ROW`**：warp 内 32 个 lane 怎么分？— 每 `NUM_V_VECS_PER_ROW` 个 lane 处理一行（不同列），剩下的 lane 处理别的行。例：32/2=16 → 32 个 lane 同时处理 16 个 head_size 行。
- **`NUM_ROWS_PER_THREAD = ceil(HEAD_SIZE / NUM_ROWS_PER_ITER)`**：head_size=128, NUM_ROWS_PER_ITER=16 → 每个 CUDA 线程要处理 8 行。

形象点：

```
     block_size=16 列
     ─────────────────►
head_size  ┌─ row 0 ─┐ ← lane 0&1 处理
=128 行    ├─ row 1 ─┤ ← lane 2&3 处理
           │ ...     │
           ├─ row 15─┤ ← lane 30&31
           ├─ row 16─┤ ← (下一轮 lane 0&1, 这是 NUM_ROWS_PER_THREAD 的第二行)
           │ ...     │
```

每次循环：

1. **取 `logits_vec`**：`logits[token_idx - start_token_idx]` 起 `V_VEC_SIZE` 个 softmax 值；
2. **取 `v_vec`**：`v_cache[physical_kv_block, kv_head, row_idx, physical_block_offset:+V_VEC_SIZE]`；
3. **`dot(logits_vec, v_vec)`**：把 `V_VEC_SIZE` 个 logits 与同一行的 V 元素相乘求和，累加到 `accs[i]`；
4. **last KV block 处理 mask**：因为最后一个 KV block 可能没填满，里面可能有 NaN/未初始化值，逐元素手动清零（参考 [#641](https://github.com/vllm-project/vllm/issues/641)）。

每个 CUDA 线程的 `accs[i]` 最终就是 **它负责的那一行 head_size 的 partial sum**（partial 是因为同一行被 NUM_V_VECS_PER_ROW 个 lane 分摊了 KV `block_size` 列）。

---

## 7.8 Phase 6：跨 lane 与跨 warp 的 reduce → 写出

### 6.1 warp 内 reduce（合并同一行不同列的 partial sum）

```431:441:vllm/csrc/attention/attention_kernels.cuh
  // Perform reduction within each warp.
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

`NUM_V_VECS_PER_ROW=2` 时只 reduce 1 步：相邻 lane 加起来。结果**同一行的 NUM_V_VECS_PER_ROW 个 lane 都拿到完整 partial sum**（但一行的"完整 sum"还得加上其他 warp 的贡献）。

### 6.2 跨 warp reduce（树形归并）

```446:476:vllm/csrc/attention/attention_kernels.cuh
  // Perform reduction across warps.
  float* out_smem = reinterpret_cast<float*>(shared_mem);
#pragma unroll
  for (int i = NUM_WARPS; i > 1; i /= 2) {
    int mid = i / 2;
    // Upper warps write to shared memory.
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

    // Lower warps update the output.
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

`NUM_WARPS=4` 的树形 reduce：

```
warp 0  warp 1  warp 2  warp 3
  ↑       ↑      ↓       ↓
  └───────┘      └───────┘
       第一轮：warp 2/3 写 smem，warp 0/1 把 smem 加到自己 accs
       
warp 0  warp 1
  ↑       ↓
  └───────┘
       第二轮：warp 1 写 smem，warp 0 把 smem 加到自己 accs
       
warp 0  ← 持有最终结果
```

注意 `lane % NUM_V_VECS_PER_ROW == 0`：每行只让一个 lane 写/读，避免重复（因为 warp 内 reduce 后同一行的多个 lane 都拿着相同值）。

### 6.3 写出结果

```478:490:vllm/csrc/attention/attention_kernels.cuh
  // Write the final output.
  if (warp_idx == 0) {
    scalar_t* out_ptr =
        out + seq_idx * num_heads * max_num_partitions * HEAD_SIZE +
        head_idx * max_num_partitions * HEAD_SIZE + partition_idx * HEAD_SIZE;
#pragma unroll
    for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
      const int row_idx = lane / NUM_V_VECS_PER_ROW + i * NUM_ROWS_PER_ITER;
      if (row_idx < HEAD_SIZE && lane % NUM_V_VECS_PER_ROW == 0) {
        from_float(*(out_ptr + row_idx), accs[i]);
      }
    }
  }
```

只让 warp 0 写出，把 fp32 的 `accs[i]` 转回原 dtype（`from_float`）。

在 `paged_attention_v1_kernel` 里 `partition_idx = 0`、`max_num_partitions = 1`，所以 `out_ptr` 偏移 = `seq * num_heads * head_size + head * head_size`，正是 `output[seq, head, :]`。

---

## 7.9 launcher 里几个值得注意的点

```77:90:vllm/csrc/attention/paged_attention_v1.cu
  const int NUM_WARPS = NUM_THREADS / WARP_SIZE;
  int padded_max_seq_len =
      DIVIDE_ROUND_UP(max_seq_len, BLOCK_SIZE) * BLOCK_SIZE;
  int logits_size = padded_max_seq_len * sizeof(float);
  int outputs_size = (NUM_WARPS / 2) * head_size * sizeof(float);
  // Python-side check in vllm.worker.worker._check_if_can_support_max_seq_len
  // Keep that in sync with the logic here!
  int shared_mem_size = std::max(logits_size, outputs_size);

  dim3 grid(num_heads, num_seqs, 1);
  dim3 block(NUM_THREADS);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(query));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
```

- **`shared_mem_size`** 取 `logits` 和"warp 间 reduce 用的 out_smem"两者的 max（它们复用同一段共享内存，靠 Phase 4 末尾的 `__syncthreads()` 切换）；
- 这段 shared mem 是 **dynamic shared memory**（用 `extern __shared__ char shared_mem[];` 声明，启动时 `<<<grid, block, shared_mem_size, stream>>>`）；
- 每个 H100/A100 SM 大概有 ~228KB shared memory，给一个 CUDA 线程块分太多会限制并发数。所以当 `max_seq_len` 大到一定程度 `logits_size` 装不下，就必须切换到 `paged_attention_v2_kernel`。

---

## 7.10 总结：`paged_attention_v1_kernel` 的优势与局限

✅ **优势**

- 一次 `paged_attention_v1_kernel` 调用就搞定整套 attention，启动开销小；
- 在 shared memory 里完整做 softmax，数值稳定，简单；
- KV `block_size=16` + `head_size=128` 这种主流配置非常好优化。

❌ **局限**

- **shared memory 大小线性正比于 seq_len**：`logits_size = seq_len * 4`，比如 32K seq → 128KB shared mem，**单 CUDA 线程块装不下**；
- **每个 (seq, head) 只用一个 CUDA 线程块**：当 batch 小、head 也少时，GPU 上的 SM 闲置严重；长序列又没法靠并行 partition 来吃满。

下一章来看 `paged_attention_v2_kernel` 是怎么用 partition + 在线归约解决这两个问题的。
