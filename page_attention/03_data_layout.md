# 第 3 章：KV cache 在显存里的张量布局

> 这一章解决一个非常具体的问题："**为什么 `key_cache` 的 shape 是
> `[num_blocks, num_heads, head_size / x, block_size, x]` 这种鬼东西？**"

## 3.1 先看官方的注释（来自 CUDA 源码）

打开 `csrc/attention/paged_attention_v1.cu` 看函数签名：

```164:171:vllm/csrc/attention/paged_attention_v1.cu
    torch::Tensor& query,  // [num_seqs, num_heads, head_size]
    torch::Tensor&
        key_cache,  // [num_blocks, num_heads, head_size/x, block_size, x]
    torch::Tensor&
        value_cache,       // [num_blocks, num_heads, head_size, block_size]
    int64_t num_kv_heads,  // [num_heads]
    double scale,
    torch::Tensor& block_tables,  // [num_seqs, max_num_blocks_per_seq]
```

注意：

- **`key_cache.shape = [num_blocks, num_heads, head_size/x, block_size, x]`** —— 多了个 `head_size/x` 和 `x` 的拆分；
- **`value_cache.shape = [num_blocks, num_heads, head_size, block_size]`** —— 标准的 `head_size × block_size` 矩阵；
- 两个 cache 的最外层都是 `num_blocks`，第二层都是 `num_heads`（即 `num_kv_heads`）。

下面逐项解释。

---

## 3.2 最外两维：`[num_blocks, num_heads, ...]`

- `num_blocks` 是引擎启动时一次性算出来的、**显存里能装下的 KV block 总数**。这就是上一章说的"物理 block 池"的实体。
- `num_heads` 这里指 `num_kv_heads`（GQA / MQA 场景下 KV head 数会少于 query head 数）。

```
key_cache[block_id]              ← 取出第 block_id 块（一整个 KV block 的 K）
key_cache[block_id, kv_head_id]  ← 再选一个 KV head
```

为什么把 `num_blocks` 放最外维？因为 PagedAttention kernel 内层最频繁的操作就是 **"按 block_table 跳到某个物理 block 里读数"**，这一步等价于：

```c
ptr = key_cache + physical_block_number * kv_block_stride;
```

只要 `num_blocks` 是最外维，"换一个 block"就只是改一下 stride，访存模式最简单。

---

## 3.3 V cache 后两维：`[head_size, block_size]`

V cache 比较直观：在一个 `(block, head)` 内，它就是个 `head_size × block_size` 的二维数组。

为什么不是 `[block_size, head_size]`？答案在于 **softmax 之后这步乘法**：

```
output = softmax_logits @ V
   ^             ^
[block_size]   [block_size, head_size]
   ↓
[head_size]
```

也就是说，对于一个 block：你先得到 `block_size` 个 logits（softmax 系数），然后要让它和这个 block 里的 V 做加权平均。

GPU 上常见的做法是「沿 `head_size` 行方向并行，沿 `block_size` 列方向 reduce」。所以 V 用 `[head_size, block_size]` 摆放，**同一行（同一个 head_size 维度的元素）在内存里连续** —— 一个线程取一行，恰好可以做 16 字节的向量化 load。

源码中确实就是这么干的（`csrc/attention/attention_kernels.cuh` 第 391~397 行附近）：

```391:398:vllm/csrc/attention/attention_kernels.cuh
    const int physical_block_offset = (lane % NUM_V_VECS_PER_ROW) * V_VEC_SIZE;
    const int token_idx = block_idx * BLOCK_SIZE + physical_block_offset;
    L_vec logits_vec;
    from_float(logits_vec, *reinterpret_cast<Float_L_vec*>(logits + token_idx -
                                                           start_token_idx));

    const cache_t* v_ptr = v_cache + physical_block_number * kv_block_stride +
                           kv_head_idx * kv_head_stride;
```

这里 `lane`（warp 内的线程号 0..31）的偏移就是「沿 `block_size` 维度走」的，一个 warp 同时处理一个 V 行——天然 coalesced。

---

## 3.4 K cache 的"诡异"维度：`[head_size/x, block_size, x]`

> 这是整个 vLLM 实现里最让人皱眉的一处，但理解之后会发现非常巧妙。

`x` 的定义在 kernel 里：

```193:196:vllm/csrc/attention/attention_kernels.cuh
  // x == THREAD_GROUP_SIZE * VEC_SIZE
  // Each thread group fetches x elements from the key at a time.
  constexpr int x = 16 / sizeof(cache_t);
```

也就是 `x = 16 / sizeof(cache_t)`：

- fp16/bf16 → `x = 8`
- fp32 → `x = 4`
- fp8 → `x = 16`

**核心意图**：让一个 thread group 一次能读 16 字节（GPU 上的"全大宽度"向量 load 是 128-bit = 16 byte）。

### 这"x"为什么要拆出来作为最内维？

回忆 K 上的访问模式：

- 我们要计算 `qk = q · k`，其中 `q` 是 `head_size` 维向量；
- vLLM 让 **一个 thread group**（通常 `THREAD_GROUP_SIZE = WARP_SIZE / BLOCK_SIZE` 个线程）**协同处理一个 token 的 K 向量**；
- 每个线程要读自己负责的那一段 K（沿 `head_size` 切）。

如果 K 的最内维是 `[head_size]`，那同一个 token 在显存里就是 `head_size` 个连续元素。线程 0 读 `k[0:VEC_SIZE]`，线程 1 读 `k[VEC_SIZE:2*VEC_SIZE]`……每个线程一次 16 字节，看起来很美好。

但是，**别忘了 K 还要按 `block_size` 个 token 摆放**。两种摆法：

**摆法 A（朴素）**：`[head_size, block_size]`（和 V 一样）

```
k_cache[h, t]   ←  第 t 个 token 的第 h 维
```

如果一个 thread group 想读 token_0 的 K 的某一段（比如 `k[0:8]`），需要从 `k_cache[0,0], k_cache[1,0], ..., k_cache[7,0]` 跨 `block_size` 跳着读 —— 每读一个元素都跳过 `block_size * sizeof(T)` 字节。**严重不连续，cache miss 拉满。**

**摆法 B（vLLM 实际）**：`[head_size/x, block_size, x]`

把 `head_size` 切成 `head_size / x` 个"小块"，每个小块 `x` 个元素。然后摆放顺序是：先按"哪个小块"，再按"哪个 token"，最里面是"小块内的 x 个元素"。

```
k_cache[chunk_id, t, 0..x-1]   ←  token t 在第 chunk_id 块（也就是 head_size 维度的第 chunk_id*x 到 chunk_id*x+x-1 维）
```

这样：

- 一个 thread group 想要 token_t 的 `x` 个连续 K 元素：直接读 `k_cache[chunk_id, t, :]`，就是连续的 16 字节；
- 同一个 warp 处理一个 block 内的 `block_size` 个 token：相邻 lane 的访问差一个 `x` 大小的步长（在 `block_size` 维上跨）—— GPU 的 L1 cache 行大小是 128 字节，正好把整个 chunk 的所有 token 一次都拉进 cache，**完美 coalesced**。

> 一句话：**为了让"同一个 token 的连续 x 个 K 元素 + 同一个 block 内不同 token 的对应 chunk"在显存里都连续**，从而既能向量化 load 又能合并访存。

### 取地址的代码长这样

```266:285:vllm/csrc/attention/attention_kernels.cuh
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
          // Vector conversion from Quant_vec to K_vec.
          Quant_vec k_vec_quant = *reinterpret_cast<const Quant_vec*>(
              k_ptr + offset1 * BLOCK_SIZE * x + offset2);
          k_vecs[j] = fp8::scaled_convert<K_vec, Quant_vec, KV_DTYPE>(
              k_vec_quant, *k_scale);
        }
      }
```

- `k_ptr` 已经把"哪个 block / 哪个 KV head / 在 block 中第几个 token"算进去了（`physical_block_offset * x` 是因为最内维是 `x`）；
- 然后线程要取的是 `q` 中的某一段 `vec_idx`，对应到 K 上：
  - 这段在 `head_size` 中位于第 `offset1` 个 chunk（注意 `vec_idx * VEC_SIZE` 是它的全局列号）；
  - 在 chunk 内偏移 `offset2`；
- 最终 `k_ptr + offset1 * BLOCK_SIZE * x + offset2`，对应 `key_cache[block, head, offset1, t, offset2]`。

> **小总结**：
> - `head_size/x` × `x` 拆开是为了向量化访存 + coalesced；
> - 把 `block_size` 夹在中间，使得「同 chunk 不同 token」的元素相邻，让一个 warp 的线程合并访存。

---

## 3.5 V1 引擎里的"打包"形式：`kv_cache.shape = [2, num_blocks, ...]`

到这你可能注意到：上面分析的两个 cache 是分开的两个张量。但我们看 vLLM v1 的 forward 代码（`vllm/v1/attention/backends/flash_attn.py`）：

```692:694:vllm/vllm/v1/attention/backends/flash_attn.py
            kv_cache: shape =
                [2, num_blocks, block_size, num_kv_heads, head_size]
```

注意这里的 shape：

1. 最外层多了一个 `2`，对应 K/V 两个 cache 物理上拼成一个张量（`kv_cache[0]` 是 K，`kv_cache[1]` 是 V）。这只是工程上把两个 cache 一起申请、一起传递更方便，分开看就行：`key_cache, value_cache = kv_cache.unbind(0)`。
2. 后面是 **`[num_blocks, block_size, num_kv_heads, head_size]`**，这是 FlashAttention 风格的"NHD"布局，**没有那个 `head_size / x, x` 的奇怪拆分**。

为什么？因为这条路径用的是 `flash_attn` 内置 kernel（`flash_attn_varlen_func`），它内部自己有一套高度调优的访存方式，并不依赖 vLLM 那个 V1/V2 paged attention kernel。

vLLM 自带的那个 `paged_attention_v1/v2` kernel（被叫做 `PagedAttention.forward`）现在主要在两个场景用：

- AMD ROCm 平台（FlashAttention 兼容性差）；
- 一些特殊的 head_size、kv 数据类型组合。

主流 NVIDIA + 标准 head_size 配置下，vLLM 默认走 FlashAttention，KV cache 用上面的 NHD 布局。

但**核心思想完全相同**：

- 都是 `num_blocks` 在最外维；
- 都用 `block_table` 间接寻址；
- 都用 `slot_mapping` 写入。

下一章我们看 vLLM 是怎么管理这个 block pool 的。
