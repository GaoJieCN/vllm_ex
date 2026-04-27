# 第 6 章 附录 2：旧 5 维布局 vs FlashAttention NHD/HND 布局对比

## 这份附录在解决什么？

第 6 章 6.4 节我们一笔带过地介绍了 vLLM v1 主路径用的两种"FlashAttention 友好"的 KV cache 布局——**NHD** 和 **HND**——但留下了几个没展开的问题：

1. 为什么 vLLM 当年专门设计的"切 head_size + 五维"布局，到了 FlashAttention 这里就不用了？
2. NHD 和 HND 名字怎么来的、各自的内存排布长什么样？
3. 同样是写一个 token 的 KV，`reshape_and_cache_kernel`（旧）和 `reshape_and_cache_flash_kernel`（新）写入路径差在哪里？
4. 为什么 vLLM v1 默认选 NHD，HND 在什么场景下才会被启用？

附录 1 已经讲清楚一个总原则：**KV cache 的内存布局是为"读"优化的，读模式怎么变化、布局就怎么切**。本附录就是把这个原则套到 FlashAttention 这种新的读模式上，看新读模式如何反向决定了 NHD/HND 这两个新布局。

> 名词速查（详见 `名词解释.md`）：
> - **FlashAttention**：Tri Dao 等 2022 年提出的 attention 计算算法，核心思路是"把 Q/K/V 都切 tile（小块），在 SRAM（GPU 片上 shared memory）里做 online softmax 增量合并，避免把全长序列的 logits 写回 global memory"。它对 KV cache 的访问模式与 vLLM 旧的 `paged_attention_kernel` 完全不同。
> - **online softmax**：把一长段序列切成若干段，分段算 partial max + partial sum，最后用 max-trick 增量地合并起来得到全局 softmax。FlashAttention 的核心。
> - **SRAM**：GPU SM 内部的片上高速存储（在 vLLM 代码里也叫 shared memory），容量小（几十到上百 KB）但速度比 global memory 快约 100×。
> - **NHD / HND / BSND**：这是 FlashAttention 社区描述张量布局的速记。
>   - **N**：序列长度方向（`block_size`，一个 KV 页里的 token 数）；
>   - **H**：head 数（`num_kv_heads`）；
>   - **D**：head 维度（`head_size`）；
>   - **B**：批次方向（这里就是 `num_blocks`，物理 KV 页数）。
>   - 写法是"按内存外层 → 内层"列字母，最右边那个就是最内层连续维。比如 NHD 表示 `[num_blocks, N=block_size, H=num_kv_heads, D=head_size]`。
> - 其他术语（warp / lane / coalesced 访存 / `x` / `block_size` / KV block / CUDA 线程块）见附录 1 和 `名词解释.md`。

---

## 本附录导航

| 小节 | 一句话讲什么 |
|------|-------------|
| **A2.1** | 三种布局并排摆出来，看清楚每一维在哪里、最内层是什么 |
| **A2.2** | FlashAttention 是怎么读 KV 的（和 `paged_attention_kernel` 截然不同的访问模式） |
| **A2.3** | NHD 布局：让"整段 head_size + 多个 head"在内存里完全连续 |
| **A2.4** | HND 布局：每个 head 独立成块、头与头之间隔着一整页 |
| **A2.5** | 三种布局下 `reshape_and_cache_(flash_)kernel` 写入路径对比（带源码） |
| **A2.6** | 为什么 vLLM v1 主路径默认 NHD？什么时候会切到 HND？ |
| **A2.7** | 总结表 + 选择决策树 |

读完之后你应该能回答：

- [ ] 为什么 FlashAttention 不需要把 `head_size` 切成 `(head_size / x, x)` 两段？
- [ ] NHD 和 HND 的差别是什么？写入 kernel 为什么要为 HND 单开一条慢速路径？
- [ ] `head_stride == head_size` 这个判断（`reshape_and_cache_flash_kernel` 第 312 行）背后的语义是什么？
- [ ] 如果我在生产环境用 fp8 量化、每个 head 一个独立 scale，会落到哪种布局上？

---

## A2.1 三种布局并排摆出来

把三种布局的 shape 一行一个对齐放出来：

```text
┌───────────────────────────────────────────────────────────────────────────┐
│  布局 1：旧 5 维（paged_attention_v1/v2_kernel 用）                         │
├───────────────────────────────────────────────────────────────────────────┤
│  key_cache   = [num_blocks, num_kv_heads, head_size / x, block_size, x]   │
│  value_cache = [num_blocks, num_kv_heads, head_size, block_size]          │
│                                                                           │
│  最内层（K）：x   ← 同 token、同 h_block 内的相邻 x 个 head_size 分量      │
│  最内层（V）：block_size   ← 同 head_size 行、相邻 block_size 个 token     │
└───────────────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────────────┐
│  布局 2：NHD（vLLM v1 主路径默认）                                          │
├───────────────────────────────────────────────────────────────────────────┤
│  key_cache   = [num_blocks, block_size, num_kv_heads, head_size]          │
│  value_cache = [num_blocks, block_size, num_kv_heads, head_size]          │
│                                                                           │
│  最内层：head_size   ← 同 token、同 head 内整段 head_size 连续             │
│  外层 block_size 在 num_kv_heads 之上，所以"同 token、不同 head"也紧挨着   │
└───────────────────────────────────────────────────────────────────────────┘

┌───────────────────────────────────────────────────────────────────────────┐
│  布局 3：HND（特殊场景才用）                                                │
├───────────────────────────────────────────────────────────────────────────┤
│  key_cache   = [num_blocks, num_kv_heads, block_size, head_size]          │
│  value_cache = [num_blocks, num_kv_heads, block_size, head_size]          │
│                                                                           │
│  最内层：head_size   ← 同 head、同 token 内整段 head_size 连续             │
│  外层 num_kv_heads 在 block_size 之上，所以"同 head 内 block_size 个 token │
│  对应的 head_size 整段"是一块连续的 (block_size × head_size) 大矩阵        │
└───────────────────────────────────────────────────────────────────────────┘
```

**第一眼对比**：

1. **NHD 和 HND 都没切 `head_size`**，没有那个看起来很反直觉的 `head_size / x` + `x` 拆分；
2. **NHD 和 HND 的 K 和 V 形状完全相同**（旧布局里 K 和 V 是两种不同 shape）；
3. **三种布局的最外层都是 `num_blocks`**（vLLM 分页机制要求，每个 KV 页是独立的内存块）；
4. NHD 和 HND 的差异只在中间两维 `(block_size, num_kv_heads)` 的顺序——NHD 把 `block_size` 放外面，HND 把 `num_kv_heads` 放外面。

为什么会出现这两种新布局？要看 FlashAttention 是怎么读 KV 的。

---

## A2.2 FlashAttention 是怎么读 KV 的？

把 `paged_attention_kernel` 的访问模式和 FlashAttention 的访问模式并排对比，差异立刻清楚：

### `paged_attention_kernel`（旧路径，附录 1 详细讲过）

```text
─── 一个 warp 同一时刻 ─────────────────────────────────────────
  访问目标 = 一个 KV block 内 16 个不同 token 的"同一 h_block 子段"
  也就是：一行"head_size 维上的相同 8 个分量"× 16 个 token 那块矩形

  内层循环把 head_size 切成 16 个小段，逐段读完一个 KV block 的 16 个 token
```

→ 这个模式要求 **"不同 token 的同一 h_block 子段"在内存里连续** → 旧布局的 `block_size` 紧挨着 `x` 就是为这个服务。

### FlashAttention（新路径）

FlashAttention 对一条序列的处理逻辑大致是：

1. 把 query 切成大小 `Br` 的 tile（典型 64~128 个 token）；
2. 把 K/V 也按 token 维度切成大小 `Bc` 的 tile（典型 64~128 个 token）；
3. 双重循环：外层 query tile 不动，内层遍历所有 K/V tile；
4. 每个内层循环中，**把一个 K tile 和 V tile 整体加载到 SRAM**，然后在 SRAM 里和当前 query tile 算 partial QK^T、做 online softmax 增量更新、累加到 partial output。

关键访问模式：

```text
─── 一个 thread block 一次 K/V tile load ───────────────────────────
  访问目标 = Bc 个相邻 token × num_kv_heads 个 head × head_size 维度的"整段"
  也就是：一整块 (Bc × num_kv_heads × head_size) 大矩阵作为一个 tile 读到 SRAM

  内层循环不是切 head_size，而是按 token 推进
```

把这两种模式画到一起：

```text
                     paged_attention_kernel                 FlashAttention
                     ───────────────────                    ───────────────
                     16 个 token × 8 个分量                  Bc 个 token × 整段 head_size
                     的"窄横条"                              的"宽矩形"
                       ┌────┬────┬────┬────┐                 ┌──────────────────────┐
                       │t0 0..7  │t1 0..7  │                 │ token 0  整段 head_size│
                       │t2 0..7  │t3 0..7  │                 │ token 1  整段 head_size│
                       │  ...           │                    │  ...                  │
                       │t14 0..7 │t15 0..7 │                 │ token 63 整段 head_size│
                       └────┴────┴────┴────┘                 └──────────────────────┘
                       在 head_size 维上来回 16 次             在 head_size 维上一次 load 完
```

差异的根本原因：

| 维度 | `paged_attention_kernel` | FlashAttention |
|------|-------------------------|----------------|
| 读 head_size 的颗粒 | 切 16 段，每段 8 个元素 | 一次性整段 128 个元素 |
| 内层循环遍历什么 | head_size 段 | token tile |
| logits 落点 | shared memory（fp32，长度 = seq_len） | SRAM 内 partial logits（一直不写出） |
| 序列被分多大段 | 一个 KV block (16 token) | 一个 K/V tile（64~128 token） |

→ FlashAttention 这种"整段 head_size + 大 tile token"的访问模式要求 **"同一 token、同一 head 的 head_size 整段"必须在内存里连续**，并且最好 **"相邻 token 的同一 head"也连续**——这样一次 tile load 就把一整块矩阵搬过来，coalesced 命中率最高。

切 head_size 那一套对它完全没用，反而是负担（多了一层下标计算）。

---

## A2.3 NHD 布局：整段 head_size + 多个 head 都连续

NHD 布局：

```text
key_cache.shape = [num_blocks, block_size, num_kv_heads, head_size]
                       │            │             │            │
                       │            │             │            └─ 最内层：整段 head_size 连续
                       │            │             └─ 同 token 内不同 head 紧挨着
                       │            └─ token 槽位
                       └─ 物理 KV 页
```

把一个 KV 页（`num_blocks` 中的一个）放大看，是一张这样的"切糕"：

```text
                    ↓ head_size 维度（最内层连续）

   slot=0   ┌── head 0 整段 head_size ──┐  ┌── head 1 整段 head_size ──┐  ...  ┌── head H-1 ──┐
   (t=0)    │  d=0  d=1  d=2  ...  d=127│  │  d=0  d=1  d=2  ...  d=127│       │              │
            └────────────────────────────┘  └────────────────────────────┘       └──────────────┘
            ◄── 一行 num_heads × head_size 个元素全部连续，例 8×128=1024 fp16=2KB ──►

   slot=1   ┌── head 0 ──┐ ┌── head 1 ──┐  ...
   (t=1)    │            │ │            │
            └────────────┘ └────────────┘

   ...

   slot=15  ┌── head 0 ──┐ ┌── head 1 ──┐  ...
   (t=15)   │            │ │            │
            └────────────┘ └────────────┘
```

物理地址沿着最内层走一格意味着什么？

```text
+0         : slot=0, head=0, d=0
+1         : slot=0, head=0, d=1                   ← 同 token、同 head 内下一个 head_size 分量
+head_size : slot=0, head=1, d=0                   ← 同 token、下一个 head（紧挨着）
+H × head_size : slot=1, head=0, d=0               ← 下一个 token，开头
+S × H × head_size : block+1, slot=0, head=0, d=0  ← 下一个 KV 页
```

**NHD 的妙处**：当 `head_stride == head_size`（也就是相邻 head 之间在内存里完全紧挨着、没有 padding 也没有跳跃）时，**整段 `num_heads × head_size` 都是物理连续的**。也就是说"一个 token 的全部 K（或 V）"在内存里是一段连续的字节，可以一条向量化指令打包搬走。这恰好对应 `reshape_and_cache_flash_kernel` 里这条判断：

```310:312:vllm/csrc/cache_kernels.cu
  // this is true for the NHD layout where `head_stride == head_size`
  const bool is_contiguous_heads = (head_stride == head_size);
```

`head_stride` 就是张量在 head 维度上的 stride（PyTorch 的 `tensor.stride(2)`）。当它等于 `head_size` 时，意味着 head 维度紧挨着 head_size 维度，没有空隙——这就是 NHD 的判别条件。

---

## A2.4 HND 布局：每个 head 独立成块

HND 布局：

```text
key_cache.shape = [num_blocks, num_kv_heads, block_size, head_size]
                       │            │             │            │
                       │            │             │            └─ 最内层：整段 head_size 连续
                       │            │             └─ token 槽位（每个 head 内独立）
                       │            └─ 第几个 KV head（提到了 token 之上）
                       └─ 物理 KV 页
```

把一个 KV 页放大看，是 `num_kv_heads` 个独立的 `(block_size × head_size)` 小矩阵堆叠：

```text
   head 0:    ┌── slot=0 head_size ──┐
              │ d=0 d=1 ... d=127     │
              ├── slot=1 head_size ──┤
              │ d=0 d=1 ... d=127     │
              │   ...                 │
              ├── slot=15 head_size ─┤
              │                       │
              └────────────────────────┘
              ◄── 这一整块连续 = block_size × head_size 个元素 = 16×128×2 = 4 KB ──►

   head 1:    ┌── slot=0 head_size ──┐
              │                       │
              │   ...                 │
              └────────────────────────┘
              ◄── 又一整块连续 4 KB ──►

   ...

   head H-1:  ┌──────── 最后一块 ────────┐
              └─────────────────────────┘
```

物理地址沿最内层走：

```text
+0                       : head=0, slot=0, d=0
+1                       : head=0, slot=0, d=1
+head_size               : head=0, slot=1, d=0       ← 同 head 下一个 token
+S × head_size           : head=1, slot=0, d=0       ← 跳过整个 head 0 的所有 token，到 head 1
+H × S × head_size       : block+1, head=0, slot=0   ← 下一个 KV 页
```

**HND vs NHD 的关键差别**：

| | NHD | HND |
|---|---|---|
| 一个 token 的不同 head 是否连续？ | **是**（紧挨着） | **否**（隔着 `block_size × head_size` 字节） |
| 同一 head 的不同 token 是否连续？ | 否（隔着 `num_kv_heads × head_size` 字节） | **是**（紧挨着）|
| 一次性能搬走的最大连续段 | 一个 token 的所有 head（`num_heads × head_size` 字节）| 一个 head 内所有 token（`block_size × head_size` 字节）|

→ NHD 适合"按 token 处理"的访问模式；HND 适合"按 head 处理"的访问模式（比如**每个 head 一个独立的 scale 系数**，那写每个 head 时各自查自己的 scale，head 之间不混到一起更方便）。

---

## A2.5 三种布局下写入路径对比

把 `reshape_and_cache_kernel`（旧 5 维）、`reshape_and_cache_flash_kernel` 的两条路径（NHD 快速路径 / HND 慢速路径）并排对照。

### 旧 5 维：每线程负责一个 (head, h_block) 的 16 字节小段

```234:248:vllm/csrc/cache_kernels.cu
  // 一次访存指令最多搬 16 字节：fp16 时一次搬 8 个，fp32 时一次搬 4 个
  constexpr int VEC_SIZE = (sizeof(scalar_t) == 2) ? 8 : 4;
  // fp8 量化时需要的缩放系数；非 fp8 路径下传 0 占位
  float k_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *k_scale;
  CopyWithScaleOp<cache_t, scalar_t, kv_dt> k_op{k_scale_val};
  float v_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *v_scale;
  CopyWithScaleOp<cache_t, scalar_t, kv_dt> v_op{v_scale_val};

  // 写 Key：把 x 个连续元素一次搬到目的地（目的地也是连续的 x 个，所以可以向量化）
  vectorize_with_alignment<VEC_SIZE>(key_src, key_dst, x, 0, 1, k_op);

  // 写 Value：源是 x 个连续元素，但目的地是"每相邻两个之间隔 block_size 个元素"，
  // 没法用向量化指令，老老实实循环搬
  const scalar_t* __restrict__ value_src = value + src_value_start;
  cache_t* __restrict__ value_dst = value_cache + tgt_value_start;
#pragma unroll
  for (int i = 0; i < x; i++) {
    v_op(value_dst[i * block_size], value_src[i]);
  }
```

特点：每个线程**搬 `x` 个元素**（16 字节）；K 一条向量化指令搞定，V 必须 for 循环跳着写。

### NHD 快速路径：整行 `num_heads × head_size` 一起搬

```316:328:vllm/csrc/cache_kernels.cu
  if (is_contiguous_heads && kv_scale_stride == 0) {
    // NHD 布局且 k/v_scales 是 [1] 形状（所有 head 共用一个 scale）
    // KV cache 形状: [num_blocks, block_size, num_heads, head_size]
    float k_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *k_scale;
    float v_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *v_scale;

    CopyWithScaleOp<cache_t, scalar_t, kv_dt> k_op{k_scale_val};
    CopyWithScaleOp<cache_t, scalar_t, kv_dt> v_op{v_scale_val};

    vectorize_with_alignment<VEC_SIZE>(key_src, key_dst, n_elems, threadIdx.x,
                                       blockDim.x, k_op);
    vectorize_with_alignment<VEC_SIZE>(value_src, value_dst, n_elems,
                                       threadIdx.x, blockDim.x, v_op);
  } else {
```

特点：**整个 CUDA 线程块的 `blockDim.x` 个线程协作搬 `n_elems = num_heads × head_size` 个元素**（也就是一个 token 的全部 K 或 V）。第 `i` 个线程从下标 `i` 起每次跳 `blockDim.x`。**K 和 V 都走相同的向量化路径，都是连续 16 字节段**——比旧布局的 V 写入快很多。

### HND 慢速路径：每个 warp 负责一个 head

```329:364:vllm/csrc/cache_kernels.cu
  } else {
    // HND 布局，或者 k/v_scales 是 [num_heads] 形状（每个 head 一个独立 scale）
    // HND 布局: heads 在内存里被 block_size 隔开，但每段 head_size 是连续的
    // KV cache 形状: [num_blocks, num_heads, block_size, head_size]
    const int lane = threadIdx.x & 31;     // warp 内 lane 编号 0..31
    const int warp_id = threadIdx.x >> 5;  // 该线程属于线程块内第几个 warp
    const int warps_per_block = blockDim.x >> 5;

    for (int head = warp_id; head < num_heads; head += warps_per_block) {
      const scalar_t* __restrict__ k_src_h = key_src + head * head_size;
      const scalar_t* __restrict__ v_src_h = value_src + head * head_size;

      // HND 下相邻 head 之间隔 head_stride 个元素（不等于 head_size，所以要单独乘）
      cache_t* __restrict__ k_dst_h =
          key_dst + static_cast<int64_t>(head) * head_stride;
      cache_t* __restrict__ v_dst_h =
          value_dst + static_cast<int64_t>(head) * head_stride;

      float k_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto)
                              ? 0.f
                              : k_scale[head * kv_scale_stride];
      float v_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto)
                              ? 0.f
                              : v_scale[head * kv_scale_stride];

      CopyWithScaleOp<cache_t, scalar_t, kv_dt> k_op{k_scale_val};
      CopyWithScaleOp<cache_t, scalar_t, kv_dt> v_op{v_scale_val};

      // 一个 warp 内 32 个线程协作搬这个 head 的 head_size 个元素
      vectorize_with_alignment<VEC_SIZE>(k_src_h, k_dst_h, head_size, lane, 32,
                                         k_op);

      vectorize_with_alignment<VEC_SIZE>(v_src_h, v_dst_h, head_size, lane, 32,
                                         v_op);
    }
  }
```

特点：**每个 warp 处理一个 head**。32 个 lane 协作搬这个 head 的 `head_size` 个连续元素；warp 之间不同 head 各自独立查自己的 `k_scale[head × kv_scale_stride]`。

> 为什么 HND 路径 + per-head scale 必须单开循环？因为每个 head 要乘以**不同的 scale 值**，必须在 head 维度上停下来取值；而 NHD 快速路径假设全局共享一个 scale，整行可以无脑搬不用管 head 边界。

把三条路径放到一张表里：

| 路径 | 触发条件 | 一个线程搬多少元素 | 一个 CUDA 线程块协作搬多少元素 | K/V 是否对称 |
|------|---------|------------------|-----------------------------|--------------|
| 旧 5 维 | 走 `paged_attention_kernel` 的旧 backend | `x` 个（16 字节） | `num_heads × (head_size / x) × x` | **否**：K 向量化、V 跳着写 |
| NHD 快路径 | `head_stride == head_size` 且全局 scale | 整段共用，每线程跳 `blockDim.x` | `num_heads × head_size` | **是**：完全对称 |
| HND 慢路径 | head 之间不连续，或 per-head scale | `head_size / 32` 个（每 warp 内）| `num_heads × head_size`（按 warp 分头处理）| **是** |

---

## A2.6 为什么 vLLM v1 主路径默认 NHD？

把 NHD 和 HND 两个候选放在一起比，NHD 的胜出原因有三个：

### 原因 1：写入快路径更宽广

`reshape_and_cache_flash_kernel` 的快路径触发条件 `is_contiguous_heads && kv_scale_stride == 0` 中：

- `is_contiguous_heads == (head_stride == head_size)` 几乎只有 NHD 能满足；
- `kv_scale_stride == 0` 对应"全局共享 scale"——这是 vLLM 默认配置（fp8 量化时也常用一个全局 scale）。

也就是说 vLLM 的**默认部署场景天然落在 NHD 快路径**上：写入 kernel 用一条路径处理整个 token、不区分 head、K 和 V 完全对称，cache 利用率最高、代码最简单。

### 原因 2：FlashAttention 内层循环天然吃 NHD

FlashAttention 内核（无论是 Tri Dao 的 cuda 实现还是 vLLM 内置的 triton 实现）在加载 K/V tile 时，最内层是按 `(token, head, d)` 三维顺序遍历——`d` 内层、`head` 中层、`token` 外层。NHD 正好把这三维按 `[block_size, num_heads, head_size]` 的顺序排，最内层 `head_size` 与 kernel 内层循环对齐，**一次 tile load 等价于内存里连续若干 KB 的 memcpy**。

HND 把 `num_kv_heads` 提到 `block_size` 之上，FlashAttention 内层循环跨 head 时要跳 `block_size × head_size` 字节，访存效率差一截。

### 原因 3：与上下游生态兼容

NHD 是 FlashAttention 社区的事实标准布局。直接用它意味着：

- 不需要在写入 / 读取时额外做一次 transpose；
- 与 `flash-attn` 库、xformers、torch.scaled_dot_product_attention 等都能直接互通；
- 调试 / 可视化 / 测试时形状直观（`[页, token, head, dim]`，跟逻辑模型一一对应）。

### HND 在什么时候才用？

主要两种场景：

1. **per-head fp8 量化**：每个 head 自己一个独立 scale，HND 把 head 提到外层，head 之间互不干扰，kernel 写 head 时只查自己那个 scale；
2. **AMD ROCm 的特定 backend**：某些 ROCm FlashAttention 实现历史上偏好 HND，vLLM 为兼容这些后端而保留 HND 选项。

---

## A2.7 总结表 + 选择决策树

### 三种布局总览

| 维度 | 旧 5 维 | NHD | HND |
|------|--------|-----|-----|
| K 形状 | `[B, H, D/x, S, x]` | `[B, S, H, D]` | `[B, H, S, D]` |
| V 形状 | `[B, H, D, S]` | `[B, S, H, D]` | `[B, H, S, D]` |
| 最内层连续 | `x`（16 字节） | `D = head_size` | `D = head_size` |
| 是否切 head_size | **是** | 否 | 否 |
| K 和 V 形状是否对称 | 否 | **是** | **是** |
| 一个 token 的全部 K 是否在一段连续内存里 | 否（被 `block_size × x` 隔开） | **是** | 否（被 `block_size × D` 隔开）|
| 一个 head 内全部 token 的 K 是否连续 | 否 | 否 | **是** |
| 主要服务的 attention kernel | `paged_attention_v1/v2_kernel` | FlashAttention | FlashAttention（特殊场景）|
| reshape 写入 kernel | `reshape_and_cache_kernel` | `reshape_and_cache_flash_kernel` 快路径 | `reshape_and_cache_flash_kernel` 慢路径 |
| 默认场景下推荐 | 已基本被 v1 主路径替换 | **默认推荐** | per-head scale / 特殊后端 |

### 选择决策树（vLLM v1 主路径自动选）

```text
                    使用 attention backend ?
                            │
         ┌──────────────────┼──────────────────┐
         ▼                  ▼                  ▼
   FlashAttention       paged_attention   其他（FlashInfer/MLA等）
   (默认主路径)          (旧 backend)      (各自约定)
         │                  │
         │                  └──→ 旧 5 维布局（必须切 head_size + x）
         │
         ▼
    head 之间是否需要独立 scale ?
         │
   ┌─────┴─────┐
   ▼           ▼
   否（默认）  是（per-head fp8）
   │           │
   ▼           ▼
   NHD布局     HND布局
   │           │
   ▼           ▼
   写入走快路径 写入走慢路径（一个 warp 一个 head）
```

### 一句话收尾

> **"读模式决定布局"这一原则**在 KV cache 上有两种解：旧 5 维布局服务于"按 head_size 切段、按 token 横扫"的 paged_attention kernel；NHD/HND 服务于"按 token tile 整段加载"的 FlashAttention。**vLLM 默认 NHD 是因为它把"写入快路径 + 读取快路径"同时打满**，附录 1 里那个看起来花哨的"切 head_size"已经成了历史遗产。

---

如果想再往下挖：

- **第 7 章** 详细讲了 `paged_attention_v1_kernel` 怎么消费旧 5 维布局；
- **`vllm/v1/attention/backends/flash_attn.py`** 是 vLLM v1 主路径调用 FlashAttention 的 Python 入口（FlashAttention 的 KV cache 形状参数从这里传入）；
- **FlashAttention 论文**（Dao et al., 2022, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"）讲清楚了 tile-based attention 的访存复杂度分析，对理解为什么 NHD 是最优布局有帮助。
