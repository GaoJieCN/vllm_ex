# 第 6 章 附录 1：为什么 KV cache 要切分 `head_size`，普通投影不需要？

## 这份附录在解决什么？

读完第 6 章很多人会冒出同一个疑问：

> 同样是存 Key 向量，**forward 算出来的 `key` 张量**形状是简简单单的 `[num_tokens, num_kv_heads, head_size]`，**`key_cache`** 却把 `head_size` 拆成 `(head_size / x, x)` 两段，中间还夹了一个 `block_size`，搞成五维。
>
> 这俩存的不就是同一坨数据吗？为什么一个不切、一个要切？

简短回答：**因为这两个张量的访问模式（access pattern）完全不一样。**

- 投影出来的 `key` 张量是"**写一次、立刻被 `reshape_and_cache_kernel` 读一次**"的中间产物，对它来说怎么排都行；
- `key_cache` 是"**写一次、未来每一步 decode 都要被反复读**"的长期数据。它必须为"读得快"做布局优化，**让 GPU 在算 attention 时一条向量化指令读到连续 16 字节、一个 warp 32 个线程一次访存命中（coalesced）**。

整份附录就是把上面这句话用图画清楚。涉及的源码全部来自 `csrc/attention/attention_kernels.cuh` 和 `csrc/cache_kernels.cu`，前面第 6、7 章已经详细讲过，本文档只截取关键行做对照。

> 名词速查（详见 `名词解释.md`）：
> - **head_size**：每个注意力头的向量维度，例如 LLaMA-7B 是 128。
> - **block_size**：vLLM 一个 KV 页能装多少个 token，默认 16。
> - **`x`**：vLLM 给 KV cache 内层定义的"向量化粒度"，`x = 16 / sizeof(KV cache 元素)`。fp16 时 `x = 8`、fp32 时 `x = 4`、fp8 时 `x = 16`。它的意义就是"凑齐 16 字节（一条访存指令的最大宽度）需要的元素个数"。
> - **coalesced 访存（合并访存）**：同一个 warp 的 32 个线程同时访问 global memory 时，如果 32 个地址恰好落在一个连续 128 字节段里，硬件用一次事务全读出来。这是 GPU 全局内存带宽利用率的关键。
> - **warp**：32 个连续线程组成的硬件调度单位。
> - **CUDA 线程块（thread block）** vs **KV block**：本文档严格区分，永远不写单字 "block"。

---

## 本附录导航

| 小节 | 一句话讲什么 |
|------|-------------|
| **A1.1** | 先把"投影张量"和"KV cache 张量"两种 shape 并排摆好，看清楚切在哪里 |
| **A1.2** | 关键洞察：内存布局服务于访问模式，写一次的张量随便摆，读 N 次的必须优化 |
| **A1.3** | KV cache 的 K 在 attention kernel 里被怎么读？（一张访问模式图） |
| **A1.4** | 切 head_size 后，为什么 32 个线程能 coalesced 命中？（对比"切" vs "不切"两张图） |
| **A1.5** | 那为什么 V cache 不切 head_size？（V 的读模式和 K 不一样） |
| **A1.6** | 那为什么 forward 算出来的投影张量也不切？（它只被读一次） |
| **A1.7** | 一张总结表收尾 |

---

## A1.1 先把两种张量并排摆出来

第 6 章 6.1 节开头列过这两种 shape，这里再合并一次：

```text
┌───────────────────────────────────────────────────────────────────┐
│  forward 算出来的"投影张量"（W_k / W_v 的输出，本层 attention 的临时产物）│
├───────────────────────────────────────────────────────────────────┤
│  key.shape   = [num_tokens, num_kv_heads, head_size]              │
│  value.shape = [num_tokens, num_kv_heads, head_size]              │
│                                                                   │
│  ─ 行优先：第 i 行就是第 i 个 token 的 K 或 V                        │
│  ─ head_size 整段连续，一个 head 的 D 个元素紧挨着排               │
└───────────────────────────────────────────────────────────────────┘

                                │
                                │ reshape_and_cache_kernel
                                ▼

┌───────────────────────────────────────────────────────────────────┐
│  KV cache（vLLM 的长期存储，整张 GPU 推理过程都活着）                  │
├───────────────────────────────────────────────────────────────────┤
│  key_cache.shape   = [num_blocks, num_kv_heads,                   │
│                       head_size / x,   ← head_size 被拆成两段     │
│                       block_size,      ← 中间夹一个 block_size   │
│                       x]               ← 最内层 x 个元素连续      │
│                                                                   │
│  value_cache.shape = [num_blocks, num_kv_heads,                   │
│                       head_size,       ← head_size 不拆          │
│                       block_size]      ← 最内层是 block_size      │
└───────────────────────────────────────────────────────────────────┘
```

**两个观察**：

1. `key_cache` 把 `head_size` 切成了 `(head_size / x, ..., x)`，中间夹了 `block_size`；
2. `value_cache` 没切 `head_size`，但把它和 `block_size` 互换了顺序（最内层是 `block_size` 而不是 `head_size`）。

为什么会有这两个看起来都很"反直觉"的选择？答案在下面四节。

---

## A1.2 关键洞察：内存布局服务于访问模式

GPU 上的 global memory（也就是显存里那块大 HBM）有两个核心约束，决定了一切布局设计：

1. **一条访存指令最大 128 bit = 16 字节**。如果一个线程一次只读 2 字节（一个 fp16），相比一次读 16 字节，吞吐量直接掉 8 倍。
2. **一个 warp 的 32 个线程**同时发出访存请求时，**只有 32 个地址落在连续 128 字节段里时**，硬件才能用一次 transaction（访存事务）全读出来，这就是 [coalesced 访存](../%E5%90%8D%E8%AF%8D%E8%A7%A3%E9%87%8A.md#coalesced-%E8%AE%BF%E5%AD%98%E5%90%88%E5%B9%B6%E8%AE%BF%E5%AD%98)。否则要拆成多次访存，吞吐量再掉几倍。

所以 GPU 上"内存布局好不好"完全取决于："**程序运行时的访问模式有多大概率落在连续地址段上**"。

具体到 vLLM：

```text
                 张量              | 访问次数             | 布局策略
─────────────────────────────────────────────────────────────────────
forward 投影出的 key / value      | 写 1 次 + 读 1 次       | 行优先即可，怎么摆都没差
key_cache（被 attention kernel 读）| 写 1 次 + 读 N 次       | 必须为"读"做极致优化
value_cache（被 attention kernel 读）| 写 1 次 + 读 N 次       | 必须为"读"做极致优化
```

> 为什么 KV cache 是"写 1 次 + 读 N 次"？
>
> Decode 阶段每生成一个新 token 都要做一次完整 attention，要把当前 Q 和**整个历史序列的 K、V** 做点积/加权求和。所以一条 KV 向量写进去之后，后续每一步生成都会被读一次，N 等于这条序列后续生成的 token 数（往往是几百到几万）。**优化读、不优化写**，是 vLLM 设计 KV cache 布局的根本指针。

下面三节就一一展开"读"的访问模式，看为什么这种模式下要把 head_size 切开。

---

## A1.3 KV cache 中的 K 是怎么被读的？

主角是上一章讲过的 `paged_attention_kernel` 模板（`csrc/attention/attention_kernels.cuh`）。这里只截两段最关键的代码：

```260:285:vllm/csrc/attention/attention_kernels.cuh
    // 加载一个 key 到寄存器。
    // 同一 thread group 内不同 CUDA 线程持有 key 的不同段。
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
        const int offset1 = (vec_idx * VEC_SIZE) / x;       // 在哪个 chunk
        const int offset2 = (vec_idx * VEC_SIZE) % x;       // chunk 内偏移

        if constexpr (KV_DTYPE == Fp8KVCacheDataType::kAuto) {
          k_vecs[j] = *reinterpret_cast<const K_vec*>(
              k_ptr + offset1 * BLOCK_SIZE * x + offset2);
        } else {
          ...                                               // fp8 量化分支
        }
      }
```

不需要看懂每一行，只需要知道**这个循环在干什么**：

> 一个 warp（32 个 CUDA 线程）协作处理一个 KV block 内 16 个 token 的 K 向量；warp 内 16 个 thread group（每组 2 线程）各自负责其中一个 token，每个 thread group 把那个 token 的 `head_size = 128` 维 K 向量按 `x = 8` 切成多个段读进寄存器，准备和 query 做点积。

把这段代码翻译成"一个 warp 同时刻在干嘛"的访问模式图：

```text
─── 时刻 t（warp 32 个 lane 同时发一条 load 指令）─────────────────────────────

  KV block 17 内的 16 个 token 槽位，先看其中第一个小段（h_block = 0，元素 0..7）：

   token_0 的元素 0..7      ← thread group 0（lane 0、1）协作读这 8 个 fp16 = 16 byte
   token_1 的元素 0..7      ← thread group 1（lane 2、3）协作读
   token_2 的元素 0..7      ← thread group 2（lane 4、5）协作读
   ...
   token_15 的元素 0..7     ← thread group 15（lane 30、31）协作读

   ─────────────────────────────────────────
   合起来 = 32 个 lane 同时访问的地址段
       = 16 个 token × 8 个 fp16 = 16 × 16 = 256 byte

─── 时刻 t+1：warp 内的 16 个 thread group 接着读"同一个 KV block、所有 16 个 token、第 1 个小段（h_block=1，元素 8..15）"……依次类推 ───
```

**关键观察**：同一时刻 32 个 lane 访问的地址全部是 **"不同 token、相同 h_block 内的同一组 8 字节连续元素"**。要让这 32 个地址在物理内存里也是连续的（256 字节连续），就必须满足：

> **"同一个 h_block、不同 token"在内存里紧挨着摆，先变化的是 token 维。**

下一节看 KV cache 的 5 维布局是怎么做到这一点的。

---

## A1.4 切 head_size 后，"同一 h_block、不同 token"在内存里就连续了

### 假设没切 head_size（最朴素的布局）

如果 `key_cache` 直接照抄投影张量的形状，做成 4 维：

```text
key_cache_naive.shape = [num_blocks, num_kv_heads, block_size, head_size]
                                                      │            │
                                                      │            └─ 最内层
                                                      └─ token 槽位
```

那么物理地址沿着最内层走是这样的：

```
        slot 0 (token 0)        slot 1 (token 1)        ...    slot 15 (token 15)
       ┌─────────────────┐    ┌─────────────────┐           ┌─────────────────┐
addr → │ 元素 0..127 (×2) │ →  │ 元素 0..127     │  →   ... →│ 元素 0..127     │
       └─────────────────┘    └─────────────────┘           └─────────────────┘
       占 256 byte             占 256 byte                    占 256 byte
```

这种摆法下，"**同一个 h_block (元素 0..7)、不同 token**"的 32 个地址是怎样的？

```text
token_0  的 元素 0..7  ─→ 地址 base + 0
token_1  的 元素 0..7  ─→ 地址 base + 256       (跨过 token_0 整个 head_size = 128 fp16 = 256 byte)
token_2  的 元素 0..7  ─→ 地址 base + 512
...
token_15 的 元素 0..7  ─→ 地址 base + 256 × 15 = base + 3840
```

**32 个 lane 同时访问的地址跨越 4 KB**，远超过 GPU 一次 transaction 能处理的 128 byte —— **完全不 coalesced**，硬件被迫拆成 32 次独立访存，吞吐量惨不忍睹。

### 切 head_size 后的布局（vLLM 的实际方案）

把 `head_size = 128` 拆成 `head_size / x = 16` 个长度为 `x = 8` 的小段，把 `block_size = 16` 维**插到中间**：

```text
key_cache.shape = [num_blocks, num_kv_heads, head_size / x = 16, block_size = 16, x = 8]
                                                    │                  │             │
                                                    │                  │             └─ 最内层 x 个 fp16
                                                    │                  └─ token 槽位（先变化）
                                                    └─ h_block（最后变化）
```

物理地址沿着最内层走：

```
        h_block=0:                                                    h_block=1:
        slot 0 (token 0)   slot 1 (token 1)   ...    slot 15 (t15)    slot 0 (token 0)   slot 1 (token 1) ...
       ┌────────────────┐ ┌────────────────┐         ┌────────────────┐ ┌────────────────┐ ┌─
addr → │ 元素 0..7 (×2) │→│ 元素 0..7 (×2) │→  ... → │ 元素 0..7 (×2) │→│ 元素 8..15(×2) │→│
       └────────────────┘ └────────────────┘         └────────────────┘ └────────────────┘ └─
       16 byte             16 byte                    16 byte             16 byte
       ◄────────── 256 byte，对应 16 个 token 的 元素 0..7 ──────────►
       ◄──────────── 32 个 lane 一次 transaction 读完 ────────────►
```

现在**"同一 h_block、不同 token"的 32 个地址恰好连续 256 byte**——

```text
token_0  的 元素 0..7  ─→ 地址 base + 0
token_1  的 元素 0..7  ─→ 地址 base + 16
token_2  的 元素 0..7  ─→ 地址 base + 32
...
token_15 的 元素 0..7  ─→ 地址 base + 240
─────────────────────────────────────────
连续 256 byte，warp 一次 transaction 全部命中
```

跨过这 256 byte，地址走到下一个 h_block（元素 8..15）的 16 个 token——刚好是 warp 下一次循环要读的内容。这个布局**完美匹配 A1.3 节描述的访问模式**。

### 一句话总结切 head_size 的目的

> **把 `head_size` 切成 `(head_size / x, x)` 两段、并把 `block_size` 插在中间，是为了让"warp 内 16 个 thread group 同时读一个 h_block 内 16 个不同 token 的同一段 8 个元素"这件事在物理内存上落到 256 byte 连续地址段，从而 coalesced 命中。**

如果不切，token 之间隔着整个 `head_size = 256 byte`，warp 同时访问的地址跨度就到 4 KB，访存效率惨。

---

## A1.5 那为什么 V cache 不切 `head_size`？

因为读 V 的访问模式和读 K 完全不一样。看第 7 章 7.7 节讲的 Phase 5 那段循环：

```391:403:vllm/csrc/attention/attention_kernels.cuh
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
        ...
```

读 V 的访问模式可以一图概括：

```text
─── 时刻 t（warp 32 个 lane 同时发一条 load 指令）─────────────────────────────

   把 value_cache 的同一 KV head 看成一张 head_size × block_size 的矩阵
   （head_size = 128 行，block_size = 16 列）：

                     列 = block_size 内 16 个 token 槽位
                     ◄────────────────────────────────►
                     col 0..7              col 8..15
                  ┌───────────────────┬───────────────────┐
   row 0          │ lane 0 一次取 8 个 │ lane 1 一次取 8 个 │  ← 处理 head_size 行 0
   = head_size    ├───────────────────┼───────────────────┤
   维度第 0 行    │ lane 2 一次取 8 个 │ lane 3 一次取 8 个 │  ← 处理 head_size 行 1
                  ├───────────────────┼───────────────────┤
                  │ ...                │ ...                │
                  ├───────────────────┼───────────────────┤
   row 15         │ lane 30 一次取 8   │ lane 31 一次取 8   │  ← 处理 head_size 行 15
                  └───────────────────┴───────────────────┘
                     ▲
                     │
                     一个 lane 同一次访问的是
                     "同一 head_size 行、相邻 8 个 token 的 V 元素"
```

也就是说**读 V 的核心模式是**：

> "**同一个 head_size 维度的某一行、跨多个相邻 token**" 这 8 个元素要在内存里连续 16 byte。

要满足这个模式，只需要让 `block_size`（token 槽位）**作为最内层维度**就够了——

```text
value_cache.shape = [num_blocks, num_kv_heads, head_size, block_size]
                                                  ↑          ↑
                                                  外层       最内层（token 槽位连续）

物理地址沿最内层走：
   head_idx=0, row=0, slot=0, 1, 2, ..., 15      ← lane 0 一次读 slot 0..7
   head_idx=0, row=1, slot=0, 1, 2, ..., 15      ← lane 2 一次读 slot 0..7
   ...
```

每次 lane 取 8 个相邻 slot 的 V 元素 = 16 byte 连续，向量化访存满足；不同 lane 处理不同 head_size 行，**行与行之间是否连续不重要**（反正不同 lane 已经发出独立的访存请求）。

所以 `value_cache` **不需要再切 head_size**，让 `block_size` 在最内层就够了。本质上和 `key_cache` 是同一个原则在两种不同访问模式下的两种解：

| 张量 | 读模式 | 内存布局解 |
|------|------|-----------|
| `key_cache` | 同一 h_block 子段 × 多个 token 一起读 | 把 head_size 切，block_size 紧挨着 x，让"不同 token 的同一 h_block"连续 |
| `value_cache` | 同一 head_size 行 × 多个 token 一起读 | head_size 不切，block_size 当最内层，让"同一行的相邻 token"连续 |

---

## A1.6 那为什么投影张量也不切？

回到最开始的问题：forward 算出来的

```text
key.shape = [num_tokens, num_kv_heads, head_size]
```

为什么连同样的 `block_size` 也没有，head_size 也不切？

因为这个张量的访问模式只有**两步**：

1. **写**（`X @ W_k = K`，矩阵乘的输出）：行优先按 token 写，最后一维（head_size）天然连续；
2. **读 1 次**（`reshape_and_cache_kernel` 把它拆到 KV cache 里）：每个 CUDA 线程块负责一个 token，每个线程负责"该 token 的一个 head 的一个 x 段"，从源张量上看就是一个 token 内连续的 8 个 fp16。

看 `reshape_and_cache_kernel` 怎么读这个张量：

```210:213:vllm/csrc/cache_kernels.cu
  // 算源指针：在原始 [num_tokens, num_kv_heads, head_size] 里定位
  // 第 token_idx 个 token、第 head_idx 个 head、第 h_block * x 起的连续 x 个元素
  const scalar_t* __restrict__ key_src =
      key + token_idx * key_stride + head_idx * head_size + h_block * x;
```

每个线程读的就是"第 `token_idx` 个 token、第 `head_idx` 个 head、`h_block * x` 起的连续 x 个元素"。一个 CUDA 线程块内的 128 个线程同时读 → 同一个 token 内的不同 (head_idx, h_block) 段 → 这些地址在 `[num_tokens, num_kv_heads, head_size]` 这种行优先布局下也是连续的。

**没有"未来还会被反复读"的问题**，所以根本不用为长期访问优化。最简单的行优先布局对这个张量来说就是最优的。

> 类比：投影张量像是"刚出锅的饭"，做好就要立刻吃掉（写到 KV cache）；KV cache 像是"冰箱里冷冻的食物"，要保存几小时甚至几天，每次取用都希望取得快，所以要按取用频率和方式仔细分门别类摆放。

---

## A1.7 一张表收尾

| 张量 | 形状 | 用途 | 读次数 | 关键访问模式 | 是否切 head_size | 最内层是什么 |
|------|------|------|-------|------------|-----------------|-------------|
| 投影 `key` / `value` | `[num_tokens, num_kv_heads, head_size]` | forward 输出 → 立即写 KV cache | **1 次** | 一个线程读 1 个 token 的 1 个 head 的 1 个 x 段 | 不切 | `head_size` |
| `key_cache` | `[num_blocks, num_kv_heads, head_size/x, block_size, x]` | decode 阶段反复读，参与 Q·K^T | **N 次** | 1 个 warp 同时读 16 个 token 的同一 h_block 子段 | **切**（拆成 `head_size/x` 和 `x`，中间夹 `block_size`）| `x` |
| `value_cache` | `[num_blocks, num_kv_heads, head_size, block_size]` | decode 阶段反复读，参与 softmax · V | **N 次** | 1 个 lane 同时读相邻 8 个 token 的同一 head_size 行 | 不切 | `block_size` |

一句话总览：

> **vLLM 的 KV cache 布局是"为读优化"的极致结果**——读模式怎样要求内存连续，张量形状就怎么切；而投影张量只被读 1 次，行优先就是最优的，没必要再做花哨的拆分。

读完本附录之后再回头看第 6 章 6.3 节 Step 4-6 的指针计算，应该会清晰很多：那一堆 `block_idx * num_heads * h_block_count * block_size * x + ...` 的偏移本质上就是把这套五维布局展平成一维内存地址。

下一份附录（如果需要）可以详细比较 vLLM v1 主路径的 FlashAttention NHD/HND 布局和这套旧布局的差异——它们采用了完全不同的"读优化"策略（FlashAttention 在 token 维度上做 tile，对 head_size 维度的连续性要求不同），但同样遵循"读模式决定布局"这一原则。
