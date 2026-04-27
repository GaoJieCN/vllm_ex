# 第 7 章：vLLM 中的真实 Triton 算子源码导读

> **本章干什么**：经过前 6 章的训练，你已经能写出"教学级"的 Triton kernel 了。本章带你打开 vLLM 真实生产环境里的 Triton kernel 源码，把第 6 章的"教学版 FlashAttention"映射到工业级实现 `kernel_unified_attention`，并顺带过一下另外两个高频的 Triton 算子：`reshape_and_cache_kernel_flash`（写 KV Cache）和 `_rms_norm_kernel`（RMS 归一化）。
>
> **重点提示**：这一章的所有代码引用都附了**真实文件路径 + 行号区间**。强烈建议你打开 `vllm-main/` 目录下的对应文件对照阅读。
>
> 本章节内容：
>
> - 7.1：vLLM 是怎么把"Attention 后端"组织起来的（先看大图）。
> - 7.2：拆解 `kernel_unified_attention` —— vLLM 的工业级 FlashAttention。
> - 7.3：拆解 `reshape_and_cache_kernel_flash` —— 把新生成的 KV 写进 Cache。
> - 7.4：拆解 `_rms_norm_kernel` —— 一个完整且简洁的归一化 kernel 范例。
> - 7.5：本章学到的"工程套路"汇总。

---

## 7.1 vLLM 的 Attention 后端是怎么组织的

vLLM 的"后端"机制是这样的：每一种注意力实现（FlashAttention、Triton、FlashInfer、xformers……）都是一个独立的"后端类"，它们都实现同一组接口；推理引擎在启动时根据用户配置（环境变量 `VLLM_ATTENTION_BACKEND` 或者自动探测）挑一个用。

每个 Attention 后端都需要提供以下三个核心抽象：

| 类 | 职责 |
|---|---|
| `XxxAttentionBackend` | 后端"工厂"。提供 `get_impl_cls()`、`get_kv_cache_shape()` 等元信息 |
| `XxxAttentionImpl` | 真正的算子实现，提供 `forward(query, key, value, kv_cache, attn_metadata)` |
| `XxxAttentionMetadataBuilder` | 在每一步 forward 之前，从全局调度器拿到一些"这一步要算什么"的信息（block table、cu_seqlens 等），打包成一个 `XxxAttentionMetadata` 传给 `forward` |

后端是这样注册到 vLLM 的（位于 `vllm/v1/attention/backends/registry.py: 34–59`）：

```44:48:vllm-main/vllm/v1/attention/backends/registry.py
class AttentionBackendEnum(Enum, metaclass=_AttentionBackendEnumMeta):
    FLASH_ATTN = "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"
    FLASH_ATTN_DIFFKV = (
        "vllm.v1.attention.backends.flash_attn_diffkv.FlashAttentionDiffKVBackend"
    )
    TRITON_ATTN = "vllm.v1.attention.backends.triton_attn.TritonAttentionBackend"
```

也就是说：**当你设置环境变量 `VLLM_ATTENTION_BACKEND=TRITON_ATTN`，vLLM 在启动时就会按上面这个字符串路径去 import `TritonAttentionBackend` 这个类**。这就是 ref.txt 末尾那段 launch.json 配置的底层机制。

整个调用链如下：

```
用户 prompt
   │
   ▼
LLMEngine.step()
   │
   ▼
ModelExecutor.execute_model()
   │
   ▼
模型代码（比如 LlamaModel.forward）
   │   ──► 在每一层 Decoder Layer 里调用 `self.self_attn(...)`
   ▼
Attention 类 ── 它是个 nn.Module，里面持有一个 backend.impl
   │
   ▼
TritonAttentionImpl.forward(query, key, value, kv_cache, attn_metadata, output)
   │
   │  ① 处理 KV 量化（如果有）
   │  ② 调 unified_attention(...)
   ▼
unified_attention(...) ── Python wrapper
   │
   │  根据条件选择 2D 或 3D launch grid
   ▼
kernel_unified_attention[grid](...)  ── ★ 真正的 Triton kernel ★
```

`TritonAttentionImpl.forward` 的源码在 `vllm/v1/attention/backends/triton_attn.py: 506–643`。它的主体非常清爽：

```610:641:vllm-main/vllm/v1/attention/backends/triton_attn.py
        unified_attention(
            q=query[:num_actual_tokens],
            k=key_cache,
            v=value_cache,
            out=output[:num_actual_tokens],
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            seqused_k=seqused_k,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=self.scale,
            causal=True,
            ...
            block_table=block_table,
            ...
        )
```

也就是说，整个生产级 Triton attention 的复杂度集中在一处：`unified_attention` 函数和它内部的 kernel。下一节我们就把它彻底拆开。

---

## 7.2 `kernel_unified_attention` 完整解读

源码位置：`vllm/v1/attention/ops/triton_unified_attention.py: 38–384`。

整个 kernel 接近 350 行，分支多、参数也多，但**核心算法跟第 6 章我们手写的那版几乎一模一样**。下面我们按顺序拆。

### 7.2.1 函数签名（57–143 行）

```57:124:vllm-main/vllm/v1/attention/ops/triton_unified_attention.py
@triton.jit
def kernel_unified_attention(
    output_ptr,
    segm_output_ptr,
    segm_max_ptr,
    segm_expsum_ptr,
    # Inputs
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    sink_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    alibi_slopes_ptr,
    qq_bias_ptr,
    k_scale_cache_ptr,
    v_scale_cache_ptr,
    # Scalars
    scale,
    k_scale,
    v_scale,
    out_scale,
    softcap,
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    qq_bias_stride_0: tl.int64,
    BLOCK_SIZE: tl.constexpr,        # KV Cache 一个 block 装多少 token
    TILE_SIZE: tl.constexpr,         # 内层 KV 循环一次处理多少 token（≈ 第 6 章的 B_c）
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,  # ≥ HEAD_SIZE 的最小 2 的幂次
    USE_ALIBI_SLOPES: tl.constexpr,
    ...
    SLIDING_WINDOW: tl.constexpr,
    ...
```

参数虽然多，但分类后并不复杂：

| 类别 | 例子 | 作用 |
|---|---|---|
| 输出指针 | `output_ptr`, `segm_output_ptr` | 写 attention 结果 |
| 输入指针 | `query_ptr`, `key_cache_ptr`, `value_cache_ptr`, `block_tables_ptr` | KV 是从分页缓存里读，所以多了 `block_tables_ptr` |
| 元数据指针 | `seq_lens_ptr`, `query_start_len_ptr` | 变长 batch 的边界信息 |
| 标量 | `scale`（=1/√d）、`softcap` | 标量配置 |
| stride | `query_stride_0`, `stride_k_cache_3` 等 | 因为没法假设连续 |
| `tl.constexpr` 编译期常量 | `BLOCK_SIZE`, `TILE_SIZE`, `HEAD_SIZE_PADDED`, `USE_ALIBI_SLOPES` | 决定生成什么样的 PTX |

> **第 2 章伏笔**：当时讲过"为什么 `tl.constexpr` 重要"。这里你能直观看到：`USE_ALIBI_SLOPES` 是个 bool 编译期常量，所以下面的 `if USE_ALIBI_SLOPES:` 整个分支会被编译期判定走还是不走、然后死代码消除掉。**同一个 kernel 源码，根据 constexpr 的不同组合，会被编译成多份不同的 PTX。**

### 7.2.2 算 program 索引、定位 sequence（146–168 行）

```146:166:vllm-main/vllm/v1/attention/ops/triton_unified_attention.py
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2) if IS_3D else 0

    (
        seq_idx,
        q_block_local_idx,
        cur_batch_in_all_start_index,
        cur_batch_query_len,
        seq_len,
    ) = resolve_seq_and_query_len(
        query_start_len_ptr, seq_lens_ptr, q_block_global_idx, num_seqs, BLOCK_Q
    )

    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        return
```

这是 vLLM 跟我们第 6 章教学版**最大的区别**：

#### 教学版的 grid

```
grid = (Q 在序列维度上的分块数, batch_size × num_heads)
```

#### vLLM 的 grid

```
grid = (total_num_q_blocks, num_kv_heads)
其中 total_num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs  ← 见第 7.2.5 节解释
```

**为什么不一样？** 因为 vLLM 用的是 **packed（变长打包）** 输入：所有序列的 token 都拍平在一个一维大数组里，没有 padding。比如一个 batch 里有 3 条序列，长度分别是 3、2、4，那么 `query` 的 shape 就是 `(9, num_heads, head_dim)`。

```
batch 里有 3 条请求，长度 3、2、4
query.shape = (9, num_heads, head_dim)  ← 一维拼起来

cu_seqlens = [0, 3, 5, 9]   ← 累计长度，第 i 条的范围是 [cu_seqlens[i], cu_seqlens[i+1])
```

**问题**：现在第 0 维 grid 索引"全局的 Q 块"是哪一块、它属于哪条 sequence、在那条 sequence 内部又是第几块？答案得从 `cu_seqlens` 里二分查找。这就是 `resolve_seq_and_query_len` 干的事，源码在 `triton_attention_helpers.py: 44–75`：

```44:75:vllm-main/vllm/v1/attention/ops/triton_attention_helpers.py
@triton.jit
def resolve_seq_and_query_len(
    query_start_len_ptr,
    seq_lens_ptr,
    q_block_global_idx,
    num_seqs,
    BLOCK_Q: tl.constexpr,
):
    seq_idx = find_seq_idx(
        query_start_len_ptr, q_block_global_idx, num_seqs, BLOCK_Q, True
    )
    q_block_start_idx = tl.load(query_start_len_ptr + seq_idx) // BLOCK_Q + seq_idx
    q_block_local_idx = q_block_global_idx - q_block_start_idx
    cur_start = tl.load(query_start_len_ptr + seq_idx)
    cur_stop = tl.load(query_start_len_ptr + seq_idx + 1)
    cur_batch_query_len = cur_stop - cur_start
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    return seq_idx, q_block_local_idx, cur_start, cur_batch_query_len, seq_len
```

里面 `find_seq_idx` 是个**二分查找**（`triton_attention_helpers.py: 78–106`）：

```94:106:vllm-main/vllm/v1/attention/ops/triton_attention_helpers.py
    left: tl.int32 = 0
    right = num_seqs
    while left < right:
        mid = (left + right) // 2
        val = tl.load(query_start_len_ptr + mid)
        mid_val = val // BLOCK_Q + mid if use_q_block_mode else val

        if mid_val <= target_idx:
            left = mid + 1
        else:
            right = mid

    return left - 1
```

**惊不惊喜？Triton kernel 里也能写 while 循环和二分查找**，这是 Triton 的强项之一（但要注意循环次数应该是 O(log num_seqs)，不能太大，否则编译器优化不了）。

最后那行 early-return 是边界保护：

```python
if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
    return
```

为什么会出现"局部块号 × BLOCK_Q ≥ query_len"的情况？因为 `total_num_q_blocks` 用了一个**上界**估计（见 7.2.5 节），这个上界比真正需要的多算了一些 program，多出来的就让它们直接返回什么都不干。

### 7.2.3 计算 Q 的内存偏移、加载 Q 块（170–192 行）

```170:192:vllm-main/vllm/v1/attention/ops/triton_unified_attention.py
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    offs_t = tl.arange(0, TILE_SIZE)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv

    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    query_offset = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
        + offs_d[None, :]
    )

    dim_mask = tl.where(offs_d < HEAD_SIZE, 1, 0).to(tl.int1)
    query_mask_0 = tl.where(query_pos < cur_batch_query_len, 1, 0).to(tl.int1)
    query_mask_1 = tl.where(query_offset_1 < num_query_heads, 1, 0).to(tl.int1)

    Q = tl.load(
        query_ptr + query_offset,
        mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
        other=0.0,
    )
```

**第一次见到 GQA（Grouped-Query Attention）的处理**：现代 LLM 普遍用 GQA —— 一个 Q head 单独有一组参数，但是好几个 Q head 共用一组 K/V head。比如 LLaMA-3 70B 是 64 个 Q head + 8 个 KV head，`num_queries_per_kv = 8`。

vLLM 的 grid 第 1 维是 `kv_head_idx`（不是 `query_head_idx`），所以一个 program 实际上要同时算"多个 Q head"对**同一组 KV head** 的 attention。这就是 `num_queries_per_kv` 这件事：

```python
query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
```

把 `offs_m`（长度 BLOCK_M 的索引向量）拆分成 (token 维, query head 维) 两部分：

- `offs_m // num_queries_per_kv` → 第几个 token（在该 program 负责的 BLOCK_Q 个 token 内）
- `offs_m % num_queries_per_kv` → 这是该 KV head 对应的第几个 Q head

> 用一句话总结：**vLLM 把 GQA 的 Q-heads 沿 BLOCK_M 维"打成一捆"一起处理**。这样 `tl.dot(Q, K)` 一次性能算多个 Q head 对同一个 K 的得分。

mask 也变成了三维：

| mask | 含义 |
|---|---|
| `dim_mask` | head_size 维度的对齐保护（HEAD_SIZE_PADDED 是 2 的幂次，可能比真实 HEAD_SIZE 大） |
| `query_mask_0` | token 维度的边界保护（query_pos 不能超过本序列的 query_len） |
| `query_mask_1` | query head 维度的边界保护 |

### 7.2.4 初始化在线 softmax 状态（194–229 行）

```194:229:vllm-main/vllm/v1/attention/ops/triton_unified_attention.py
    block_table_offset = seq_idx * block_table_stride

    M = init_softmax_M(...)
    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=tl.float32)

    context_len = seq_len - cur_batch_query_len

    if USE_ALIBI_SLOPES:
        alibi_slope = tl.load(alibi_slopes_ptr + query_offset_1, ...)
    if USE_QQ_BIAS:
        qq_bias_row_ptrs = qq_bias_ptr + query_pos[:, None] * qq_bias_stride_0

    loop_lo, loop_hi, max_seq_prefix_len = compute_tile_loop_bounds(...)
```

跟第 6 章一致：

| 状态变量 | 含义 |
|---|---|
| `M` | 运行最大值（每行一个） |
| `L` | 运行 exp sum |
| `acc` | 运行加权 V 累加 |

**vLLM 的这个版本做了一个数值稳定性的小改进**：`L` 初始化为 **1.0**（不是 0.0），这个跟 attention sinks（attention 集汇点，一种避免起始 token 总是被关注的技巧）以及一些边界处理有关，但本质骨架不变。

`compute_tile_loop_bounds` 是更聪明的事 —— 它根据 sliding window、chunked attention 等设置，**动态决定要从哪个 KV tile 开始扫到哪个 KV tile 结束**。比如 sliding window = 4096 时，它就只让你扫最近的 4096 个 token，远古的不扫。

### 7.2.5 KV 块循环：从 PagedAttention 取 K/V（232–264 行）

```232:264:vllm-main/vllm/v1/attention/ops/triton_unified_attention.py
    for j in range(loop_lo, loop_hi):
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len

        physical_block_idx = tl.load(
            block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
        ).to(tl.int64)

        v_offset = (
            physical_block_idx[:, None] * stride_v_cache_0
            + kv_head_idx * stride_v_cache_2
            + offs_d[None, :] * stride_v_cache_3
            + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
        )
        k_offset = (
            physical_block_idx[None, :] * stride_k_cache_0
            + kv_head_idx * stride_k_cache_2
            + offs_d[:, None] * stride_k_cache_3
            + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
        )

        K_load = tl.load(
            key_cache_ptr + k_offset,
            mask=dim_mask[:, None] & tile_mask[None, :],
            other=0.0,
        )
        K = _cast_kv_tile(K_load, Q, k_scale, KV_QUANT_MODE)

        V_load = tl.load(
            value_cache_ptr + v_offset,
            mask=dim_mask[None, :] & tile_mask[:, None],
            other=0.0,
        )
        V = _cast_kv_tile(V_load, Q, v_scale, KV_QUANT_MODE)
```

**这一段就是 vLLM PagedAttention 的精髓**。我们跟第 6 章对照看：

| 第 6 章教学版 | vLLM 版 |
|---|---|
| `k = tl.load(k_ptrs + block_n_start_idx * k_seq_stride)` | 上面这一大坨 |

**为什么变得这么复杂？**

回忆 PagedAttention：KV Cache 不是一段连续显存，而是**按"页"组织的**。每个序列的逻辑上连续的 KV 序列，在物理上分散在不同的 block 里。`block_table` 是从"逻辑块号"到"物理块号"的映射表。

```
当前序列在 sequence 维度上的位置 = j * TILE_SIZE + offs_t
                                    = [j*TILE_SIZE, ..., j*TILE_SIZE + TILE_SIZE - 1]
                                    │
                                    │ 它们的逻辑块号是？
                                    ▼
                          逻辑块号 = seq_offset // BLOCK_SIZE
                                    │
                                    │ 逻辑块号查 block_table 得到物理块号
                                    ▼
                          物理块号 = block_tables_ptr[seq_idx][逻辑块号]
                                    │
                                    │ 知道物理块号后才能算最终物理地址
                                    ▼
                          物理地址 = physical_block_idx * stride_0
                                  + kv_head_idx * stride_2
                                  + ...
```

代码里这一行就是查表：

```python
physical_block_idx = tl.load(
    block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
).to(tl.int64)
```

**注意一个微妙的事情**：`seq_offset` 是一个长度 `TILE_SIZE` 的向量，所以 `physical_block_idx` 也是一个长度 `TILE_SIZE` 的向量。也就是说 **TILE 内的不同 token 可能落在不同的物理块里**！这就是为什么后面 `k_offset` 这个二维偏移的每一行/每一列都是用一个完整的 `physical_block_idx` 向量算出来的。

`stride_v_cache_*` 等几个 stride 来自 KV Cache 张量的形状 `(num_blocks, 2, block_size, num_kv_heads, head_size)`（具体看 `TritonAttentionBackend.get_kv_cache_shape`，源码 308–329）。

`_cast_kv_tile` 是处理 KV Cache 量化（FP8、INT8 等）的，源码 38–54 行。如果不是量化，它就是个简单的 dtype 转换。

### 7.2.6 算 attention score、softmax 更新（299–340 行）

```299:340:vllm-main/vllm/v1/attention/ops/triton_unified_attention.py
        S = tl.zeros(shape=(BLOCK_M, TILE_SIZE), dtype=tl.float32)
        if USE_PER_TOKEN_HEAD_SCALES:
            S += tl.dot(Q, K) * (scale * k_token_head_scales[None, :])
        else:
            S += scale * tl.dot(Q, K)

        if USE_SOFTCAP:
            S = apply_softcap(S, softcap)

        S = tl.where(
            query_mask_1[:, None] & query_mask_0[:, None] & seq_mask, S, float("-inf")
        )

        if USE_ALIBI_SLOPES:
            S = apply_alibi_to_score(...)

        if USE_QQ_BIAS:
            S += load_qq_bias_tile(...)

        M, L, P, alpha = softmax_step(S, M, L)
        acc = acc * alpha[:, None]

        if SLIDING_WINDOW:
            qpos_lo = q_block_local_idx * BLOCK_Q
            V = tl.where(
                (context_len + qpos_lo - seq_offset[:, None]) < SLIDING_WINDOW,
                V, 0.0,
            )
        if USE_PER_TOKEN_HEAD_SCALES:
            P_v = (P * v_token_head_scales[None, :]).to(V.dtype)
            acc += tl.dot(P_v, V)
        else:
            acc += tl.dot(P.to(V.dtype), V)
```

我们一段段对照第 6 章：

#### 教学版 vs vLLM：算 S = Q @ K^T

| 教学版 | vLLM |
|---|---|
| `qk = tl.dot(q, tl.trans(k))` | `S += scale * tl.dot(Q, K)` |

**注意到差别了吗？vLLM 没有用 `tl.trans(k)`。** 那它怎么实现 Q @ K^T？答案在 7.2.5 节那个 `k_offset` 公式：vLLM 在加载 K 时**故意把 K 加载成 `(HEAD_SIZE, TILE_SIZE)` 这种"已经转置好"的形状**：

```python
k_offset = (
    physical_block_idx[None, :] * stride_k_cache_0     # shape: (1, TILE_SIZE)
    + ...
    + offs_d[:, None] * stride_k_cache_3               # shape: (HEAD_SIZE, 1)
    ...
)
# 加载结果 K shape: (HEAD_SIZE, TILE_SIZE)，行是 dim、列是 token

# 然后 Q @ K 直接对（Q 的 shape 是 (BLOCK_M, HEAD_SIZE)）
S = tl.dot(Q, K)   # (BLOCK_M, HEAD_SIZE) @ (HEAD_SIZE, TILE_SIZE) = (BLOCK_M, TILE_SIZE) ✓
```

V 反过来加载成 `(TILE_SIZE, HEAD_SIZE)`，因为后面要算 `P @ V`：

```python
acc += tl.dot(P, V)   # (BLOCK_M, TILE_SIZE) @ (TILE_SIZE, HEAD_SIZE) = (BLOCK_M, HEAD_SIZE) ✓
```

**这是一个非常巧妙的优化**：通过控制 `k_offset` 和 `v_offset` 的索引顺序，让加载出来的 K 和 V 已经是矩阵乘法直接需要的形状，免去了 `tl.trans` 这一步。第 5 章的思考题 3 提到过 `tl.trans` "几乎免费" —— vLLM 这里是连"几乎"都省掉。

#### 教学版 vs vLLM：在线 softmax 更新

vLLM 把这件事抽出去了一个 helper（`triton_attention_helpers.py: 361–383`）：

```361:383:vllm-main/vllm/v1/attention/ops/triton_attention_helpers.py
@triton.jit
def softmax_step(S, M, L):
    """Online softmax update for one tile.

    Returns ``(M_new, L_new, P, alpha)``.  Caller is responsible for
    rescaling its accumulator(s) by ``alpha[:, None]``.
    """
    m_j = tl.maximum(M, tl.max(S, axis=1))
    m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
    P = tl.exp(S - m_j[:, None])
    l_j = tl.sum(P, axis=1)
    alpha = tl.exp(M - m_j)
    L_new = L * alpha + l_j
    return m_j, L_new, P, alpha
```

这就是第 6 章的"在线 softmax 更新"，但**采用了更简洁的写法**：循环里不再除以 L，而是把"除以 L"延后到最后再做。看一下 vLLM 是怎么用的：

```python
M, L, P, alpha = softmax_step(S, M, L)
acc = acc * alpha[:, None]            # 历史 acc 用 alpha 修正
acc += tl.dot(P.to(V.dtype), V)        # 加上本块的 P @ V（注意没除 L）
```

整个循环里 acc 都是"未归一化"的形态。这种写法的两个好处：

1. **更少的浮点运算**（每次循环少一次除法）；
2. **数值更稳定**（不在循环里做除法，最后一次性除）。

跟第 6 章思考题 2 是同一件事：vLLM 选了后者。

**循环结尾的 `tl.where(m_j > -inf, m_j, 0.0)`** 是第 6 章思考题 3 的标准答案：当某行的 mask 把所有位置都遮成 -inf 时（比如序列开头时连历史都还没有），m_j 会是 -inf，后面 `tl.exp(-inf - -inf)` 会是 NaN。把 m_j 的 -inf 替换成 0.0 可以避免这个 NaN（在该行 P 全部为 0 的前提下，m_j 等于多少都不影响结果）。

### 7.2.7 写回结果（342–384 行）

```370:384:vllm-main/vllm/v1/attention/ops/triton_unified_attention.py
    else:
        acc = acc / L[:, None]                        # 最后才做归一化
        if USE_FP8:
            acc = acc * tl.load(out_scale)
            acc = tl.clamp(acc, FP8_MIN, FP8_MAX)
        output_offset = (...)
        tl.store(
            output_ptr + output_offset,
            acc,
            mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
        )
```

跟第 6 章一模一样，最后一步 `acc / L[:, None]` 把"未归一化加权和"变成最终的 attention 输出。

### 7.2.8 launch 函数：`unified_attention`（505–749 行）

最后看一下 host 端的 launch 函数怎么计算 grid：

```578:592:vllm-main/vllm/v1/attention/ops/triton_unified_attention.py
    BLOCK_M = (
        16 if num_queries_per_kv <= 16 else triton.next_power_of_2(num_queries_per_kv)
    )
    BLOCK_Q = BLOCK_M // num_queries_per_kv

    # Ideally we would launch with kernel with:
    # \sum_i[ceil(query_len[i] / BLOCK_Q)] blocks.
    # However, it is slow to realize the query_lens on cpu.
    # Instead we use upper-bound:
    # \sum_i[ceil(query_len[i] / BLOCK_Q)]
    #   <= \sum_i[floor(query_len[i] / BLOCK_Q) + 1]
    #    = \sum_i[floor(query_len[i] / BLOCK_Q)] + num_seqs
    #   <= floor(\sum_i(query_len[i]) / BLOCK_Q) + num_seqs
    #    = floor(q.shape[0] / BLOCK_Q) + num_seqs
    total_num_q_blocks = q.shape[0] // BLOCK_Q + num_seqs
```

理想的 grid 大小应该是 "每条序列 ceil(query_len / BLOCK_Q) 块加起来"。但这要求把 query_lens 这个张量从 GPU 拷回 CPU（要算 ceil），代价很高。

vLLM 用了一个**上界估计**：`q.shape[0] // BLOCK_Q + num_seqs`。这个上界永远 ≥ 真实需求，所以会多启动一些 program；多出来的那些 program 进到 kernel 后会被 7.2.2 节那个 early-return 干掉，浪费可控。

`grid` 最终写成：

```655:660:vllm-main/vllm/v1/attention/ops/triton_unified_attention.py
    if not use_3d:
        grid = (total_num_q_blocks, num_kv_heads)
        tile_size = TILE_SIZE_PREFILL
    else:
        grid = (total_num_q_blocks, num_kv_heads, num_par_softmax_segments)
        tile_size = TILE_SIZE_DECODE
```

#### 2D vs 3D：什么时候用哪个？

vLLM 的 unified attention 有两个版本：

- **2D 版**：grid 第二维只有 `num_kv_heads`。一个 program 处理一整条序列的 attention。**适合 prefill**（query_len 较长）。
- **3D 版**：grid 多一个 `num_par_softmax_segments` 维度。把序列在 KV 维度上切成 N 段并行算 partial attention，最后再用 `reduce_segments` kernel（387–474 行）合并。**适合 decode**（query_len = 1，但 KV cache 可能很长，2D 版会让 GPU SM 利用率不够）。

判定逻辑：

```616:625:vllm-main/vllm/v1/attention/ops/triton_unified_attention.py
    use_3d = not (
        seq_threshold_3D is None
        or num_par_softmax_segments is None
        or softmax_segm_output is None
        or softmax_segm_max is None
        or softmax_segm_expsum is None
        or max_seqlen_q > 1                # 有 prefill 就用 2D
        or num_seqs > seq_threshold_3D     # batch 太大也用 2D（2D 已经够并行）
        or is_batch_invariant
    )
```

> **这是工业级 LLM 推理对 prefill / decode 不同特性差异的具体体现**：prefill 是计算密集（query 长 KV 也长），2D 版 SM 已经吃满；decode 是访存密集（query=1，KV 长），需要把 KV 维度也并行起来才能吃满 GPU。

---

## 7.3 `reshape_and_cache_kernel_flash` 拆解

源码：`vllm/v1/attention/ops/triton_reshape_and_cache_flash.py: 17–124`。

这个 kernel 的目的是：**把模型刚算出来的 K/V（shape `[num_tokens, num_heads, head_size]`）按 slot_mapping 写到 paged KV Cache 的正确物理位置**。

### 7.3.1 主体

```17:48:vllm-main/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py
@triton.jit
def reshape_and_cache_kernel_flash(
    key_ptr,           # [num_tokens, num_heads, head_size]
    value_ptr,
    key_cache_ptr,     # [num_blocks, block_size, num_heads, head_size]
    value_cache_ptr,
    slot_mapping_ptr,  # [num_tokens]
    k_scale,
    v_scale,
    # strides
    ...
    num_heads: tl.constexpr,
    head_size: tl.constexpr,
    block_size: tl.constexpr,
    x: tl.constexpr,
    USE_HEAD_MAJOR_LAYOUT: tl.constexpr,
    FP8_KV_CACHE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(axis=0)
    slot_idx = tl.load(slot_mapping_ptr + token_idx).to(tl.int64)
    if slot_idx < 0:
        return
    block_idx = slot_idx // block_size
    block_offset = slot_idx % block_size
```

**核心**：每个 program 处理一个 token，根据 `slot_mapping` 把这个 token 的 K/V 写到 KV Cache 里它该去的那个 (block_idx, block_offset) 位置。`slot_mapping` 是 vLLM 调度器算好了再传进来的。

> 你可以把 `slot_mapping` 想象成 paged 内存系统里的"物理地址表"：第 i 个新 token 的 K/V 该写到全局 slot 编号 `slot_mapping[i]`。slot_mapping 中 < 0 的位置是"占位 token"（比如 padding），直接 return 跳过。

### 7.3.2 二维并行（54–55 行）

```54:57:vllm-main/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py
    tile_i = tl.program_id(axis=1)
    tile_offs = tl.arange(0, TILE_SIZE)
    tile_pos = tile_i * TILE_SIZE + tile_offs
    src_key_idx = token_idx * key_stride
```

第二个 program_id 把"`num_heads × head_size` 这一段 KV 数据"再切成 `TILE_SIZE` 大小的多块并行写。grid 是 `(num_tokens, ceil(num_heads * head_size / TILE_SIZE))`。这样一个 token 的写入就被多个 program 协作完成、抢满 HBM 带宽。

### 7.3.3 写入指针计算（59–87 行）

```59:87:vllm-main/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py
    if USE_HEAD_MAJOR_LAYOUT:
        cur_head = tile_pos // head_size
        cur_dim = tile_pos % head_size
        # Value addressing (4D): [Block, Head, Dim, Slot]
        tgt_idx_v = (
            block_idx * block_stride
            + cur_head * head_stride
            + cur_dim * dim_stride_v
            + block_offset * 1
        )
        # Key addressing (5D): [Block, Head, Dim//8, Slot, 8]
        tgt_idx_k = (
            block_idx * block_stride
            + cur_head * head_stride
            + (cur_dim // x) * dim_stride_k
            + block_offset * x
            + (cur_dim % x)
        )
    else:
        cur_head = tile_pos // head_size
        cur_dim = tile_pos % head_size
        tgt_idx_k = (
            block_idx * block_stride
            + block_offset * page_stride
            + cur_head * head_stride
            + cur_dim
        )
        tgt_idx_v = tgt_idx_k
```

**两种 KV Cache 布局支持**：

- **HND（Head-Major）**：`(num_blocks, num_heads, head_size, block_size)`，K 还要再多一个"head_size 切成 head_size/x 个 x 长向量"的处理（这个 x 是 16/sizeof(dtype)，目的是让一次访存对齐到 16 字节）。
- **NHD**：`(num_blocks, block_size, num_heads, head_size)`，简单，连续访问。

剩下就是 load + 可选的 fp8 量化 + store，跟第 3 章的向量加法没本质区别，不再赘述。

---

## 7.4 `_rms_norm_kernel`：一个超简洁的 Triton kernel 范例

源码：`vllm/model_executor/layers/batch_invariant.py: 785–833`。

```785:833:vllm-main/vllm/model_executor/layers/batch_invariant.py
@triton.jit
def _rms_norm_kernel(
    input_ptr,
    weight_ptr,
    output_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Compute RMS normalization along the last dimension of a 2D tensor.
    RMS Norm: y = x / sqrt(mean(x^2) + eps) * weight
    Each block handles one row of the input tensor.
    """
    row_idx = tl.program_id(0).to(tl.int64)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    output_row_start_ptr = output_ptr + row_idx * output_row_stride

    # Step 1: Compute sum of squares in float32 to avoid overflow
    sum_sq = tl.zeros([1], dtype=tl.float32)
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols
        vals = tl.load(row_start_ptr + col_idx, mask=mask, other=0.0)
        vals_f32 = vals.to(tl.float32)
        sq_vals = vals_f32 * vals_f32
        sum_sq += tl.sum(tl.where(mask, sq_vals, 0.0))

    # Step 2: Compute RMS (root mean square) in float32
    mean_sq = sum_sq / n_cols
    rms = tl.sqrt(mean_sq + eps)
    inv_rms = 1.0 / rms

    # Step 3: Normalize and apply weight
    for col_offset in range(0, n_cols, BLOCK_SIZE):
        col_idx = col_offset + tl.arange(0, BLOCK_SIZE)
        mask = col_idx < n_cols
        vals = tl.load(row_start_ptr + col_idx, mask=mask, other=0.0)
        weight = tl.load(weight_ptr + col_idx, mask=mask, other=1.0)
        vals_f32 = vals.to(tl.float32)
        weight_f32 = weight.to(tl.float32)
        output_f32 = vals_f32 * inv_rms * weight_f32
        output = output_f32.to(vals.dtype)
        tl.store(output_row_start_ptr + col_idx, output, mask=mask)
```

**RMS Norm 公式**：\(y = \frac{x}{\sqrt{\mathrm{mean}(x^2) + \epsilon}} \cdot w\)

**结构跟第 4 章的 Softmax 高度类似**：

| 阶段 | 第 4 章 Softmax | 本节 RMS Norm |
|---|---|---|
| Grid | `(M,)`，一行一个 program | 同 |
| Step 1 | 求行 max | 求行 sum of squares |
| Step 2 | 算 exp + sum | 算 1/sqrt(mean + eps) |
| Step 3 | 除以 sum 写回 | 乘上 inv_rms × weight 写回 |

**唯一的新东西**：这个 kernel 不假设"一整行能装进单个 BLOCK_SIZE"，而是在 Step 1 和 Step 3 都做了 `for col_offset in range(0, n_cols, BLOCK_SIZE)` 的循环。这样即使 n_cols 很大（比如 vocab_size = 128k），也能正确处理。**代价是要扫两遍这一行：第一遍算 sum_sq、第二遍算输出**。

> 思考：能不能只扫一遍？答案是 —— 不能直接做（因为算每个输出位置的 inv_rms 需要这一行所有位置的 sum_sq，必须先扫一遍才能知道）。但可以用一种叫"persistent kernel"的高级技巧把两遍合并，但代码会复杂很多。这个简单两遍的版本实际上已经够快了。

---

## 7.5 工程套路汇总

读完三个真实 kernel，你会发现 **vLLM 里的 Triton 算子有一套高度相似的"工程套路"**：

| 套路 | 解释 | 例子 |
|---|---|---|
| **大量 `tl.constexpr` 开关** | 用 bool / int constexpr 控制是否启用某个特性，编译器死代码消除 | `USE_ALIBI_SLOPES`, `USE_SOFTCAP`, `IS_3D`, `KV_QUANT_MODE` |
| **stride 全部显式传** | 不假设张量连续 | `stride_k_cache_3` 系列 |
| **head_size 用 padded 版本** | head_size 通常不是 2 的幂次（128 是，但 96 / 80 不是），用 `next_power_of_2` 取大 | `HEAD_SIZE_PADDED` |
| **三维 mask 组合** | dim_mask & seq_mask & head_mask 三者并存 | `dim_mask & query_mask_0 & query_mask_1` |
| **helper 函数复用** | 共用的逻辑（softmax_step、find_seq_idx）抽成 `@triton.jit` helper | `triton_attention_helpers.py` |
| **fp32 累加 + 输入低精度** | 累加器 fp32，输入加载后立刻 to(fp16)，写入时再 to(fp16) | `acc = tl.zeros(..., dtype=tl.float32)` |
| **2D / 3D 双版本 kernel** | 用同一份 kernel 源码，靠 constexpr 开关区分启动模式 | `IS_3D: tl.constexpr` |
| **packed 变长输入** | 用 cu_seqlens 切分而不用 padding | `query_start_len_ptr`, `cu_seqlens_q` |
| **overlaunch + early-return** | grid 大小用上界，多余的 program 在 kernel 里 return | `if q_block_local_idx * BLOCK_Q >= cur_batch_query_len: return` |

**记住这些套路**，你下一章自己写 kernel 时就能直接套用、不用重新发明轮子。

---

## 7.6 本章小结

**本章你学到了：**

- vLLM 的 Triton Attention 后端总体架构：`AttentionBackend` / `AttentionImpl` / `AttentionMetadataBuilder` 三件套。
- `kernel_unified_attention` 怎么处理 **packed 变长输入**、**Grouped-Query Attention**、**PagedAttention**。
- 用"特殊 K/V 加载布局"消除 `tl.trans` 的小窍门。
- `softmax_step` helper 是怎么把"在线 softmax 更新"抽象成可复用模块的。
- 2D / 3D 启动模式分别针对什么场景。
- `reshape_and_cache_kernel_flash` 怎么用 `slot_mapping` 把新 KV 写进 paged cache。
- `_rms_norm_kernel` 是一个超简洁、2 阶段扫描的 Triton kernel 范例。

下一章（也是最后一章）我们就要写一个新的 Triton 算子，**真的把它接进 vLLM 跑起来**。
