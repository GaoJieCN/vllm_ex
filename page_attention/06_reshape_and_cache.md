# 第 6 章：写入 KV cache —— `reshape_and_cache_kernel`

> 这一章只聚焦一件事：**当模型 forward 算出新 token 的 K / V 后，怎么按 `slot_mapping` 把它们存到 paged KV cache 里。**
>
> `reshape_and_cache_kernel` 在 `csrc/cache_kernels.cu`，是整个写路径上最关键的 GPU 函数。
>
> 术语提醒：本章会同时出现 **CUDA 线程块（thread block）** 和 **KV block**（vLLM 的一页 KV cache）这两种"block"。本章凡是涉及 GPU 编程的"block"统一写成"CUDA 线程块"，凡是涉及 vLLM 存储页的"block"写成"KV block"，单字"block"不出现。

## 6.1 上下文：Python 调用

入口非常简单（在 `vllm/v1/attention/ops/paged_attn.py`）：

```31:51:vllm/vllm/v1/attention/ops/paged_attn.py
    @staticmethod
    def write_to_paged_cache(
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
    ) -> None:
        ops.reshape_and_cache(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping.flatten(),
            kv_cache_dtype,
            k_scale,
            v_scale,
        )
```

`ops.reshape_and_cache` 是 PyTorch 注册的 C++ op，实际背后调用的就是本章的 CUDA kernel `reshape_and_cache_kernel`。

输入张量约定：

| 名字 | shape | 说明 |
|------|-------|------|
| `key` | `[num_tokens, num_kv_heads, head_size]` | 这一步要写入的 K，**排成行**：每行是一个 token 的 K |
| `value` | `[num_tokens, num_kv_heads, head_size]` | 同上 |
| `key_cache` | `[num_blocks, num_kv_heads, head_size/x, block_size, x]` | 见第 3 章 |
| `value_cache` | `[num_blocks, num_kv_heads, head_size, block_size]` | 见第 3 章 |
| `slot_mapping` | `[num_tokens]` int64 | 第 i 个 token 要写到 `slot_id = block_id * block_size + offset` |

---

## 6.2 launcher：每个 token 一个 CUDA 线程块

vLLM 把 grid 设计得非常直接：

```c
dim3 grid(num_tokens);
dim3 block(num_threads);   // 一般 = num_heads * h_block_count（见下）
```

也就是 **一个 CUDA 线程块（thread block）处理一个 token**，CUDA 线程块内的所有 CUDA 线程共同把这个 token 的 K/V 拷贝到对应物理槽位。

---

## 6.3 `reshape_and_cache_kernel` 主体（fp8 分支已剥离方便理解）

```219:277:vllm/csrc/cache_kernels.cu
template <typename scalar_t, typename cache_t, Fp8KVCacheDataType kv_dt>
__global__ void reshape_and_cache_kernel(
    const scalar_t* __restrict__ key,    // [num_tokens, num_heads, head_size]
    const scalar_t* __restrict__ value,  // [num_tokens, num_heads, head_size]
    cache_t* __restrict__ key_cache,     // [num_blocks, num_heads, head_size/x,
                                         // block_size, x]
    cache_t* __restrict__ value_cache,   // [num_blocks, num_heads, head_size,
                                         // block_size]
    const int64_t* __restrict__ slot_mapping,  // [num_tokens]
    const int key_stride, const int value_stride, const int num_heads,
    const int head_size, const int block_size, const int x,
    const float* k_scale, const float* v_scale) {
  const int64_t token_idx = blockIdx.x;
  const int64_t slot_idx = slot_mapping[token_idx];
  if (slot_idx < 0) {
    return;
  }

  const int64_t block_idx = slot_idx / block_size;
  const int64_t block_offset = slot_idx % block_size;
  const int h_block_count = head_size / x;  // head_size//x

  const int h_block_idx = threadIdx.x;
  if (h_block_idx >= num_heads * h_block_count) {
    return;
  }

  const int head_idx = h_block_idx / h_block_count;
  const int h_block = h_block_idx % h_block_count;

  const scalar_t* __restrict__ key_src =
      key + token_idx * key_stride + head_idx * head_size + h_block * x;
  const int64_t src_value_start =
      token_idx * value_stride + head_idx * head_size + h_block * x;

  cache_t* __restrict__ key_dst =
      key_cache + block_idx * num_heads * h_block_count * block_size * x +
      head_idx * h_block_count * block_size * x + h_block * block_size * x +
      block_offset * x;
  const int64_t tgt_value_start =
      block_idx * num_heads * h_block_count * x * block_size +
      head_idx * h_block_count * x * block_size + h_block * x * block_size +
      block_offset;

  constexpr int VEC_SIZE = (sizeof(scalar_t) == 2) ? 8 : 4;
  float k_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *k_scale;
  CopyWithScaleOp<cache_t, scalar_t, kv_dt> k_op{k_scale_val};
  float v_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *v_scale;
  CopyWithScaleOp<cache_t, scalar_t, kv_dt> v_op{v_scale_val};

  vectorize_with_alignment<VEC_SIZE>(key_src, key_dst, x, 0, 1, k_op);

  const scalar_t* __restrict__ value_src = value + src_value_start;
  cache_t* __restrict__ value_dst = value_cache + tgt_value_start;
#pragma unroll
  for (int i = 0; i < x; i++) {
    v_op(value_dst[i * block_size], value_src[i]);
  }
}
```

逐段拆解：

### Step 1：定位"我是哪个 token"

```c
const int64_t token_idx = blockIdx.x;
const int64_t slot_idx = slot_mapping[token_idx];
if (slot_idx < 0) {
  return;
}
```

每个 CUDA 线程块的 `blockIdx.x` 就是 token 编号。
`slot_idx` 可能是 -1（被 padding 出去的 token / sliding window 之外的 token），那就直接 return —— 这正是 `PAD_SLOT_ID` 的设计目的。

### Step 2：把 slot 拆成 (KV block id, KV block 内偏移)

```c
const int64_t block_idx = slot_idx / block_size;
const int64_t block_offset = slot_idx % block_size;
```

回忆"分页"的术语：
- `block_idx` 是物理 KV block id（页号）；
- `block_offset` 是 KV block 内偏移（0 ~ block_size-1）。

### Step 3：把 head_size 维拆成 (head_idx, h_block, x)

```c
const int h_block_count = head_size / x;
const int h_block_idx = threadIdx.x;
if (h_block_idx >= num_heads * h_block_count) return;
const int head_idx = h_block_idx / h_block_count;
const int h_block  = h_block_idx % h_block_count;
```

`threadIdx.x` 在 [0, num_heads * h_block_count) 区间。每个线程要负责的是：
- **某一个 head 的某一个 chunk（chunk 大小 = `x` 个元素）**。

例如 `num_heads=32, head_size=128, x=8` → `h_block_count=16`，总共 `32 × 16 = 512` 个线程，每个线程拷一段长度 `x=8` 的元素。

### Step 4：算源、目的指针

源指针 `key_src`：在原始 `[num_tokens, num_heads, head_size]` tensor 里，第 `token_idx` 个 token 的第 `head_idx` 个 head 的第 `h_block * x` 起的连续 `x` 个元素：

```c
key_src = key + token_idx * key_stride + head_idx * head_size + h_block * x;
```

目的指针 `key_dst`：在 `[num_blocks, num_heads, h_block_count, block_size, x]` 里，对应位置是 `[block_idx, head_idx, h_block, block_offset, :]`，所以要把 stride 累加进去：

```c
key_dst = key_cache + block_idx * num_heads * h_block_count * block_size * x
                    + head_idx  * h_block_count * block_size * x
                    + h_block   * block_size * x
                    + block_offset * x;
```

注意 **`block_offset * x` 在最末尾**：因为最内维就是 `x`，每个 token 占 `x` 个连续元素，下一个 token（同 chunk）的开头就是再走 `x` 字节的位置。

### Step 5：把 K 拷过去（向量化）

```c
constexpr int VEC_SIZE = (sizeof(scalar_t) == 2) ? 8 : 4;
...
vectorize_with_alignment<VEC_SIZE>(key_src, key_dst, x, 0, 1, k_op);
```

`vectorize_with_alignment` 是 vLLM 自己的工具：尽可能用 16-byte 向量 load/store 拷贝 `x` 个元素，并在路径上做 dtype 转换（如果 KV cache 是 fp8，会用 `k_scale` 把 fp16 缩放到 fp8）。

> 因为 fp16 + `x=8` 正好是 8 × 2 = 16 byte，**整个 chunk 一次性 ld/st 即可完成**。

### Step 6：把 V 拷过去

V 没有 `head_size/x, x` 拆分，最内维是 `block_size`。所以：

```c
const int64_t tgt_value_start =
    block_idx * num_heads * h_block_count * x * block_size +
    head_idx  * h_block_count * x * block_size +
    h_block   * x * block_size +
    block_offset;
```

注意目的位置最后只加 `block_offset`（不带 `* x`）。这是因为 V 最里面是 `block_size`，每个 token 的对应 head_size 维元素之间相隔 `block_size` 个元素：

```c
#pragma unroll
for (int i = 0; i < x; i++) {
  v_op(value_dst[i * block_size], value_src[i]);
}
```

线程拿到的是源里 `x` 个连续 head_size 元素 `value_src[0..x-1]`；要写到目的的 `value_dst[0]`、`value_dst[block_size]`、`value_dst[2*block_size]`、…、`value_dst[(x-1)*block_size]`。

也就是说：
- **源**：value 的 `[head_idx, h_block * x : h_block * x + x]` 连续；
- **目的**：value_cache 的 `[block_idx, head_idx, h_block * x : h_block * x + x, block_offset]` 中，每个元素之间相距 `block_size`。

> ❓ 等等，V 这里写出去明明不连续，为什么 vLLM 不像 K 一样设计成"对齐 16 byte"？
>
> 原因：**写入是 一次性 prefill 的总量**，而 attention 计算是 **每个 decode step 都要做一次**。所以 vLLM 优化的重点是"读"——也就是 `paged_attention_v1_kernel` / `paged_attention_v2_kernel`（或 FlashAttention）里读 V 的 access pattern。把 V 写得稍微不连续没关系，**反正每个 token 只会被写一次，但会被读无数次**。

---

## 6.4 还有一个 flash 版：`reshape_and_cache_flash_kernel`

实际 vLLM v1 引擎主路径用的是 `reshape_and_cache_flash_kernel`（因为 KV cache 走 FlashAttention 的 NHD 布局）：

```279:316:vllm/csrc/cache_kernels.cu
template <typename scalar_t, typename cache_t, Fp8KVCacheDataType kv_dt>
__global__ void reshape_and_cache_flash_kernel(
    const scalar_t* __restrict__ key,    // [num_tokens, num_heads, head_size]
    const scalar_t* __restrict__ value,  // [num_tokens, num_heads, head_size]
    cache_t* __restrict__ key_cache,     // NHD or HND, shape see comments below
    cache_t* __restrict__ value_cache,   // same above
    const int64_t* __restrict__ slot_mapping,  // [num_tokens]
    const int64_t block_stride, const int64_t page_stride,
    const int64_t head_stride, const int64_t key_stride,
    const int64_t value_stride, const int num_heads, const int head_size,
    const int block_size, const float* k_scale, const float* v_scale,
    const int kv_scale_stride) {
  const int64_t token_idx = blockIdx.x;
  const int64_t slot_idx = slot_mapping[token_idx];
  if (slot_idx < 0) {
    return;
  }
  const int64_t block_idx = slot_idx / block_size;
  const int64_t block_offset = slot_idx % block_size;
  const int n_elems = num_heads * head_size;

  // pointers to the beginning of the source row for this token.
  const scalar_t* __restrict__ key_src = key + token_idx * key_stride;
  const scalar_t* __restrict__ value_src = value + token_idx * value_stride;

  // find the start position inside the kv-cache for this token.
  cache_t* __restrict__ key_dst =
      key_cache + block_idx * block_stride + block_offset * page_stride;
  cache_t* __restrict__ value_dst =
      value_cache + block_idx * block_stride + block_offset * page_stride;
  ...
```

逻辑更简单，因为 NHD 布局下 K 和 V 都是 `[num_blocks, block_size, num_kv_heads, head_size]`：

- 源 `key_src` = `key[token_idx]` 一整行 `num_heads * head_size` 个元素；
- 目的 `key_dst` = `key_cache[block_idx, block_offset]` 一整行；
- **直接对拷一行就行**，不再需要 `x` 那种花活。

之后的代码里有一些 fast path（"NHD + 单 scale"时直接用大向量化 load/store），但思路就这样。

---

## 6.5 一图小结

```
key.shape = [num_tokens, num_heads, head_size]                slot_mapping.shape = [num_tokens]
                                            \                /
                                             reshape_and_cache_kernel
                                            /                \
key_cache.shape = [num_blocks, num_heads, head_size/x, block_size, x]
                       ↑
                       block_idx = slot / block_size,  block_offset = slot % block_size
```

至此 KV cache 已经写好，下面就是「读」—— `paged_attention_v1_kernel` / `paged_attention_v2_kernel`。
