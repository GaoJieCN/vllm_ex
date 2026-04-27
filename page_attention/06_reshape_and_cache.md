# 第 6 章：写入 KV cache —— `reshape_and_cache_kernel`

## 这一章在解决什么？

第 5 章我们把"GPU 端的页表"准备好了：每个新 token 都拿到了一个**全局槽位号**（`slot_mapping[i]`，下文都写成 slot id）。

但是 GPU 那边真正算出来的东西长这样（forward过程中被 W_k / W_v 投影出来的 K、V 张量）：

```text
key.shape    = [num_tokens, num_kv_heads, head_size]   # 这一步 forward 里所有新 token 的 Key 向量，按行排
value.shape  = [num_tokens, num_kv_heads, head_size]   # 同上，Value 向量
```

而 KV cache 在显存里的排布是第 3 章讲过的"诡异"五维形状：

```text
key_cache.shape   = [num_blocks, num_kv_heads, head_size / x, block_size, x]   # x = 16 / sizeof(元素) ，详见名词解释.md
value_cache.shape = [num_blocks, num_kv_heads, head_size, block_size]
```

> 名词提示：`num_blocks` 是显存里所有 KV block 的总数；`num_kv_heads` 是 Key/Value 的注意力头数（在 Grouped-Query Attention 里它会比 query 头数小，详见 `名词解释.md`「MHA / GQA / MQA」）；`block_size` 是一个 KV block 能装多少个 token（vLLM 默认 16）；`head_size` 是每个注意力头的向量维度（例如 LLaMA-7B 是 128）。

**这一章就是讲怎么把"按行排好的新 token 的 Key/Value"按 `slot_mapping` 散写到这两个五维 / 四维的 KV cache 里**。完成这一步以后，attention kernel（下一章 `paged_attention_v1_kernel`）才能从 KV cache 里把它们读出来参与计算。

---

## 本章导航

| 小节 | 主角 | 一句话讲什么 |
|------|------|------|
| **6.1** | Python 入口 `write_to_paged_cache` | 看一眼 vLLM v1 引擎主路径上调用 KV cache 写入的那一行 Python 长什么样 |
| **6.2** | host 端 launcher `reshape_and_cache` | C++ host 函数怎么把 grid / block 维度算出来再启动 kernel；`block(std::min(num_heads × h_block_count, 512))` 的 512 上限是怎么回事 |
| **6.3** | `reshape_and_cache_kernel` 主体 | 拆成 6 个 Step 一步一步讲 GPU 上每个 thread 在干什么；K 怎么连续写、V 为什么"跳着写" |
| **6.4** | `reshape_and_cache_flash_kernel` | vLLM v1 主路径用的"FlashAttention 友好"的版本：cache 改成 NHD/HND 布局后 kernel 简化成什么样 |
| **6.5** | 一图小结 | 把"输入 → kernel → 写到 cache 哪个槽位"的整个过程合并成一张图 |

读完之后你应该能回答：

- [ ] 为什么 `key_cache` 要把 `head_size` 拆成 `(head_size / x, x)` 两段，而 `value_cache` 不拆？
- [ ] 写 V 的循环 `for i in 0..x: value_dst[i * block_size] = value_src[i]` 看起来不连续，为什么 vLLM 不优化？
- [ ] `slot_idx == -1` 是哪来的？kernel 为什么直接 `return`？
- [ ] grid 是 `num_tokens`、block 是 `num_heads × (head_size / x)`，但还要 `min(..., 512)`，会不会把后面的元素漏写？

> 撞名提醒：本章会同时用到 **CUDA 线程块**（thread block）和 **KV block**（vLLM 的一页 KV cache）。两者完全不是一回事。本章约定：
> - 凡是 GPU 编程意义上的 block 都写成"**CUDA 线程块**"；
> - 凡是 vLLM 分页存储意义上的 block 都写成"**KV block**"；
> - 单字 "block" 不出现。
>
> 两者的详细区别参见 `名词解释.md` 的「thread block」与「KV block」两条。

---

## 6.1 Python 入口：`write_to_paged_cache`

attention 模块在算完一层的 Key/Value 之后，会调用一个 Python 静态方法把它们写入 paged KV cache。函数本身极薄，只是转发到 C++ op：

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

`ops.reshape_and_cache` 是 PyTorch 注册的 C++ 算子（operator），它的实现就在 `csrc/cache_kernels.cu` 的 `reshape_and_cache` host 函数 —— 也就是下一节要讲的"启动器"。

输入张量的约定（**这里第一次出现，本章后面反复用到**）：

| 名字 | shape | 含义 |
|------|-------|------|
| `key` | `[num_tokens, num_kv_heads, head_size]` | 这一步 forward 里所有要写入的 Key 向量，**按 token 排成行**：第 `i` 行就是第 `i` 个 token 的 Key |
| `value` | `[num_tokens, num_kv_heads, head_size]` | 同上，Value 向量 |
| `key_cache` | `[num_blocks, num_kv_heads, head_size / x, block_size, x]` | KV cache 中存 Key 的部分，详见第 3 章 3.4 节 |
| `value_cache` | `[num_blocks, num_kv_heads, head_size, block_size]` | KV cache 中存 Value 的部分，详见第 3 章 3.3 节 |
| `slot_mapping` | `[num_tokens]`，dtype 为 int64 | 第 `i` 个 token 要写到哪个**全局槽位**：`slot_id = block_id × block_size + offset`；`-1` 代表"这是 padding 出来的占位 token，不要写"。`PAD_SLOT_ID` 就是 `-1` 这个魔数 |
| `k_scale` / `v_scale` | `[1]` 或 `[num_kv_heads]` 的 fp32 张量 | KV cache 用 8 位浮点数（fp8）存储时，把原始 16 位浮点数（fp16）缩放到 fp8 用的缩放系数。如果 KV cache 不量化，这两个值直接被 kernel 忽略 |

> `x` 是 vLLM 给 Key cache 内层定义的"向量化粒度"：`x = 16 / sizeof(KV cache 元素)`。fp32 时 `x = 4`，fp16/bf16 时 `x = 8`，fp8 时 `x = 16`。它的作用是让一个"读 / 写指令"刚好凑齐 16 字节（GPU 一条访存指令的最大宽度）。详见第 3 章 3.4 节，或 `名词解释.md` 的「`x`」与「向量化 load」两条。

---

## 6.2 host 端 launcher：`reshape_and_cache`

打开 `csrc/cache_kernels.cu`，定位到 host 端调用入口：

```666:693:vllm/csrc/cache_kernels.cu
void reshape_and_cache(
    torch::Tensor& key,    // [num_tokens, num_heads, head_size]
    torch::Tensor& value,  // [num_tokens, num_heads, head_size]
    torch::Tensor&
        key_cache,  // [num_blocks, num_heads, head_size/x, block_size, x]
    torch::Tensor&
        value_cache,  // [num_blocks, num_heads, head_size, block_size]
    torch::Tensor& slot_mapping,  // [num_tokens]
    const std::string& kv_cache_dtype, torch::Tensor& k_scale,
    torch::Tensor& v_scale) {
  int num_tokens = slot_mapping.size(0);
  int num_heads = key.size(1);
  int head_size = key.size(2);
  int block_size = key_cache.size(3);
  int x = key_cache.size(4);

  int key_stride = key.stride(0);
  int value_stride = value.stride(0);
  int head_div_x = head_size / x;

  dim3 grid(num_tokens);
  dim3 block(std::min(num_heads * head_div_x, 512));
  const at::cuda::OptionalCUDAGuard device_guard(device_of(key));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  DISPATCH_BY_KV_CACHE_DTYPE(key.dtype(), kv_cache_dtype,
                             CALL_RESHAPE_AND_CACHE);
}
```

逐行解读：

1. **从张量 shape 反推 hyperparameter**：`num_tokens`、`num_heads`、`head_size`、`block_size`、`x` 全部从张量的形状 / stride 里取，**不需要外部传**。
2. **`stride(0)` 是什么**：PyTorch 张量的 `stride(0)` 表示"在第 0 维上挪一步要跨多少个元素"。对 `key` 这种形状 `[num_tokens, num_heads, head_size]` 的连续张量，`key.stride(0) == num_heads × head_size`，正好是"一个 token 占的元素数"。kernel 里用它把第 `i` 个 token 的起始指针算出来：`key + i × key_stride`。
3. **grid 维度**：`dim3 grid(num_tokens)` —— 一共开 `num_tokens` 个 CUDA 线程块，**每个 CUDA 线程块负责写一个 token**。
4. **block 维度（CUDA 线程块内开多少线程）**：`dim3 block(std::min(num_heads * head_div_x, 512))`。
   - 理想情况下，每个线程刚好负责一个"head × 16 字节小段"，所以总线程数 = `num_heads × (head_size / x)`。
   - 但 GPU 有硬限制：**一个 CUDA 线程块最多 1024 个线程，性能最佳的常用上限是 512 个**。所以这里用 `std::min(..., 512)` 兜底。
   - 如果真的撞到上限怎么办？kernel 内部会用 `if (h_block_idx >= num_heads * h_block_count) return;` 守卫，没分到活的线程直接退出。但**注意：截断到 512 后，后面的 head 就没人写了**！这是 vLLM 的一个隐藏前提：实际部署的模型必须满足 `num_heads × (head_size / x) ≤ 512`。
   - 一个数值例子：LLaMA-7B 用 GQA 后 `num_kv_heads = 8`，`head_size = 128`，fp16 下 `x = 8`，所以总线程数 = `8 × 16 = 128`，远小于 512，安全。LLaMA-65B 这种 `num_heads = 64` 的极端模型，fp16 下 = `64 × 16 = 1024`，会撞到这个上限 —— vLLM 实际部署时不太会出现，因为大模型基本都用 GQA 把 `num_kv_heads` 砍到很小。
5. **`DISPATCH_BY_KV_CACHE_DTYPE(...)`**：根据 `key.dtype()`（fp16 / bf16 / fp32）和 `kv_cache_dtype`（"auto" / "fp8" / ...）的组合，展开 `CALL_RESHAPE_AND_CACHE` 宏，把模板参数 `<KV_T, CACHE_T, KV_DTYPE>` 实例化好后调用 kernel。这一步可以理解为"模板分发"。

宏 `CALL_RESHAPE_AND_CACHE` 长这样：

```654:664:vllm/csrc/cache_kernels.cu
#define CALL_RESHAPE_AND_CACHE(KV_T, CACHE_T, KV_DTYPE)               \
  vllm::reshape_and_cache_kernel<KV_T, CACHE_T, KV_DTYPE>             \
      <<<grid, block, 0, stream>>>(                                   \
          reinterpret_cast<KV_T*>(key.data_ptr()),                    \
          reinterpret_cast<KV_T*>(value.data_ptr()),                  \
          reinterpret_cast<CACHE_T*>(key_cache.data_ptr()),           \
          reinterpret_cast<CACHE_T*>(value_cache.data_ptr()),         \
          slot_mapping.data_ptr<int64_t>(), key_stride, value_stride, \
          num_heads, head_size, block_size, x,                        \
          reinterpret_cast<const float*>(k_scale.data_ptr()),         \
          reinterpret_cast<const float*>(v_scale.data_ptr()));
```

`<<<grid, block, 0, stream>>>` 是 CUDA 启动 kernel 的语法，三个尖括号里的参数依次是：grid 维度、block 维度、动态共享内存大小（这里 0，本 kernel 不用 shared memory）、CUDA stream（异步执行流）。

---

## 6.3 `reshape_and_cache_kernel` 主体

下面是去掉 fp8 量化分支（量化路径只在最后一步把 fp16 转 fp8 时多一个乘法，不影响主结构）之后的完整源码：

```219:277:vllm/csrc/cache_kernels.cu
template <typename scalar_t, typename cache_t, Fp8KVCacheDataType kv_dt>
__global__ void reshape_and_cache_kernel(
    const scalar_t* __restrict__ key,    // [num_tokens, num_kv_heads, head_size]
    const scalar_t* __restrict__ value,  // [num_tokens, num_kv_heads, head_size]
    cache_t* __restrict__ key_cache,     // [num_blocks, num_kv_heads,
                                         //  head_size / x, block_size, x]
    cache_t* __restrict__ value_cache,   // [num_blocks, num_kv_heads,
                                         //  head_size, block_size]
    const int64_t* __restrict__ slot_mapping,  // [num_tokens]
    const int key_stride, const int value_stride, const int num_heads,
    const int head_size, const int block_size, const int x,
    const float* k_scale, const float* v_scale) {
  // 当前 CUDA 线程块对应的 token 编号（grid.x 就是 num_tokens）
  const int64_t token_idx = blockIdx.x;
  // 这个 token 要写到 KV cache 的哪个全局槽位
  const int64_t slot_idx = slot_mapping[token_idx];
  if (slot_idx < 0) {
    // PAD_SLOT_ID == -1：这是 padding 出来的占位 token / 滑动窗口外的 token，不写
    return;
  }

  // 把全局槽位拆成 (KV block 编号, KV block 内偏移)
  const int64_t block_idx = slot_idx / block_size;
  const int64_t block_offset = slot_idx % block_size;
  // h_block_count = head_size / x，即每个 head 被切成多少个长度为 x 的小段
  const int h_block_count = head_size / x;

  // 当前线程在 CUDA 线程块内的编号
  const int h_block_idx = threadIdx.x;
  if (h_block_idx >= num_heads * h_block_count) {
    // 因为 host 端用 min(..., 512) 截断过线程数，
    // 真正"超出活儿范围"的线程直接退出
    return;
  }

  // 把扁平线程编号 h_block_idx 拆成 (是哪个 head, 该 head 内的第几小段)
  const int head_idx = h_block_idx / h_block_count;
  const int h_block = h_block_idx % h_block_count;

  // 算源指针：在原始 [num_tokens, num_kv_heads, head_size] 里定位
  // 第 token_idx 个 token、第 head_idx 个 head、第 h_block * x 起的连续 x 个元素
  const scalar_t* __restrict__ key_src =
      key + token_idx * key_stride + head_idx * head_size + h_block * x;
  const int64_t src_value_start =
      token_idx * value_stride + head_idx * head_size + h_block * x;

  // 算 Key 的目的指针：5 维 [num_blocks, num_kv_heads, h_block_count, block_size, x]
  // 中第 [block_idx, head_idx, h_block, block_offset, 0..x-1] 的位置
  cache_t* __restrict__ key_dst =
      key_cache + block_idx * num_heads * h_block_count * block_size * x +
      head_idx * h_block_count * block_size * x + h_block * block_size * x +
      block_offset * x;
  // 算 Value 的目的指针：4 维 [num_blocks, num_kv_heads, head_size, block_size]
  // 中第 [block_idx, head_idx, h_block * x .. h_block * x + x - 1, block_offset] 的起始
  const int64_t tgt_value_start =
      block_idx * num_heads * h_block_count * x * block_size +
      head_idx * h_block_count * x * block_size + h_block * x * block_size +
      block_offset;

  // 一次访存指令最多搬 16 字节：fp16 (sizeof=2 字节) 时一次搬 8 个，fp32 (sizeof=4 字节) 时一次搬 4 个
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
}
```

下面把这段代码拆成 6 个 Step 一步一步讲。

### Step 1：定位"我是哪个 token、写到哪个槽位"

```cpp
const int64_t token_idx = blockIdx.x;
const int64_t slot_idx = slot_mapping[token_idx];
if (slot_idx < 0) {
  return;
}
```

每个 CUDA 线程块的 `blockIdx.x` 就是该 CUDA 线程块负责的 token 在本次 batch 里的编号。

`slot_mapping[token_idx]` 拿到该 token 要写入 KV cache 的全局槽位号。`-1` 是约定的 `PAD_SLOT_ID`，下面这两种情况下会出现：

1. **CUDA Graph padding**：vLLM 为了让 CUDA Graph 复用，会把每个 batch 的实际 token 数 padding 到一个固定值，padding 出来的"假 token"分不到槽位，写 `-1`；
2. **滑动窗口注意力（sliding window）**：超出窗口的 token 不再需要参与后续 attention，也写 `-1`。

只要遇到这两种情况，整个 CUDA 线程块直接 `return`，KV cache 完全不动。

> 第 5 章 5.6 节专门讲了 `slot_mapping` 是怎么算出来的；这里只用知道它的语义就够了。

### Step 2：把 slot id 拆成「KV block 编号 + KV block 内偏移」

```cpp
const int64_t block_idx = slot_idx / block_size;
const int64_t block_offset = slot_idx % block_size;
```

回忆"分页"的术语：

- `block_idx`：物理 KV block 编号（页号），范围 `[0, num_blocks)`；
- `block_offset`：在这个 KV block 内的偏移（页内偏移），范围 `[0, block_size)`。

直观示意（`block_size = 16`）：

```text
                  全局 slot id 轴 →
slot:    ... 30  31 │ 32  33  34  35    ... 47 │ 48  49 ...
                    │                          │
block_idx:    1     │ 2 (整除商)               │ 3
block_offset: 14 15 │  0   1   2   3  ... 15   │  0   1
                    └────── 一个 KV block ─────┘
```

### Step 3：把 `head_size` 维拆成 `(head_idx, h_block, x)`

```cpp
const int h_block_count = head_size / x;
const int h_block_idx = threadIdx.x;
if (h_block_idx >= num_heads * h_block_count) return;
const int head_idx = h_block_idx / h_block_count;
const int h_block  = h_block_idx % h_block_count;
```

`threadIdx.x` 是该线程在 CUDA 线程块内的编号，取值范围 `[0, blockDim.x)`，理想情况下等于 `[0, num_heads × h_block_count)`。每个线程要负责的是：

> **某一个 head 内的某一段长度为 `x` 的小段**。

举一个具体例子（fp16 + LLaMA 风格 GQA：`num_heads = 8`, `head_size = 128`, `x = 8`）：

```text
h_block_count = head_size / x = 128 / 8 = 16     # 一个 head 被切成 16 个长度为 8 的小段
总线程数      = num_heads × h_block_count = 8 × 16 = 128

threadIdx.x = 0   → head_idx = 0, h_block = 0    # 写 head 0 的第 0 段（元素 0..7）
threadIdx.x = 1   → head_idx = 0, h_block = 1    # 写 head 0 的第 1 段（元素 8..15）
...
threadIdx.x = 15  → head_idx = 0, h_block = 15   # 写 head 0 的最后一段（元素 120..127）
threadIdx.x = 16  → head_idx = 1, h_block = 0    # 写 head 1 的第 0 段
...
threadIdx.x = 127 → head_idx = 7, h_block = 15   # 写 head 7 的最后一段
```

图示（仍用 `num_heads = 8`, `head_size = 128`, `x = 8`）：

```text
head_size 维（共 128 个元素）：

         h_block=0   h_block=1   h_block=2          h_block=15
        ┌─────────┬─────────┬─────────┬─ ... ─┬─────────┐
head 0  │ 0..7    │ 8..15   │ 16..23  │       │ 120..127│  ← thread 0,1,2,...,15
        ├─────────┼─────────┼─────────┼─ ... ─┼─────────┤
head 1  │ 0..7    │ 8..15   │ 16..23  │       │ 120..127│  ← thread 16,17,...,31
        ├─────────┼─────────┼─────────┼─ ... ─┼─────────┤
 ...
        ├─────────┼─────────┼─────────┼─ ... ─┼─────────┤
head 7  │ 0..7    │ 8..15   │ 16..23  │       │ 120..127│  ← thread 112,...,127
        └─────────┴─────────┴─────────┴─ ... ─┴─────────┘
              ↑
        每个小段 x = 8 个元素，刚好 16 字节，一条访存指令搞定
```

### Step 4：算源指针、目的指针

**源指针（`key` 张量内）**：第 `token_idx` 个 token、第 `head_idx` 个 head、起始位置是 `h_block × x`：

```cpp
key_src = key + token_idx * key_stride + head_idx * head_size + h_block * x;
```

`key_stride` 就是 host 端传进来的 `key.stride(0) = num_heads × head_size`，含义是"跨过一个 token 占多少元素"。

**目的指针（`key_cache` 五维张量内）**：要写到 `key_cache[block_idx, head_idx, h_block, block_offset, 0..x-1]`。把每一维的 stride 累加起来：

```cpp
key_dst = key_cache
        + block_idx     * (num_heads * h_block_count * block_size * x)   // 跨 KV block
        + head_idx      * (h_block_count * block_size * x)               // 跨 head
        + h_block       * (block_size * x)                               // 跨小段
        + block_offset  * x;                                             // 跨页内 token
```

> **重要细节**：`block_offset × x` 在最末尾，不在最里层。
>
> 因为 `key_cache` 五维形状是 `[num_blocks, num_kv_heads, head_size / x, block_size, x]`，**最内层是 `x`**。在最内层向前走，是同一个 token、同一个小段内的下一个元素；在倒数第二层（`block_size`）走，才是跳到"同一小段、同一 head、下一个页内 token"。
>
> 也就是说：**KV cache 里相邻 `x` 个元素属于同一个 token 的同一段**，所以一次 16 字节向量化写入就能把这 `x` 个元素一并搞定。

### Step 5：把 Key 拷过去（向量化）

```cpp
constexpr int VEC_SIZE = (sizeof(scalar_t) == 2) ? 8 : 4;
// ... 略 ...
vectorize_with_alignment<VEC_SIZE>(key_src, key_dst, x, 0, 1, k_op);
```

`VEC_SIZE` 的取法：

| 元素类型 | `sizeof` (字节) | `VEC_SIZE` | 一条指令搬多少字节 |
|---------|---------|-----------|--------|
| fp16 / bf16 | 2 | 8 | `8 × 2 = 16` 字节 |
| fp32 | 4 | 4 | `4 × 4 = 16` 字节 |

不管数据类型是哪种，**一条向量化指令搬走的总字节数都凑齐 16 字节**，刚好打满 GPU 一条访存指令的最大宽度（128 bit / 16 字节）。这就是 `x` 这个看起来很别扭的拆分能存在的根本原因。

`vectorize_with_alignment` 是 vLLM 自己写的工具函数，参数依次是：

- `key_src`、`key_dst`：源、目的指针；
- `x`：要搬多少个元素（也就是这个小段的长度）；
- `0`、`1`：起始偏移和步长（这里就是从头开始、每个线程独立干各自的小段，不需要分摊）；
- `k_op`：搬运过程中要做的操作。无量化时就是简单的 `dst = static_cast<cache_t>(src)`；fp8 量化时是 `dst = (cache_t)(src * k_scale)`。

> **fp16 + `x = 8` 的情形**：`x` 个元素 = `8 × 2 = 16` 字节，**正好 1 条向量化指令一次性搞定**整个小段，效率最高。

### Step 6：把 Value 拷过去（不能向量化）

```cpp
const int64_t tgt_value_start =
    block_idx * num_heads * h_block_count * x * block_size +
    head_idx  * h_block_count * x * block_size +
    h_block   * x * block_size +
    block_offset;        // ← 注意这里没有 *x

#pragma unroll
for (int i = 0; i < x; i++) {
  v_op(value_dst[i * block_size], value_src[i]);
}
```

`value_cache` 形状是 `[num_blocks, num_kv_heads, head_size, block_size]`，**最内层是 `block_size`**，不像 Key cache 一样把 `head_size` 拆成 `(head_size / x, x)`。所以：

- 在最内层走一步 → 跳到"同一 head、同一 head_size 维分量、下一个页内 token"；
- 在倒数第二层走一步 → 跳到"同一 head、下一个 head_size 分量"，跨度恰好是 `block_size`。

我们这个线程要写的 `x` 个元素**全部属于同一个 token、同一个 head 内的相邻 `x` 个 head_size 分量**，所以它们在 `value_cache` 里的下标是：

```text
[block_idx, head_idx, h_block * x + 0, block_offset]  ← value_dst[0]
[block_idx, head_idx, h_block * x + 1, block_offset]  ← value_dst[block_size]
[block_idx, head_idx, h_block * x + 2, block_offset]  ← value_dst[2 * block_size]
...
[block_idx, head_idx, h_block * x + x-1, block_offset]← value_dst[(x-1) * block_size]
```

每两个相邻元素之间隔了 `block_size` 个元素 —— **不连续，不能用向量化指令**，只能老老实实写一个 `for i in 0..x` 循环，每次写一个元素。`#pragma unroll` 让编译器把这个循环全部展开，避免循环分支开销。

图示对比 Key 和 Value 的写法：

```text
源张量（同一个 token、同一个 head 内的 x 个连续元素）：
                       value_src[0..x-1]
                    ┌───┬───┬───┬─...─┬───┐
                    │ 0 │ 1 │ 2 │     │x-1│  ← 内存里连续摆放
                    └───┴───┴───┴─...─┴───┘

写入 Key cache（最内层是 x）：

                    key_dst[0..x-1]
                    ┌───┬───┬───┬─...─┬───┐
                    │ 0 │ 1 │ 2 │     │x-1│  ← 目的地也连续！1 条向量化指令搞定
                    └───┴───┴───┴─...─┴───┘

写入 Value cache（最内层是 block_size，每两个写入点隔 block_size 个元素）：

                    │←─ block_size ─→│←─ block_size ─→│
       value_dst[ 0]│value_dst[bs]   │value_dst[2*bs] │ ... value_dst[(x-1)*bs]
       ┌───────────┬┬───────────────┬┬───────────────┬┬─ ...
       │  写 i=0   ││  写 i=1       ││   写 i=2      ││
       └───────────┴┴───────────────┴┴───────────────┴┴─ ...
                  ↑               ↑               ↑
               跳 block_size    跳 block_size    跳 block_size
```

**为什么 vLLM 不像 Key 一样把 Value cache 也设计成"对齐 16 字节"？**

> 答：因为**写**只发生一次（这个 token 的 KV 算出来后存进去），但**读**会发生很多次（decode 阶段每生成一个新 token，整条历史 KV 都要被读一次参与 attention）。所以 vLLM 优化的重点是 attention kernel 里**读 V** 的访存模式 —— 详见第 3 章 3.3 节解释 V cache 为什么要做"`head_size × block_size`"这种转置布局。把 V 写得稍微不连续无所谓：**反正每个 token 只会被写一次，但会被读无数次**。

---

## 6.4 FlashAttention 友好的版本：`reshape_and_cache_flash_kernel`

vLLM v1 引擎的主路径默认走 FlashAttention，因此 KV cache 的真实布局并不是上面那种五维的，而是 FlashAttention 习惯的两种之一：

- **NHD 布局**：`[num_blocks, block_size, num_kv_heads, head_size]`（**N**um_blocks, **H**eads, **D**im 这种叫法对应"num_kv_heads 与 head_size 紧挨在最内层"，head_size 维是连续的）；
- **HND 布局**：`[num_blocks, num_kv_heads, block_size, head_size]`（Heads 与 Dim 之间隔了 block_size，每个 head 内 head_size 维仍然连续）。

> 这两个名字是 FlashAttention 社区的约定。NHD 中的 N 既不是 `num_blocks` 也不是 `num_kv_heads`，而是序列长度，业内常这么写；HND 同理。读者只需要记住：**两种布局下，每个 head 内的 `head_size` 维都是连续的**，所以一行 `head_size` 个元素可以一条向量化指令拷完。

完整源码：

```279:365:vllm/csrc/cache_kernels.cu
template <typename scalar_t, typename cache_t, Fp8KVCacheDataType kv_dt>
__global__ void reshape_and_cache_flash_kernel(
    const scalar_t* __restrict__ key,    // [num_tokens, num_kv_heads, head_size]
    const scalar_t* __restrict__ value,  // [num_tokens, num_kv_heads, head_size]
    cache_t* __restrict__ key_cache,     // NHD 布局: [num_blocks, block_size,
                                         //           num_kv_heads, head_size]
                                         // HND 布局: [num_blocks, num_kv_heads,
                                         //           block_size, head_size]
    cache_t* __restrict__ value_cache,   // 同上
    const int64_t* __restrict__ slot_mapping,  // [num_tokens]
    const int64_t block_stride, const int64_t page_stride,
    const int64_t head_stride, const int64_t key_stride,
    const int64_t value_stride, const int num_heads, const int head_size,
    const int block_size, const float* k_scale, const float* v_scale,
    const int kv_scale_stride) {
  const int64_t token_idx = blockIdx.x;
  const int64_t slot_idx = slot_mapping[token_idx];
  // 注意：slot_idx 可能是 -1（padding 出来的占位 token）
  if (slot_idx < 0) {
    return;
  }
  const int64_t block_idx = slot_idx / block_size;
  const int64_t block_offset = slot_idx % block_size;
  const int n_elems = num_heads * head_size;

  // 该 token 在源张量中那一整行的起始指针
  const scalar_t* __restrict__ key_src = key + token_idx * key_stride;
  const scalar_t* __restrict__ value_src = value + token_idx * value_stride;

  // 该 token 在 KV cache 中那一整行的起始指针
  cache_t* __restrict__ key_dst =
      key_cache + block_idx * block_stride + block_offset * page_stride;
  cache_t* __restrict__ value_dst =
      value_cache + block_idx * block_stride + block_offset * page_stride;

  // NHD 布局下，head 维和 head_size 维紧挨着，整行 num_heads × head_size 个元素是连续的
  const bool is_contiguous_heads = (head_stride == head_size);

  constexpr int VEC_SIZE = (sizeof(scalar_t) == 2) ? 8 : 4;

  if (is_contiguous_heads && kv_scale_stride == 0) {
    // 快速路径：NHD 布局 + 全局共享一个 scale（k_scale / v_scale 的 shape 是 [1]）
    // 直接把整行 n_elems = num_heads * head_size 个元素一次性向量化拷过去
    float k_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *k_scale;
    float v_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *v_scale;

    CopyWithScaleOp<cache_t, scalar_t, kv_dt> k_op{k_scale_val};
    CopyWithScaleOp<cache_t, scalar_t, kv_dt> v_op{v_scale_val};

    // CUDA 线程块内 blockDim.x 个线程协作搬整行：第 i 个线程从 threadIdx.x 起每隔 blockDim.x 取一个
    vectorize_with_alignment<VEC_SIZE>(key_src, key_dst, n_elems, threadIdx.x,
                                       blockDim.x, k_op);
    vectorize_with_alignment<VEC_SIZE>(value_src, value_dst, n_elems,
                                       threadIdx.x, blockDim.x, v_op);
  } else {
    // 慢速路径：HND 布局（head 之间被 block_size 隔开），或者每个 head 一个独立 scale
    // 思路：每个 warp 负责一个 head；warp 内 32 个线程协作搬这个 head 的 head_size 个连续元素
    const int lane = threadIdx.x & 31;     // warp 内的 lane 编号 0..31
    const int warp_id = threadIdx.x >> 5;  // 该线程属于 CUDA 线程块内第几个 warp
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

      // warp 内 32 个线程协作搬这个 head 的 head_size 个元素
      vectorize_with_alignment<VEC_SIZE>(k_src_h, k_dst_h, head_size, lane, 32,
                                         k_op);

      vectorize_with_alignment<VEC_SIZE>(v_src_h, v_dst_h, head_size, lane, 32,
                                         v_op);
    }
  }
}
```

整体逻辑比 6.3 的"五维版本"简单不少：

1. **Step 1、2 完全一样**：用 `slot_mapping[token_idx]` 拆出 `(block_idx, block_offset)`，遇到 `-1` 直接 `return`。
2. **不再拆 head_size**：因为 NHD / HND 两种布局下，每个 head 内的 `head_size` 维都是连续的 —— 直接把整段 `head_size` 个元素一次性搬就行，不用搞"小段 × 大段"那套。
3. **两条路径**：
   - **快速路径（NHD + 全局共享 scale）**：把整行 `num_heads × head_size` 个元素当作一个连续段，CUDA 线程块内所有线程并发搬运（第 `i` 个线程从下标 `i` 开始，每次跳 `blockDim.x`）。
   - **慢速路径（HND，或每个 head 一个独立 scale）**：head 之间在内存里不挨着，所以**改成"一个 warp 一个 head"**：32 个线程一组，每组负责一个 head 的 `head_size` 个连续元素。
4. **warp / lane 的概念**：`warp` 是 GPU 硬件调度的最小单位，**每 32 个连续线程组成一个 warp**。`lane` 是该线程在 warp 内的编号（0~31）。`threadIdx.x & 31` 等价于 `threadIdx.x % 32`，`threadIdx.x >> 5` 等价于 `threadIdx.x / 32`，但位运算更快。详见 `名词解释.md` 的「warp」「lane」两条。

---

## 6.5 一图小结

```text
            输入（forward 算出来的）
            ────────────────────────────
            key.shape   = [num_tokens, num_kv_heads, head_size]   ← 按 token 排成行
            value.shape = [num_tokens, num_kv_heads, head_size]
            slot_mapping.shape = [num_tokens]      （第 5 章算出，-1 = padding）

                           │
                           ▼
                ┌───────────────────────────────────────┐
                │  reshape_and_cache(_flash)_kernel     │
                │                                       │
                │  grid:  (num_tokens,)                 │  每个 CUDA 线程块一个 token
                │  block: min(num_heads × h_blk, 512)   │  每个线程一段（16 字节）
                │                                       │
                │  for each token:                      │
                │     slot = slot_mapping[token_idx]    │
                │     if slot < 0: return               │  PAD_SLOT_ID = -1
                │     block_idx    = slot / block_size  │
                │     block_offset = slot % block_size  │
                │     write key  → key_cache[block_idx, head_idx, h_block, block_offset, 0..x-1]
                │     write val  → value_cache[block_idx, head_idx, h_block*x..h_block*x+x-1, block_offset]
                └───────────────────────────────────────┘
                           │
                           ▼
            输出（写到 KV cache 显存）
            ────────────────────────────
            6.3 主 kernel（旧布局）：
              key_cache.shape   = [num_blocks, num_kv_heads, head_size / x, block_size, x]
              value_cache.shape = [num_blocks, num_kv_heads, head_size, block_size]

            6.4 flash kernel（v1 主路径用）：
              NHD: key_cache = value_cache = [num_blocks, block_size, num_kv_heads, head_size]
              HND: key_cache = value_cache = [num_blocks, num_kv_heads, block_size, head_size]
```

至此 KV cache 已经写好。下一章就是「读」KV cache 参与 attention 计算 —— `paged_attention_v1_kernel` / `paged_attention_v2_kernel`。
