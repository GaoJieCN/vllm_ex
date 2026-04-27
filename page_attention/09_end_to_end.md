# 第 9 章：端到端走一遍

> 用上面所有零件，串一条完整路径：从 `LLM.generate` 到 GPU 上算出第一个 decode 步的输出。

我们用 vLLM 自带 example：

```1:35:vllm/examples/basic/offline_inference/basic.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm import LLM, SamplingParams

# Sample prompts.
prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]
# Create a sampling params object.
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)


def main():
    # Create an LLM.
    llm = LLM(model="facebook/opt-125m")
    # Generate texts from the prompts.
    # The output is a list of RequestOutput objects
    # that contain the prompt, generated text, and other information.
    outputs = llm.generate(prompts, sampling_params)
    ...
```

—— 4 条 prompt，各 5 ~ 7 token。OPT-125M 用 fp16，假设 `block_size = 16`。

---

## Stage 0：引擎启动

1. `LLM(model="facebook/opt-125m")` 构造引擎；
2. 引擎内部跑一轮 "memory profiling"：尝试在 GPU 上分一块尽可能大的 KV cache 张量，比如能装下 `num_blocks = 60000` 个 block；
3. 创建 `BlockPool(num_gpu_blocks=60000)`，里面 60000 个 `KVCacheBlock` 都进 free queue；
4. 创建 `KVCacheManager(...)` 包装一下；
5. worker 端创建 `MultiGroupBlockTable`，分配 `[max_num_reqs=256, max_num_blocks_per_req=...]` 的 block_table tensor 在 GPU 上；
6. 注册 attention backend（默认 FlashAttention）。

---

## Stage 1：调用 `generate` —— 调度第 1 步（prefill）

`llm.generate(prompts)` 把 4 条 prompt 包成 4 个 `Request` 喂给 Scheduler。

第 1 个 step：

```
[Scheduler.schedule()]
for req in waiting_queue:
    # 1. 算 prefix cache 命中
    computed_blocks, num_cached_tokens = kv_cache_manager.get_computed_blocks(req)
    # 第一个请求，啥也没缓存，命中 0
    
    # 2. 计算需要分配多少 block
    num_new_tokens = req.num_prompt_tokens   # 比如 5
    
    # 3. 分配
    new_blocks = kv_cache_manager.allocate_slots(req, num_new_tokens)
    # 比如返回 [KVCacheBlock(block_id=1)]，因为 5 < 16，一个 block 就够
```

4 条 prompt 各拿 1 个 block：req_0→block 1, req_1→block 2, req_2→block 3, req_3→block 4（block 0 是 null block）。

`BlockPool.free_block_queue` 现在还剩 60000 - 1 (null) - 4 = 59995 个 free block。

每个 request 内部记录：`block_table = [block_id]`。

---

## Stage 2：worker 跑 prefill forward

调度结果传到 worker（GPU 那边）：

### 2.1 更新 block_table tensor

```python
for i, req in enumerate(scheduled_reqs):
    block_table.append_row(req.new_block_ids, row_idx=i)
block_table.commit_block_table(num_reqs=4)   # CPU buffer → GPU
```

GPU 上的 `block_table.gpu` 现在长这样：

```
row 0: [1, 0, 0, ...]      ← req_0 的页表
row 1: [2, 0, 0, ...]      ← req_1 的页表
row 2: [3, 0, 0, ...]
row 3: [4, 0, 0, ...]
```

### 2.2 `compute_slot_mapping`

输入：

- `query_start_loc = [0, 5, 12, 17, 24]`（4 条 prompt token 数累加）
- `positions = [0,1,2,3,4, 0,1,2,3,4,5,6, 0,1,2,3,4, 0,1,2,3,4,5,6]`（每 token 在自己序列内的位置）

`_compute_slot_mapping_kernel`（Triton kernel，见第 5 章）算出 24 个 token 各自的 slot_id：

```
req_0 token 0..4   → slot 1*16+0..4   = 16, 17, 18, 19, 20
req_1 token 0..6   → slot 2*16+0..6   = 32, 33, ..., 38
req_2 token 0..4   → slot 3*16+0..4   = 48, 49, ..., 52
req_3 token 0..6   → slot 4*16+0..6   = 64, 65, ..., 70
```

### 2.3 模型 forward

OPT-125M 有 12 层 transformer。每一层走类似流程：

```python
# 1. QKV projection
qkv = self.qkv_proj(hidden_states)   # [num_tokens, 3 * num_heads * head_size]
q, k, v = split(qkv)

# 2. 写 KV cache
reshape_and_cache_flash(
    k, v,
    self.kv_cache[layer_id, 0],     # key_cache
    self.kv_cache[layer_id, 1],     # value_cache
    slot_mapping,
    ...
)

# 3. attention
output = flash_attn_varlen_func(
    q, key_cache, value_cache,
    cu_seqlens_q=query_start_loc,
    seqused_k=seq_lens,             # [5, 7, 5, 7]
    block_table=block_table_gpu,
    causal=True,
    ...
)

# 4. output projection
hidden_states = self.o_proj(output)
```

第 2 步对应第 6 章的 `reshape_and_cache_kernel`（这里实际跑的是 flash 变体 `reshape_and_cache_flash_kernel`）：**每个 token 一个 CUDA 线程块**（thread block，注意不是 KV block），按 slot_id 写到 `key_cache / value_cache` 里。

第 3 步用了 FlashAttention 的 paged 接口（不是 `paged_attention_v1_kernel` / `paged_attention_v2_kernel`）。但思想完全等价：传入 `block_table` 和 `seqused_k`，FA 内部按 KV block 找 K/V，做 attention。

> 这次是 prefill：对每条序列，**所有 token 同时作为 query 出现**，FA 会用 `causal=True` 让 token i 只看到 token 0..i，输出对每个 token 都是 head_size 维向量。

---

## Stage 3：采样 + 第 2 步（decode）

prefill 之后，每条 request 各得到 1 个新 token（从 logits 经 sampling 得到），加进 `output_token_ids`。

第 2 步：scheduler 看到 4 个 running request，每个要再生成 1 个 token：

```python
for req in running_queue:
    # 1. 检查现在的 block_table 够不够装新 token
    #    req_0 现在已经有 5 个 token，又加 1 → 6 个 token，1 个 block (16 槽位) 够
    #    所以 allocate_slots 返回的 new_blocks = []  （没新分）
    new_blocks = kv_cache_manager.allocate_slots(req, num_new_tokens=1)
```

worker 端：

- block_table 没新增（new_blocks 都是空），但 `compute_slot_mapping` 还是要算这个 step 4 个新 token 的 slot：

```
req_0 第 5 个 token → block 1 槽位 5 → slot 21
req_1 第 7 个 token → block 2 槽位 7 → slot 39
req_2 第 5 个 token → block 3 槽位 5 → slot 53
req_3 第 7 个 token → block 4 槽位 7 → slot 71
```

- forward：注意 decode 时每条 request 只贡献 1 个 query，但 attention 时要看到完整的 K/V（5/7/5/7 个）。

```python
# query.shape = [4, num_heads, head_size]
# (因为 4 个 request 各 1 个 query token)
output = flash_attn_varlen_func(
    q, key_cache, value_cache,
    cu_seqlens_q=[0,1,2,3,4],
    seqused_k=[6, 8, 6, 8],          # 加上新写入的 token
    block_table=block_table_gpu,
    causal=True,
    ...
)
```

FA 内部：

- 每条 query 1 个 token，要去 KV cache 里把那条序列的所有 K/V 读出来；
- 物理位置在哪？通过 `block_table` 查；
- 取数 → softmax(QK)V → 输出。

输出 shape `[4, num_heads, head_size]`，4 个 token 各 1 个 head_size 向量。

---

## Stage 4：长一点的请求 —— 第 17 步

假设 req_0 已经生成到第 17 个 token。它需要写到 token index 17 = `block_id * 16 + 1`。但 req_0 的 block_table 当前只有 `[1]`，最多支持到 token 15。

所以这次 `allocate_slots(req_0, 1)` 会调用 `BlockPool.get_new_blocks(1)`，从 free queue 头部 pop 一个 block 出来，比如 `block_id = 12345`。

block_table 更新：`[1, 12345]`。

`slot_mapping` 这次给 req_0 算的就是 `12345 * 16 + 0`。

之后所有 attention 涉及 req_0 时，FlashAttention kernel / `paged_attention_v1_kernel` / `paged_attention_v2_kernel` 看到 `block_table[req_0_row] = [1, 12345, 0, 0, ...]`，按 KV block 查找 → 完全无感知 token 17 跑到了哪个物理位置。

---

## Stage 5：req_0 结束 / 被抢占

req_0 完成生成后，scheduler 调用 `kv_cache_manager.free(req_0)`：

1. 把 `[block 1, block 12345]` 反序传给 `BlockPool.free_blocks([12345, 1])`；
2. 每个 block ref_cnt -= 1；
3. ref_cnt == 0 的进 free queue 队尾。

但**这两个 block 此时还没被覆盖**——它们的 `_block_hash` 仍然在 `cached_block_hash_to_block` 里。如果新的 request 进来，它的前缀和 req_0 一样，`get_computed_blocks` 就会找到这俩 block，`touch()` 重新拉回，**省下整个 prefill**。这就是 prefix caching 自动生效。

---

## 全景图

```
LLM.generate
   │
   ▼
┌──────────────── Engine Loop ────────────────┐
│ Scheduler.schedule()                         │
│   ├─ KVCacheManager.get_computed_blocks      │←─ prefix cache 命中
│   ├─ KVCacheManager.allocate_slots           │
│   │     ├─ BlockPool.get_new_blocks          │
│   │     │     └─ FreeKVCacheBlockQueue.popleft_n
│   │     └─ touch / cache_full_blocks         │
│   └─ 把 (req, new_block_ids) 给 worker       │
│                                              │
│ Worker forward()                             │
│   ├─ block_table.append_row + commit         │
│   ├─ block_table.compute_slot_mapping        │←  Triton kernel _compute_slot_mapping_kernel
│   ├─ for layer in model:                     │
│   │     ├─ qkv_proj                          │
│   │     ├─ reshape_and_cache_flash           │←  CUDA kernel reshape_and_cache_flash_kernel (第6章)
│   │     └─ flash_attn_varlen_func / paged_v1│←  FlashAttention kernel 或 paged_attention_v1/v2_kernel (第7,8章)
│   └─ sample tokens                           │
│                                              │
│ KVCacheManager.free(req)                     │←  请求结束
└──────────────────────────────────────────────┘
```

---

## 你现在应该清楚的事

1. **PagedAttention 不是一个 kernel**，而是一整套"分页管理 + 索引读取"的体系，从 Python 层调度到 GPU 上的 CUDA / Triton kernel 都贯穿。

2. **block_table 是 Python 端 KVCacheBlock 列表的镜像**，最终在 GPU 上是一个二维 int32 张量。

3. **slot_mapping 是 prefill / decode 写入 KV cache 必经的"逻辑→物理"翻译**，用 Triton kernel `_compute_slot_mapping_kernel` 在 GPU 上批量算。

4. **`reshape_and_cache_kernel` 把 K、V 散播到 KV block pool**，因为 K cache 有 `head_size/x, x` 拆分，写入指针计算稍显复杂；V 直接按行写。

5. **`paged_attention_v1_kernel`**：单 CUDA kernel 调用 + shared memory 装下整个序列的 logits，简单但长序列内存压力大。

6. **`paged_attention_v2_kernel` + `paged_attention_v2_reduce_kernel`**：把序列切 partition，每个 partition 内部做局部 softmax 写到 tmp_out，再由 `paged_attention_v2_reduce_kernel` 用 max-trick 把所有 partition 合成最终输出（数学上等价 FlashAttention 在线 softmax）。

7. **prefix caching 不需要任何 GPU kernel 改一行**：完全在 BlockPool 的 hash 表 + ref_cnt 上完成，是分页自然涌现的能力。

至此，对 vLLM PagedAttention 的源码级理解就完整了。希望本系列对你有帮助 :)

> 如果想接着挖：
>
> - **`vllm/v1/core/kv_cache_coordinator.py`**：多 KV cache group（混合 attention 类型）的协调；
> - **`vllm/v1/core/single_type_kv_cache_manager.py`**：单一类型（full / sliding window / Mamba）的 manager；
> - **`vllm/v1/attention/backends/flash_attn.py`**：FlashAttention backend 的完整 forward；
> - **`csrc/attention/mla/`**：DeepSeek-V2 用的 Multi-head Latent Attention 的 paged 版；
> - **`vllm/v1/attention/ops/triton_unified_attention.py`**：用 Triton 写的统一 attention kernel，作为 CUDA kernel 的纯 Python 替代。
