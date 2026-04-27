# 第 5 章：Worker 端的页表实体 —— `BlockTable` 与 `slot_mapping`

> 上一章我们看到：调度器分配的结果是一些 `KVCacheBlock` 对象（Python 端）。
> 这一章看这些对象怎么变成 GPU 上的两个张量：`block_table`（页表）和 `slot_mapping`（每个 token 的物理槽位）。
>
> 主角文件：`vllm/v1/worker/block_table.py`

## 5.1 `BlockTable` 类做了什么

```18:73:vllm/vllm/v1/worker/block_table.py
class BlockTable:
    def __init__(
        self,
        block_size: int,
        max_num_reqs: int,
        max_num_blocks_per_req: int,
        max_num_batched_tokens: int,
        pin_memory: bool,
        device: torch.device,
        kernel_block_size: int,
        cp_kv_cache_interleave_size: int,
    ):
        ...
        self.block_table = self._make_buffer(
            self.max_num_reqs, self.max_num_blocks_per_req, dtype=torch.int32
        )
        self.num_blocks_per_row = np.zeros(max_num_reqs, dtype=np.int32)

        self.slot_mapping = self._make_buffer(
            self.max_num_batched_tokens, dtype=torch.int64
        )
```

可以看到三个核心 buffer：

| 字段 | 形状 | 含义 |
|------|------|------|
| `self.block_table` | `[max_num_reqs, max_num_blocks_per_req]` int32 | **GPU 上的"页表"**，每行存一个序列的 block_id 列表 |
| `self.num_blocks_per_row` | `[max_num_reqs]` int32（CPU） | 每条序列当前有多少个 block |
| `self.slot_mapping` | `[max_num_batched_tokens]` int64 | 这一步 batch 里每个 token 要写到 KV cache 的哪个全局槽位 |

`_make_buffer` 返回一个 `CpuGpuBuffer`，它内部维护一对 `cpu`/`gpu` tensor 与一个 numpy 视图，CPU 上写、需要时 `copy_to_gpu()` 拷过去。这种"先在 CPU 算好再批量上传"的模式是 vLLM 在每个 step 里反复使用的优化技巧。

---

## 5.2 写入页表：`append_row`

最常见的调用路径是「这条 request 又拿到 `[34, 89]` 两个新 block，请加到它的 block_table 里」。

```102:118:vllm/vllm/v1/worker/block_table.py
    def append_row(
        self,
        block_ids: list[int],
        row_idx: int,
    ) -> None:
        if not block_ids:
            return

        if self.use_hybrid_blocks:
            block_ids = self.map_to_kernel_blocks(
                np.array(block_ids), self.blocks_per_kv_block, self._kernel_block_arange
            )

        num_blocks = len(block_ids)
        start = self.num_blocks_per_row[row_idx]
        self.num_blocks_per_row[row_idx] += num_blocks
        self.block_table.np[row_idx, start : start + num_blocks] = block_ids
```

简单粗暴：

- 取出 `row_idx` 行已有的 block 数量 `start`；
- 在 `[start, start + num_blocks)` 这段位置写新分到的 block_ids；
- 更新计数。

这就完成了"在第 `row_idx` 个序列的页表后面追加几页"。

> `use_hybrid_blocks` 的细节：当 KV manager 用 32-token KV block，但 attention kernel 只支持 16-token KV block 时，需要把每个 manager 端 KV block 拆成 2 个 kernel 端 KV block（id 翻倍 + 偏移）。这是 vLLM 对不同 backend 的兼容层。普通情况 `block_size == kernel_block_size`，可以忽略。
>
> ⚠️ 注意这一段里的"block"全部都是 **KV block**（vLLM 的 KV cache 分页单位），跟 CUDA 编程里的 thread block（CUDA 线程块）是完全不同的东西。后续涉及 GPU 编程的小节会显式区分。

---

## 5.3 算 `slot_mapping`：每个 token 写到哪？

回忆第 2 章给的公式：

```python
slot_mapping[i] = block_table[seq_of_i][i // block_size] * block_size + (i % block_size)
```

这一步如果用 Python 算，每个 step 几千到几万个 token，每个都查一次表，开销很大。所以 vLLM 写了一个 **Triton kernel `_compute_slot_mapping_kernel`** 来在 GPU 上并行算：

```141:165:vllm/vllm/v1/worker/block_table.py
    def compute_slot_mapping(
        self,
        num_reqs: int,
        query_start_loc: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        num_tokens = positions.shape[0]
        total_cp_world_size = self.pcp_world_size * self.dcp_world_size
        total_cp_rank = self.pcp_rank * self.dcp_world_size + self.dcp_rank
        _compute_slot_mapping_kernel[(num_reqs + 1,)](
            num_tokens,
            self.max_num_batched_tokens,
            query_start_loc,
            positions,
            self.block_table.gpu,
            self.block_table.gpu.stride(0),
            self.block_size,
            self.slot_mapping.gpu,
            ...
        )
```

输入：

- `query_start_loc`：长度 `num_reqs+1`，第 i 个序列在 batch 里 token 的起止下标。比如 `[0, 5, 12, 12, 20]` 表示 4 个序列，分别贡献 5、7、0、8 个 token；
- `positions`：每个 token 的"在它自己序列中的逻辑位置"（重要！可能是 prefill 里的 0..N-1，也可能是 decode 里的 N）；
- `block_table.gpu`：上面写好的页表；
- 输出 `slot_mapping.gpu`。

`_compute_slot_mapping_kernel` 的 Triton 实现：

```318:373:vllm/vllm/v1/worker/block_table.py
@triton.jit
def _compute_slot_mapping_kernel(
    num_tokens,
    max_num_tokens,
    query_start_loc_ptr,  # [num_reqs + 1], int32
    positions_ptr,  # [num_tokens], int64
    block_table_ptr,  # [max_num_reqs, max_num_blocks_per_req], int32 (flat)
    block_table_stride,  # max_num_blocks_per_req
    block_size,
    slot_mapping_ptr,  # [max_num_tokens], int64
    TOTAL_CP_WORLD_SIZE: tl.constexpr,
    TOTAL_CP_RANK: tl.constexpr,
    CP_KV_CACHE_INTERLEAVE_SIZE: tl.constexpr,
    PAD_ID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)

    if req_idx == tl.num_programs(0) - 1:
        # Pad remaining slots for CUDA graph compatibility.
        for i in range(num_tokens, max_num_tokens, BLOCK_SIZE):
            offsets = i + tl.arange(0, BLOCK_SIZE)
            tl.store(
                slot_mapping_ptr + offsets,
                PAD_ID,
                mask=offsets < max_num_tokens,
            )
        return

    start_idx = tl.load(query_start_loc_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(query_start_loc_ptr + req_idx + 1).to(tl.int64)

    virtual_block_size = block_size * TOTAL_CP_WORLD_SIZE
    row_offset = req_idx * block_table_stride
    for i in range(start_idx, end_idx, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        mask = offsets < end_idx
        pos = tl.load(positions_ptr + offsets, mask=mask, other=0)
        block_indices = pos // virtual_block_size
        block_numbers = tl.load(block_table_ptr + row_offset + block_indices).to(
            tl.int64
        )

        virtual_block_offsets = pos - block_indices * virtual_block_size
        ...
        slot_ids = block_numbers * block_size + local_block_offsets
        slot_ids = tl.where(is_local, slot_ids, PAD_ID)
        tl.store(slot_mapping_ptr + offsets, slot_ids, mask=mask)
```

> ⚠️ **撞名警告**：上面这个 Triton kernel 里同时出现了两个非常相像但完全不同的"block size"，看代码时务必分清：
>
> | 名字 | 来源 | 典型值 | 含义 |
> |------|------|--------|------|
> | `block_size`（小写，运行时参数） | vLLM | **16** | KV block 的容量，也就是一页装多少个 token 的 K/V |
> | `BLOCK_SIZE`（大写，`tl.constexpr`） | Triton | **1024** | Triton 编译期的 tile 大小，也就是这个 kernel 一次向量化处理多少个 token |
>
> 这两个值毫无关系，只是 vLLM 的 KV 分页和 Triton 的 tile 配置都喜欢叫 "block size"。下文行文里我会按代码里的大小写严格区分。

跳过 context-parallel（CP）相关那几行（多 GPU 切上下文用的，单卡时 `TOTAL_CP_WORLD_SIZE = 1`），剩下的逻辑完全就是上面那个公式：

1. 每个 program（在 Triton 里是一个执行单元，类似 CUDA 的一个线程块 / thread block）负责一个 request；
2. 这个 request 的 token 在 batch 中的下标范围是 `[start_idx, end_idx)`；
3. 每次取 `BLOCK_SIZE`（Triton tile，这里 = 1024）个 token 做向量化处理：
   - `pos = positions[offsets]` → 这些 token 在自己序列中的逻辑位置；
   - `block_indices = pos // block_size`（这里的 `block_size` 是 vLLM 的 KV 页大小 16，**不是** 上面 1024 的 Triton tile）→ 在 page table 中的第几列；
   - `block_numbers = block_table[req_idx, block_indices]` → 物理 KV block 编号；
   - `local_block_offsets = pos % block_size` → 在物理 KV block 里的偏移；
   - **`slot_ids = block_numbers * block_size + local_block_offsets`** ← 就是这个！
4. 写到 `slot_mapping_ptr + offsets`。

最后那个 `req_idx == tl.num_programs(0) - 1` 分支负责把没用到的 slot 填 `PAD_ID`，确保后续 GPU kernel（`reshape_and_cache_kernel` / `paged_attention_v1_kernel` / FlashAttention 等）看到的 `slot_mapping` 长度是固定的（`max_num_batched_tokens`）—— **这是为了 CUDA Graph 捕获时形状必须不变**。

---

## 5.4 `MultiGroupBlockTable`：多 KV cache 分组

近期模型常常出现"不同层用不同的 attention 类型"（比如有的层是 full attention，有的层是 sliding window 或 Mamba）。它们的 KV cache 大小、淘汰策略都不一样，所以 vLLM 把不同类型分到不同的"KV cache group"，每个 group 单独管理一份 block_table：

```223:275:vllm/vllm/v1/worker/block_table.py
class MultiGroupBlockTable:
    """The BlockTables for each KV cache group."""

    def __init__(
        self,
        max_num_reqs: int,
        max_model_len: int,
        max_num_batched_tokens: int,
        pin_memory: bool,
        device: torch.device,
        block_sizes: list[int],
        kernel_block_sizes: list[int],
        max_num_blocks: list[int] | None = None,
        cp_kv_cache_interleave_size: int = 1,
    ) -> None:
        ...
        self.block_tables = [
            BlockTable(
                block_size,
                max_num_reqs,
                max_num_blocks_per_req,
                max_num_batched_tokens,
                pin_memory,
                device,
                kernel_block_size,
                cp_kv_cache_interleave_size,
            )
            for block_size, kernel_block_size, max_num_blocks_per_req in zip(
                block_sizes, kernel_block_sizes, max_num_blocks
            )
        ]
```

`MultiGroupBlockTable.append_row(block_ids, row_idx)` 接收 `block_ids: tuple[list[int], ...]`：每个 KV cache group 一份 list。普通模型里就一组，可以理解为"一个 BlockTable 的简单包装"。

---

## 5.5 实际调用流程

整理一下每个 step 调度器和 worker 的协作（简化版）：

```
[Scheduler 主线程]
1. KVCacheManager.allocate_slots(req, num_new_tokens)
       -> BlockPool.get_new_blocks(...)
       -> 返回新分配的 block_ids
2. 调度器把 (req_id, new_block_ids) 加入这一步的 ScheduledOutput

[Worker / GPU model runner]
3. 对每个 ScheduledOutput.req:
       block_table.append_row(req.new_block_ids, row_idx)
4. block_table.commit_block_table(num_reqs)            # CPU buffer → GPU buffer
5. block_table.compute_slot_mapping(...)               # 启动 Triton kernel _compute_slot_mapping_kernel
6. 模型 forward:
       for each attention layer:
           a. 算出 query / key / value
           b. reshape_and_cache_flash(key, value, kv_cache, slot_mapping, ...)   ← 写入 KV cache（CUDA kernel reshape_and_cache_flash_kernel）
           c. flash_attn_varlen_func(q, k_cache, v_cache, ..., block_table=block_table_gpu)
              # 或者老路径走 paged_attention_v1_kernel / paged_attention_v2_kernel(+v2_reduce_kernel)
```

到这里，我们的"页表"和"槽位映射"就准备好了，万事俱备，可以让真正读写 KV cache 的那些 GPU kernel（`reshape_and_cache_kernel` 系列、`paged_attention_v1_kernel` / `paged_attention_v2_kernel` 或者 FlashAttention）跑起来了。

下一章进入 CUDA：先看怎么写 KV cache（`reshape_and_cache_kernel`）。
