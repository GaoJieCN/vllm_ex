# 第 5 章：Worker 端的页表实体 —— `BlockTable` 与 `slot_mapping`

> 本章主角文件：`vllm/v1/worker/block_table.py`，配套引用 `vllm/v1/utils.py`、`vllm/v1/attention/backends/utils.py`。
>
> 上一章（第 4 章）讲的是**调度器（Scheduler）线程**怎么在 Python 层把"逻辑分配"做完——结果是一堆 `KVCacheBlock` 对象（每个对象只有一个 `block_id` 和几个引用计数 / 链表指针，存在 CPU 内存里）。
>
> 但是 GPU 那边的 attention kernel（`paged_attention_v1_kernel` / `paged_attention_v2_kernel` / FlashAttention / `reshape_and_cache_kernel`）只认 GPU 上的两个张量：
>
> - **`block_table`**：每条请求一行，每行写着这条请求用到的若干 KV block 的物理 id（"页表"）；
> - **`slot_mapping`**：本次 step batch 里**每个**新 token 要写到 KV cache 的哪个**全局槽位**。
>
> **本章就是讲怎么把第 4 章的 Python 对象，翻译成 GPU 上能直接用的这两个张量。**

---

## 这一章在解决什么？

第 4 章结束时调度器给出的产物长这样（以一个 step、一条请求为例）：

```python
ScheduledOutput.req[i] = {
    "request_id": "req-0001",
    "new_block_ids": [34, 89],   # 这一步刚分到的 KV block 的物理编号
    ...
}
```

但 GPU 的 attention kernel 写起来需要的是：

```
block_table.gpu      :  shape [max_num_reqs, max_num_blocks_per_req]  int32
slot_mapping.gpu     :  shape [max_num_batched_tokens]                int64
```

两者中间隔着三件事：

1. **CPU 上更新页表**：把新分到的 block id 追加到这条请求对应的那一行；
2. **CPU → GPU 拷贝**：把更新过的几行数据搬到 GPU；
3. **算 slot_mapping**：根据每个 token 在自己序列中的逻辑位置，结合页表查出它要写入 KV cache 的哪个全局槽位（一个 GPU 上跑的 Triton kernel 来做）。

整个流程都封装在 `BlockTable` 这个类里。它本质上是 **GPU model runner（worker 进程）每次 step 之前的"页表准备工序"**。

---

## 本章导航

| 小节 | 主角 | 一句话讲什么 |
|------|------|------|
| **5.1** | `BlockTable` 三件套 | 这个类内部维护的 3 个缓冲区（`block_table` / `num_blocks_per_row` / `slot_mapping`）分别是什么形状、装什么 |
| **5.2** | `CpuGpuBuffer` | 为什么 vLLM 不直接用 GPU 张量，而是搞一套"CPU 张量 + numpy 视图 + GPU 张量"的三件套 |
| **5.3** | `BlockTable.__init__` | 构造时干了什么；`block_size` 与 `kernel_block_size` 不相等时（hybrid blocks）的处理 |
| **5.4** | `append_row` 等行操作 | 在 CPU 端的 `block_table` 里"追加 / 重置 / 搬动 / 交换"一整行的 6 个方法 |
| **5.5** | `commit_block_table` | 把 CPU 上改过的若干行批量传到 GPU |
| **5.6** | `compute_slot_mapping` | 启 Triton kernel 把"页表 + 每 token 位置"翻译成"全局槽位"的核心步骤；含完整数值化例子 |
| **5.6 附录** | CP / PCP / DCP | Triton kernel 里 `TOTAL_CP_WORLD_SIZE` 等参数到底是什么，单卡场景下为什么可以忽略 |
| **5.7** | `MultiGroupBlockTable` | 为什么会有多个 KV cache group，包装类怎么把请求按组分发 |
| **5.8** | 完整调用流程 | 一个 step 里调度器和 worker 围绕这两个张量的协作时序 |

读完之后你应该能回答：

- [ ] 为什么 `block_table` 要先在 CPU 上改、再 `copy_to_gpu`，而不是直接改 GPU 张量？
- [ ] `slot_mapping` 的长度为什么是固定的 `max_num_batched_tokens`，而不是当前实际 token 数？
- [ ] Triton kernel 里的 `block_size`（小写参数）和 `BLOCK_SIZE`（大写 `tl.constexpr`）有什么区别？
- [ ] `commit_block_table(num_reqs)` 为什么只拷前 `num_reqs` 行，而不是整个张量？
- [ ] `MultiGroupBlockTable` 的 `block_ids` 参数为什么是 `tuple[list[int], ...]`？

> ⚠️ **撞名提醒（重要）**：本章里出现的所有 "block" **全都是指 KV block（KV cache 的一页 token，vLLM 默认一页装 16 个）**，**不是** CUDA 编程里的 thread block（CUDA 线程块）。这两个概念会同时出现在 5.6 节的 Triton kernel 里，到时候我会显式标注哪个是哪个。详见 `名词解释.md` 中"thread block"和"KV block"两条。
>
> 代码引用里 `vllm/vllm/v1/worker/block_table.py` 这种"双 vllm"前缀别奇怪：第一个 `vllm/` 是 vLLM 仓库根目录，第二个 `vllm/` 是 Python 包目录。

---

## 5.1 `BlockTable` 内部的三个缓冲区

打开 `vllm/v1/worker/block_table.py`，先扫一眼 `__init__` 的核心三行（构造细节我们 5.3 节再讲）：

```70:77:vllm/vllm/v1/worker/block_table.py
        self.block_table = self._make_buffer(
            self.max_num_reqs, self.max_num_blocks_per_req, dtype=torch.int32
        )
        self.num_blocks_per_row = np.zeros(max_num_reqs, dtype=np.int32)

        self.slot_mapping = self._make_buffer(
            self.max_num_batched_tokens, dtype=torch.int64
        )
```

三个核心字段：

| 字段 | 形状 | 在哪 | 含义 |
|------|------|------|------|
| `self.block_table` | `[max_num_reqs, max_num_blocks_per_req]` int32 | CPU + GPU 双份 | **页表**：每行存一条请求用到的 KV block 的物理 id 列表 |
| `self.num_blocks_per_row` | `[max_num_reqs]` int32 | 仅 CPU（普通 numpy） | 每条请求当前已经写到第几列（即"这条请求总共拿了几个 block"） |
| `self.slot_mapping` | `[max_num_batched_tokens]` int64 | CPU + GPU 双份 | **槽位映射**：本次 step 里 batch 内每个 token 要写入 KV cache 的全局槽位 id |

画出来的形状（设 `max_num_reqs = 4`, `max_num_blocks_per_req = 5`, `max_num_batched_tokens = 12`，假设当前实际有 3 条请求在跑，分别用了 2、3、1 个 block）：

```
                              ↓ 列：max_num_blocks_per_req = 5
  block_table.cpu  / .gpu     ──────────────────────────────────
  shape [4, 5] int32          row 0  │ 17 │ 23 │  0 │  0 │  0 │   ← 请求 0 用了 2 个 block
                              row 1  │ 41 │ 12 │ 88 │  0 │  0 │   ← 请求 1 用了 3 个 block
  ↑ 行：每行一条请求           row 2  │  9 │  0 │  0 │  0 │  0 │   ← 请求 2 用了 1 个 block
    max_num_reqs = 4          row 3  │  0 │  0 │  0 │  0 │  0 │   ← 这一行未使用

  num_blocks_per_row (CPU)   [ 2, 3, 1, 0 ]                       ← 每行有效列数

  slot_mapping.cpu / .gpu    [ s0, s1, s2, s3, s4, s5, s6, s7, ?, ?, ?, ? ]
  shape [12] int64            ↑ 本次 step 实际有 8 个 token，后面 4 个是 PAD（值 = -1）
```

几个要点：

- **`block_table` 是预先分配好"最大形状"的**。运行时的请求数和每条请求的 block 数都可能小于这个上限，因此实际有效部分由 `num_blocks_per_row[row_idx]` 指出来；空着的位置补 0。"为什么要预分配最大形状"和 `slot_mapping` 末尾要补 PAD 是同一个原因 —— **CUDA Graph 要求张量形状每次 step 都不变**（5.6 节会解释）。
- **`num_blocks_per_row` 故意只放在 CPU**，因为 `append_row` 等行操作都是在 CPU 上做的，GPU 不需要这个信息。
- **`block_table` 和 `slot_mapping` 两份都是"CPU + GPU 双份"**，原因下一节讲。

---

## 5.2 `CpuGpuBuffer`：CPU 上写、批量上传 GPU

`_make_buffer` 返回的 `CpuGpuBuffer` 是 vLLM 在 v1 版本里用得很频繁的一个工具类，源码非常短，可以全文贴：

```108:143:vllm/vllm/v1/utils.py
class CpuGpuBuffer:
    """方便地在 CPU 与 GPU 之间来回拷数据的缓冲区。"""

    def __init__(
        self,
        *size: int | torch.SymInt,
        dtype: torch.dtype,
        device: torch.device,
        pin_memory: bool,
        with_numpy: bool = True,
    ) -> None:
        self.cpu = torch.zeros(*size, dtype=dtype, device="cpu", pin_memory=pin_memory)
        self.gpu = torch.zeros_like(self.cpu, device=device)
        self.np: np.ndarray
        # 为了让类型注解保持简单（避免泛型与子类），numpy 视图只
        # 在 with_numpy=True 时才创建。如果 with_numpy=False 又访问
        # self.np，会抛 AttributeError。
        if with_numpy:
            if dtype == torch.bfloat16:
                raise ValueError(
                    "Bfloat16 torch tensors cannot be directly cast to a "
                    "numpy array, so call CpuGpuBuffer with with_numpy=False"
                )
            self.np = self.cpu.numpy()

    def copy_to_gpu(self, n: int | None = None) -> torch.Tensor:
        if n is None:
            return self.gpu.copy_(self.cpu, non_blocking=True)
        return self.gpu[:n].copy_(self.cpu[:n], non_blocking=True)

    def copy_to_cpu(self, n: int | None = None) -> torch.Tensor:
        """注意：本方法是 non-blocking 的，调用方需要显式同步才能确保数据
        真的已经拷到 CPU。"""
        if n is None:
            return self.cpu.copy_(self.gpu, non_blocking=True)
        return self.cpu[:n].copy_(self.gpu[:n], non_blocking=True)
```

它内部其实就是三个互相绑定的视图：

```
   self.cpu   ─── torch.Tensor，device='cpu'，pin_memory=True
                  │
                  │ (PyTorch 的 .numpy() 共享同一块底层内存，
                  │  改 numpy 也就直接改了 cpu tensor)
                  ▼
   self.np    ─── numpy.ndarray
                  │
                  │ copy_to_gpu(n)：自带 non_blocking=True 的 H2D 拷贝
                  ▼
   self.gpu   ─── torch.Tensor，device='cuda'

   形状全部是 zeros_like，三者完全一致。
```

为什么要这么折腾？因为 vLLM 的调度循环每秒会跑成百上千次，每个 step 都要往 `block_table` 里写新的 block_id。如果直接操作 GPU 张量：

- 每次写一个 block_id 都得调 `tensor[i, j] = ...`，背后会发起一个微小的 H2D（host-to-device，主机到设备）拷贝，**频繁、零碎、慢**。

`CpuGpuBuffer` 的方案则是：

1. **CPU 上拿 numpy 视图改**——纯 CPU 内存操作，几乎零开销；
2. **一个 step 改完所有需要改的行后，再调一次 `copy_to_gpu(n)` 批量上传**——一次性 H2D 大块拷贝，PCIe 带宽利用率高；
3. **`pin_memory=True`**：分配的是"页锁定（page-locked）"主机内存。普通主机内存可能被操作系统换出到磁盘，DMA 引擎拷不了；页锁定内存禁止换出，DMA 可以直接搬，并且能开 `non_blocking=True` 与计算 kernel 重叠（**异步拷贝**）。

> 名词速查：**H2D 拷贝** = host-to-device，CPU 内存 → GPU 显存。**DMA**（Direct Memory Access，直接内存访问）= 让外设（这里是 GPU）不经过 CPU 直接读写主机内存的硬件机制。**`non_blocking=True`** = 这次拷贝立刻返回，实际数据搬运在后台流（CUDA stream）上进行，需要时再 `cuda_synchronize()` 等它完成。

这个"先 CPU 改，再批量上传"的写法在 vLLM v1 的 worker 里到处都是，看到 `CpuGpuBuffer` 就知道是这个套路。

---

## 5.3 `BlockTable.__init__`：构造时怎么处理两种 block size

把 `__init__` 完整看一遍：

```18:100:vllm/vllm/v1/worker/block_table.py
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
        self.max_num_reqs = max_num_reqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.pin_memory = pin_memory
        self.device = device

        if kernel_block_size == block_size:
            # 标准情形：分配粒度和 kernel 粒度相同，不需要拆分
            self.block_size = block_size
            self.blocks_per_kv_block = 1
            self.use_hybrid_blocks = False
        else:
            # hybrid 情形：分配粒度和 kernel 粒度不一致，
            # 需要把每个"manager 端 KV block"拆成若干个"kernel 端 KV block"。
            # 例：manager 端用 32-token 一页，kernel 端只支持 16-token 一页 →
            #     一个 manager block 对应 2 个 kernel block
            if block_size % kernel_block_size != 0:
                raise ValueError(
                    f"kernel_block_size {kernel_block_size} must divide "
                    f"kv_manager_block_size size {block_size} evenly"
                )

            self.block_size = kernel_block_size
            self.blocks_per_kv_block = block_size // kernel_block_size
            self.use_hybrid_blocks = True

        self.max_num_blocks_per_req = max_num_blocks_per_req * self.blocks_per_kv_block

        self.block_table = self._make_buffer(
            self.max_num_reqs, self.max_num_blocks_per_req, dtype=torch.int32
        )
        self.num_blocks_per_row = np.zeros(max_num_reqs, dtype=np.int32)

        self.slot_mapping = self._make_buffer(
            self.max_num_batched_tokens, dtype=torch.int64
        )
        ...
```

参数解释（普通 CS 本科生视角）：

| 参数 | 是什么 |
|------|------|
| `block_size` | **KV cache manager 端的页大小**（vLLM 默认 16），第 4 章里调度器分配的"一个 block"装多少个 token |
| `kernel_block_size` | **attention kernel 接受的页大小**。多数 backend（FlashAttention、PagedAttention v1/v2）支持任意 8/16/32，所以一般 `kernel_block_size == block_size` |
| `max_num_reqs` | 这个 batch 同时能放下的最大请求数（决定 `block_table` 的行数） |
| `max_num_blocks_per_req` | 单条请求最多用多少个 KV block（决定 `block_table` 的列数） |
| `max_num_batched_tokens` | 一个 step 里所有请求**加起来**最多有多少个 token（决定 `slot_mapping` 长度） |
| `pin_memory` | 是否给 CPU 张量开页锁定内存（5.2 节解释过） |
| `device` | GPU 设备 id，比如 `cuda:0` |
| `cp_kv_cache_interleave_size` | Context Parallel 切分 KV cache 时的交错粒度（单卡一律是 1，5.6 附录会讲） |

### 5.3.1 hybrid blocks：两种 block size 不一致怎么办

什么时候 `block_size != kernel_block_size`？

> 现实里有的 attention backend（比如某些定制 kernel）只支持固定的 KV block 大小（如 16），但你又希望调度器/前缀缓存按更大的粒度（如 32）管 block——这时一个"manager 端 32-token block"在写到 GPU 时要拆成两个"kernel 端 16-token block"。

`map_to_kernel_blocks` 就是干这件事的：

```173:201:vllm/vllm/v1/worker/block_table.py
    @staticmethod
    def map_to_kernel_blocks(
        kv_manager_block_ids: np.ndarray,
        blocks_per_kv_block: int,
        kernel_block_arange: np.ndarray,
    ) -> np.ndarray:
        """把 kv_manager 端的 block id 映射成 kernel 端的 block id。

        例子：
            # kv_manager 端 32 token 一页
            # kernel  端 16 token 一页
            # blocks_per_kv_block = 2
            >>> kv_manager_block_ids = np.array([0, 1, 2])
            >>> 结果: [0, 1, 2, 3, 4, 5]

            # 每个 kv_manager_block_id 对应 2 个 kernel block id：
            # kv_manager_block_id 0 → kernel block id [0, 1]
            # kv_manager_block_id 1 → kernel block id [2, 3]
            # kv_manager_block_id 2 → kernel block id [4, 5]
        """
        if blocks_per_kv_block == 1:
            return kv_manager_block_ids

        kernel_block_ids = (
            kv_manager_block_ids.reshape(-1, 1) * blocks_per_kv_block
            + kernel_block_arange
        )

        return kernel_block_ids.reshape(-1)
```

逻辑：每个 manager 端 id `m` 映射成 `[m * 2, m * 2 + 1]`（以 `blocks_per_kv_block = 2` 为例）。

> 大多数情况都是 `kernel_block_size == block_size`，`use_hybrid_blocks = False`，这一段直接 `return`，**学习时可以先忽略**，把它当成一个为兼容特殊 backend 加的薄层。

---

## 5.4 修改页表的 6 个行操作

`BlockTable` 在 CPU 端给 `block_table` 提供了 6 个修改方法，覆盖了 worker 每一步可能要做的所有"页表更新"动作：

| 方法 | 作用 | 典型触发时机 |
|------|------|------|
| `append_row(block_ids, row_idx)` | 在第 `row_idx` 行**追加**一组新 block_id | 调度器给这条请求又分了几个 block |
| `add_row(block_ids, row_idx)` | 把第 `row_idx` 行**清空后再写**一组 block_id | 一条新请求第一次入 batch（含命中前缀缓存的全部 block） |
| `clear_row(row_idx)` | 把第 `row_idx` 行**清零** | 这条请求被驱逐 / 抢占，腾出 batch 槽位 |
| `move_row(src, tgt)` | 把第 `src` 行**搬到** `tgt` 行 | batch 中有请求结束，后面的请求要往前挪占空位 |
| `swap_row(src, tgt)` | 第 `src` 行与 `tgt` 行**互换** | 调整 batch 内顺序时用 |
| `clear()` | 整个 `block_table` 全清零 | reset / 测试 |

### 5.4.1 最常见的：`append_row`

最高频的调用是「这条 request 又拿到 `[34, 89]` 两个新 block，请加到它的 block_table 里」。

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

非常直观：

1. 取出 `row_idx` 行已有 block 数 `start`；
2. 在 `[start, start + num_blocks)` 这段位置写新分到的 block_ids；
3. 更新计数。

画个图（设 `row_idx = 1`，原来已有 `[41, 12]`，新追加 `[88, 7]`）：

```
追加前 (num_blocks_per_row[1] = 2)：
  row 1  │ 41 │ 12 │  0 │  0 │  0 │
                ↑
              start = 2

追加后 (num_blocks_per_row[1] = 4)：
  row 1  │ 41 │ 12 │ 88 │  7 │  0 │
                       ↑       ↑
                     start    start + 2
```

注意所有写操作都走 `self.block_table.np`（numpy 视图），还**没有**到 GPU；GPU 上那份要等 5.5 节的 `commit_block_table` 才会更新。

### 5.4.2 其它行操作的源码

为了完整起见，剩下五个一并贴出来，逻辑都是几行 numpy 切片，扫一眼就能懂：

```120:134:vllm/vllm/v1/worker/block_table.py
    def add_row(self, block_ids: list[int], row_idx: int) -> None:
        self.num_blocks_per_row[row_idx] = 0
        self.append_row(block_ids, row_idx)

    def clear_row(self, row_idx: int) -> None:
        num_blocks = self.num_blocks_per_row[row_idx]
        if num_blocks > 0:
            self.block_table.np[row_idx, :num_blocks] = 0
        self.num_blocks_per_row[row_idx] = 0

    def move_row(self, src: int, tgt: int) -> None:
        num_blocks = self.num_blocks_per_row[src]
        block_table_np = self.block_table.np
        block_table_np[tgt, :num_blocks] = block_table_np[src, :num_blocks]
        self.num_blocks_per_row[tgt] = num_blocks
```

```136:139:vllm/vllm/v1/worker/block_table.py
    def swap_row(self, src: int, tgt: int) -> None:
        src_tgt, tgt_src = [src, tgt], [tgt, src]
        self.num_blocks_per_row[src_tgt] = self.num_blocks_per_row[tgt_src]
        self.block_table.np[src_tgt] = self.block_table.np[tgt_src]
```

```169:171:vllm/vllm/v1/worker/block_table.py
    def clear(self) -> None:
        self.block_table.gpu.fill_(0)
        self.block_table.cpu.fill_(0)
```

注意 `swap_row` 用 fancy indexing（`[[src, tgt]] = [[tgt, src]]`）一次完成两行交换，避免显式开临时变量。

---

## 5.5 `commit_block_table`：把 CPU 改动批量传到 GPU

每个 step 把所有需要改的行都在 CPU 上改完之后，调一次：

```166:167:vllm/vllm/v1/worker/block_table.py
    def commit_block_table(self, num_reqs: int) -> None:
        self.block_table.copy_to_gpu(num_reqs)
```

底层就是 5.2 节那段 `CpuGpuBuffer.copy_to_gpu(n)`，注意：

- **只拷前 `num_reqs` 行**——后面那些"未使用"的行 GPU 永远不会读，不需要拷；
- 这次 H2D 拷贝是 `non_blocking=True`，发出之后立刻返回，CPU 可以继续往下做 `compute_slot_mapping` 等准备工作，真正的数据搬运在 CUDA stream 上异步完成。

**为什么 `slot_mapping` 不需要 `commit`？** 因为 `slot_mapping` 是直接由下一节那个 Triton kernel **在 GPU 上算并直接写入 `slot_mapping.gpu`** 的，CPU 那一份从来不参与（实际上 CPU 那份是 `CpuGpuBuffer` 顺带分配的，没用到，但这点开销可以忽略）。

---

## 5.6 `compute_slot_mapping`：在 GPU 上把"页表 + 位置"翻译成"全局槽位"

回忆第 2 章给的公式（i 是某条序列内的逻辑 token 位置）：

```
slot = block_table[这条序列][ i // block_size ] * block_size + ( i % block_size )
```

直观理解：

- `i // block_size` = 这个 token 落在该序列的第几页（在 `block_table` 那一行的第几列）；
- `block_table[...][...]` = 那一页对应的物理 KV block 的全局编号；
- `block_id * block_size + (i % block_size)` = 把"物理 block 编号 + 页内偏移"展平成 KV cache 里的唯一槽位 id。

这一步如果在 Python 里循环算，每个 step 几千到几万个 token 都要查一次表，慢到无法接受。所以 vLLM 写了一个 **Triton kernel `_compute_slot_mapping_kernel`** 来在 GPU 上并行算。

### 5.6.1 Python 入口：`compute_slot_mapping`

```141:164:vllm/vllm/v1/worker/block_table.py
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
            TOTAL_CP_WORLD_SIZE=total_cp_world_size,
            TOTAL_CP_RANK=total_cp_rank,
            CP_KV_CACHE_INTERLEAVE_SIZE=self.cp_kv_cache_interleave_size,
            PAD_ID=PAD_SLOT_ID,
            BLOCK_SIZE=1024,
        )
```

输入参数解释：

- **`num_reqs`**：本次 step 实际有多少条请求要处理（≤ `max_num_reqs`）。
- **`query_start_loc`**：长度 `num_reqs + 1` 的 GPU 张量（int32）。**第 i 个序列在 batch 里的 token 落在 `[query_start_loc[i], query_start_loc[i+1])` 这段下标。** 比如 `[0, 5, 12, 12, 20]` 表示 4 个序列，分别贡献 5、7、0、8 个 token（第 3 条贡献 0 个就是说这一步它没生成新 token）。
- **`positions`**：长度 `num_tokens` 的 GPU 张量（int64）。**`positions[i]` = 第 i 个 token 在它自己序列中的逻辑位置。**
  - prefill 阶段：一条全新请求的 prompt 长度是 N，`positions[start:start+N] = [0, 1, 2, ..., N-1]`；
  - decode 阶段：一条已经生成到第 N 个 token 的请求，本步只贡献 1 个 token，`positions[i] = N`。
- **`self.block_table.gpu`**：5.5 节刚 `commit_block_table` 上去的 GPU 页表。
- **`self.block_table.gpu.stride(0)`**：行步长（每跨一行要走多少个 int32 元素）。因为 `block_table.gpu` 形状是 `[max_num_reqs, max_num_blocks_per_req]` 且行优先存储，所以行步长 = `max_num_blocks_per_req`。Triton 拿这个值在 kernel 里做"跳到第 `req_idx` 行"的指针运算。
- **`self.block_size`**：KV block 大小（默认 16）。**这是 vLLM 的"一页装多少 token"，不是 Triton kernel 的 tile 大小。**
- **`self.slot_mapping.gpu`**：输出张量，由 kernel 直接写。
- **`PAD_ID=PAD_SLOT_ID`**：填充值，定义在 `vllm/v1/attention/backends/utils.py`：

```44:45:vllm/vllm/v1/attention/backends/utils.py
PAD_SLOT_ID = -1
NULL_BLOCK_ID = 0
```

  也就是说 **没用到的 slot_mapping 位置一律填 -1**。后续 `reshape_and_cache_kernel` 看见 `-1` 就跳过这个 token，相当于"什么都不写"。
- **`BLOCK_SIZE=1024`**：**Triton 编译期 tile 大小**——这个 kernel 一次向量化处理多少个 token。**这跟 vLLM 的 KV `block_size`（16）毫无关系**，下面会再三强调。

> ⚠️ **撞名警告（重要）**：上面这个 kernel 里同时出现两个非常像但完全不同的"block size"，看代码时务必分清：
>
> | 名字 | 来源 | 典型值 | 含义 |
> |------|------|--------|------|
> | `block_size`（小写参数） | vLLM | **16** | KV block 容量，也就是一页装多少个 token 的 K/V |
> | `BLOCK_SIZE`（大写 `tl.constexpr`） | Triton | **1024** | Triton 编译期的 tile 大小，也就是这个 kernel 一次向量化处理多少个 token |
>
> 这两个值毫无关系，只是 vLLM 的 KV 分页和 Triton 的 tile 配置都喜欢叫 "block size"。下文行文里我会按代码里的大小写严格区分。

> 名词速查：
> - **Triton kernel** = Triton 是 OpenAI 出的一个 GPU 编程语言，可以把"算这一片 GPU 数据"的 Python 代码 JIT 编译成 CUDA kernel；写起来比手写 CUDA 简单几倍，性能能接近手写。本仓库 `triton/` 目录有详细的入门教程。
> - **`tl.constexpr`** = "编译期常量"。带这个标记的参数在 kernel 编译时就被替换成具体数值，变成代码里的字面量（这样编译器才能把 tile 大小决定的循环展开掉）。**因此 `BLOCK_SIZE=1024` 改一下，整个 kernel 都要重新编译**。
> - **program** = Triton 的"并行执行单元"。`@triton.jit` 标注的 kernel 启动时类似 CUDA 的 grid，但每一个并行单元叫 program 而不是 thread block；一个 Triton program 大致对应一个 CUDA 线程块，内部由 Triton 编译器自动决定开多少 warp / 多少 thread。`tl.program_id(0)` 拿到当前 program 的 0 维编号。

### 5.6.2 Triton kernel 的内核逻辑

```318:373:vllm/vllm/v1/worker/block_table.py
@triton.jit
def _compute_slot_mapping_kernel(
    num_tokens,
    max_num_tokens,
    query_start_loc_ptr,  # [num_reqs + 1]，int32
    positions_ptr,        # [num_tokens]，int64
    block_table_ptr,      # [max_num_reqs, max_num_blocks_per_req]，int32（按行优先 flat）
    block_table_stride,   # max_num_blocks_per_req，行步长
    block_size,           # KV block 大小（vLLM 默认 16）
    slot_mapping_ptr,     # [max_num_tokens]，int64，输出
    TOTAL_CP_WORLD_SIZE: tl.constexpr,
    TOTAL_CP_RANK: tl.constexpr,
    CP_KV_CACHE_INTERLEAVE_SIZE: tl.constexpr,
    PAD_ID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)

    if req_idx == tl.num_programs(0) - 1:
        # 最后一个 program 专门负责把 slot_mapping 末尾没用到的位置填 PAD_ID，
        # 保证整张 slot_mapping 形状始终是 max_num_tokens（CUDA Graph 需要）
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
        is_local = (
            virtual_block_offsets // CP_KV_CACHE_INTERLEAVE_SIZE
        ) % TOTAL_CP_WORLD_SIZE == TOTAL_CP_RANK
        local_block_offsets = (
            virtual_block_offsets // (TOTAL_CP_WORLD_SIZE * CP_KV_CACHE_INTERLEAVE_SIZE)
        ) * CP_KV_CACHE_INTERLEAVE_SIZE + (
            virtual_block_offsets % CP_KV_CACHE_INTERLEAVE_SIZE
        )

        slot_ids = block_numbers * block_size + local_block_offsets
        slot_ids = tl.where(is_local, slot_ids, PAD_ID)
        tl.store(slot_mapping_ptr + offsets, slot_ids, mask=mask)
```

启动 grid 是 `(num_reqs + 1,)`：前 `num_reqs` 个 program 各负责一条请求，**最后一个 program 专门负责把 slot_mapping 末尾未用到的位置填成 -1**。

**先看主体逻辑（前 `num_reqs` 个 program，单卡场景下 `TOTAL_CP_WORLD_SIZE=1`）**：

把 CP 相关的几行视为恒等（`virtual_block_size = block_size`、`virtual_block_offsets = pos % block_size`、`is_local = True`、`local_block_offsets = pos % block_size`），整个循环就退化成下面这个简单逻辑：

```python
# 第 req_idx 个 program 专门处理这条请求
start_idx = query_start_loc[req_idx]      # 这条请求在 batch 里的起始 token 下标
end_idx   = query_start_loc[req_idx + 1]  # ... 结束 token 下标（不含）

for i in range(start_idx, end_idx, BLOCK_SIZE):           # BLOCK_SIZE = Triton tile = 1024
    offsets = i + arange(0, BLOCK_SIZE)                    # 这一轮要算 batch 内哪 1024 个 token
    pos = positions[offsets]                               # 它们在自己序列中的逻辑位置
    block_indices  = pos // block_size                     # 落在 block_table 这一行的第几列（block_size=16）
    block_numbers  = block_table[req_idx, block_indices]   # 那一列存的物理 KV block 编号
    local_offsets  = pos %  block_size                     # 在那个物理 block 内的偏移（0..15）
    slot_ids       = block_numbers * block_size + local_offsets   # 全局槽位 id
    slot_mapping[offsets] = slot_ids
```

**关键解读**（跟前面那个一行的公式对照）：

- `req_idx` 来自 `tl.program_id(0)`：每个 Triton program 负责一条请求；
- `[start_idx, end_idx)` 是这条请求贡献的 token 在 batch 里的下标范围；
- `pos` 是这些 token "在自己序列中的逻辑位置"——这是关键，因为 KV block 是按"序列内逻辑位置"切的，所以查表用的是 `pos`，而不是 batch 里的 `offsets`；
- 每轮一次性处理 `BLOCK_SIZE = 1024` 个 token，靠 Triton 把这 1024 个标量运算并行成向量指令，吞吐远高于 Python 一个 token 一个 token 算。

**最后一个 program 的填充逻辑**：

```python
if req_idx == num_programs - 1:                    # 最后一个 program
    for i in range(num_tokens, max_num_tokens, BLOCK_SIZE):
        slot_mapping[i : i + 1024] = PAD_ID         # 把 num_tokens 之后那段全部填 -1
    return
```

它负责把 slot_mapping 中 `[num_tokens, max_num_tokens)` 这段没用到的位置填成 PAD_ID = -1。**为什么要填？**——CUDA Graph 是 NVIDIA 提供的"把一系列 kernel 启动录制下来一次性回放"的机制，回放时所有张量必须**形状完全不变**。vLLM 为了用 CUDA Graph 加速 decode，固定了所有张量的最大形状，运行时不足的部分必须用 PAD 填满，让下游 kernel（`reshape_and_cache_kernel`、`paged_attention_v1_kernel`、FlashAttention 等）即使读到也不会出错——它们看到 `slot_mapping[i] == -1` 就跳过这个位置。

### 5.6.3 一个具体的数值化例子

为了把这套抽象逻辑跑通，假设以下场景（单卡，`block_size = 16`）：

```
本 step 的 batch:
  请求 0: 在 prefill，prompt 长度 18 个 token（这一步全要写）
  请求 1: 在 decode，已经生成到第 5 个 token，本步只贡献 1 个 token
  请求 2: 在 decode，已经生成到第 33 个 token，本步只贡献 1 个 token

合起来 batch 共 18 + 1 + 1 = 20 个 token。
```

调度器 / 第 4 章给出的页表（注意：物理 block id 是从 BlockPool 分到的，没规律）：

```
block_table.cpu:
  row 0 (请求 0): [42, 17, 0, 0, ...]   (用 2 个 block：18 个 token 跨 2 页)
  row 1 (请求 1): [88, 0, 0, 0, ...]    (用 1 个 block：6 个 token 在第 1 页)
  row 2 (请求 2): [33, 91, 7, 0, ...]   (用 3 个 block：34 个 token 跨 3 页)
```

worker 端每步现场算出来：

```
query_start_loc = [0, 18, 19, 20]    # 长度 num_reqs + 1 = 4

positions = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,  # 请求 0 prefill 全段
    5,                                                              # 请求 1 这步在第 5 个位置
    33,                                                             # 请求 2 这步在第 33 个位置
]
```

跑一遍 kernel（program 0/1/2 各处理一条请求，program 3 负责 PAD）：

```
program 0 (req_idx = 0):  start=0,  end=18
  pos       = [0..17]
  block_idx = pos // 16 = [0,0,...,0, 1, 1]    (前 16 个落第 0 列，后 2 个落第 1 列)
  block_num = block_table[0, block_idx] = [42, 42, ..., 42, 17, 17]
  local_off = pos % 16 = [0, 1, 2, ..., 15, 0, 1]
  slot_ids  = block_num * 16 + local_off
            = [42*16+0, 42*16+1, ..., 42*16+15, 17*16+0, 17*16+1]
            = [672, 673, 674, ..., 687, 272, 273]
  写入 slot_mapping[0..18]

program 1 (req_idx = 1):  start=18, end=19
  pos       = [5]
  block_idx = 5 // 16 = 0
  block_num = block_table[1, 0] = 88
  local_off = 5 % 16 = 5
  slot_id   = 88 * 16 + 5 = 1413
  写入 slot_mapping[18]

program 2 (req_idx = 2):  start=19, end=20
  pos       = [33]
  block_idx = 33 // 16 = 2
  block_num = block_table[2, 2] = 7
  local_off = 33 % 16 = 1
  slot_id   = 7 * 16 + 1 = 113
  写入 slot_mapping[19]

program 3 (PAD program): 把 slot_mapping[20..max_num_batched_tokens) 全填 -1
```

最终 GPU 上的 `slot_mapping[0:20]`：

```
[ 672, 673, 674, ..., 687,  272, 273,  1413,  113,  -1, -1, ...]
   ↑ 请求 0 第 0..15 token   ↑ 第 16..17 token   ↑ 请求1   ↑ 请求2   ↑ PAD 填到 max_num_batched_tokens
```

下一章（第 6 章）的 `reshape_and_cache_kernel` 拿到这个数组之后，就可以"每个 CUDA 线程块负责一个 token，看 `slot_mapping[token_idx]` 是几就把 K/V 写到 KV cache 的哪个槽位"——这是 vLLM 整个写路径上最关键的一步。

### 5.6.4 附录：CP / PCP / DCP 那几行到底在干什么？

回到 kernel 里那几行被我们简化掉的 CP 代码：

```python
virtual_block_size = block_size * TOTAL_CP_WORLD_SIZE
virtual_block_offsets = pos - block_indices * virtual_block_size
is_local = (virtual_block_offsets // CP_KV_CACHE_INTERLEAVE_SIZE) % TOTAL_CP_WORLD_SIZE == TOTAL_CP_RANK
local_block_offsets = (...)
slot_ids = tl.where(is_local, slot_ids, PAD_ID)
```

**先解释三个缩写**：

- **CP**（Context Parallel，上下文并行）：把同一条序列的 KV cache 沿"token 时间维度"切到多张 GPU 上。比如 4 张卡做 CP=4，token 0..15 在卡 0，16..31 在卡 1，依此类推。这样可以把单条超长序列（百 K token）的 KV cache 显存除以 CP 倍数。
- **PCP**（Pipeline Context Parallel）：与 pipeline parallel 配合的 CP 维度。
- **DCP**（Decode Context Parallel）：decode 阶段的 CP 维度。

`TOTAL_CP_WORLD_SIZE = pcp_world_size * dcp_world_size`，是这两个维度合起来的总分片数；`TOTAL_CP_RANK` 是当前进程在合成维度里的编号。

**`CP_KV_CACHE_INTERLEAVE_SIZE`** 控制切分粒度：连续 `interleave_size` 个 token 放同一张卡，再连续 `interleave_size` 个换下一张卡，这样轮转。

**整段代码做的事**：判断这 `BLOCK_SIZE` 个 token 里**哪些 token 实际归本卡管**（`is_local`），归本卡的算出真正的 slot_id，不归本卡的写 PAD（让本卡跳过它，让别的卡写）。

**单卡场景**：`pcp_world_size = dcp_world_size = 1` → `TOTAL_CP_WORLD_SIZE = 1` → `virtual_block_size = block_size` → `is_local` 永远是 `True` → 整段 CP 逻辑等价于 `slot_ids = block_numbers * block_size + (pos % block_size)`，也就是退化成第 2 章那个公式。

> 学习时**单卡读者完全可以跳过这一节**，把 kernel 当作前面 5.6.2 节那个简化版来理解就行。

---

## 5.7 `MultiGroupBlockTable`：多 KV cache 分组的薄包装

近期模型常常出现"不同层用不同的 attention 类型"的情况——比如有的层是 full attention，有的层是 sliding window attention 或 Mamba。它们的 KV cache 大小、淘汰策略都不一样，所以 vLLM 把不同类型的层分到不同的 **KV cache group**，每个 group 单独管理一份页表。

`MultiGroupBlockTable` 就是把多个 `BlockTable` 包成一个对象的薄壳：

```223:274:vllm/vllm/v1/worker/block_table.py
class MultiGroupBlockTable:
    """每个 KV cache group 一份 BlockTable 的容器。"""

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
        if len(kernel_block_sizes) != len(block_sizes):
            raise ValueError(
                f"kernel_block_sizes length ({len(kernel_block_sizes)}) "
                f"must match block_sizes length ({len(block_sizes)})"
            )
        if max_num_blocks is None:
            # 注意（hc）：每个 dcp rank 只存
            # max_model_len // dcp_world_size 个 token 的 kvcache，
            # 因此用来算 max_num_blocks_per_req 的 block_size
            # 必须乘上 dcp_world_size。
            total_cp_world_size = get_total_cp_world_size()
            max_num_blocks = [
                cdiv(max_model_len, block_size * total_cp_world_size)
                for block_size in block_sizes
            ]

        if len(max_num_blocks) != len(block_sizes):
            raise ValueError(
                f"max_num_blocks length ({len(max_num_blocks)}) "
                f"must match block_sizes length ({len(block_sizes)})"
            )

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

它对外的所有方法（`append_row` / `add_row` / `clear_row` / `move_row` / `swap_row` / `compute_slot_mapping` / `commit_block_table` / `clear`）都是**逐组转发**：

```276:311:vllm/vllm/v1/worker/block_table.py
    def append_row(self, block_ids: tuple[list[int], ...], row_idx: int) -> None:
        for i, block_table in enumerate(self.block_tables):
            block_table.append_row(block_ids[i], row_idx)

    def add_row(self, block_ids: tuple[list[int], ...], row_idx: int) -> None:
        for i, block_table in enumerate(self.block_tables):
            block_table.add_row(block_ids[i], row_idx)

    def clear_row(self, row_idx: int) -> None:
        for block_table in self.block_tables:
            block_table.clear_row(row_idx)

    def move_row(self, src: int, tgt: int) -> None:
        for block_table in self.block_tables:
            block_table.move_row(src, tgt)

    def swap_row(self, src: int, tgt: int) -> None:
        for block_table in self.block_tables:
            block_table.swap_row(src, tgt)

    def compute_slot_mapping(
        self,
        num_reqs: int,
        query_start_loc: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        for block_table in self.block_tables:
            block_table.compute_slot_mapping(num_reqs, query_start_loc, positions)

    def commit_block_table(self, num_reqs: int) -> None:
        for block_table in self.block_tables:
            block_table.commit_block_table(num_reqs)

    def clear(self) -> None:
        for block_table in self.block_tables:
            block_table.clear()
```

注意 `append_row(block_ids, row_idx)` 的 `block_ids` 类型是 `tuple[list[int], ...]`：**外层 tuple 的每个元素对应一个 KV cache group 的 block 列表**。普通模型（所有层同类型）只有 1 组，外层 tuple 长度为 1，可以理解为"`BlockTable` 的简单包装"。

形状大致如下（设有 2 个 KV cache group）：

```
                MultiGroupBlockTable
                       │
        ┌──────────────┴──────────────┐
        ▼                             ▼
   block_tables[0]               block_tables[1]
   (full attn 层共用)           (sliding window 层共用)
   block_size=16                 block_size=16
   block_table.gpu               block_table.gpu
   slot_mapping.gpu              slot_mapping.gpu

调用 append_row(([42, 17], [99]), row_idx=0):
  → block_tables[0].append_row([42, 17], 0)   # full attn 组分到 [42, 17]
  → block_tables[1].append_row([99],     0)   # sliding window 组分到 [99]
```

---

## 5.8 完整调用流程

把第 4 章和本章的内容串起来，看一个 step 内调度器和 worker 的协作（简化版，单 KV cache group）：

```
[Scheduler 主线程，CPU]
1. KVCacheManager.allocate_slots(req, num_new_tokens)
       → BlockPool.get_new_blocks(...)
       → 返回新分配的 block_ids = [34, 89]（这是物理 KV block 编号）
2. 调度器把 (req_id, new_block_ids) 加入这一步的 ScheduledOutput

[Worker / GPU model runner，CPU 部分]
3. 对 ScheduledOutput 中每条 req:
       block_table.append_row(req.new_block_ids, row_idx)        # 改 self.block_table.np
4. block_table.commit_block_table(num_reqs)                       # CPU buffer → GPU buffer，H2D 异步拷贝
5. block_table.compute_slot_mapping(num_reqs, query_start_loc, positions)
                                                                  # 启 Triton kernel _compute_slot_mapping_kernel
                                                                  # 直接写入 self.slot_mapping.gpu

[Worker，GPU 部分：模型 forward]
6. 对每一层 transformer 的 attention:
       a. 算出 query / key / value
       b. reshape_and_cache_flash(key, value, kv_cache, slot_mapping, ...)
              ← 第 6 章主角：用 slot_mapping 把新 K/V 写进 KV cache
       c. flash_attn_varlen_func(q, k_cache, v_cache, ..., block_table=block_table_gpu)
              # 或者老路径走 paged_attention_v1_kernel / paged_attention_v2_kernel + v2_reduce_kernel
              ← 第 7、8 章主角：用 block_table 读 KV cache 算 attention
```

> 名词速查：**`flash_attn_varlen_func`** 里的 **varlen = variable length**，意思是这个 kernel 接受"batch 里每条序列长度不同"，靠 `query_start_loc` 这种"前缀和"数组定位每条序列的边界。这是 vLLM 把多条不同长度的请求批一起跑的标准做法。

到这里，我们的"页表"和"槽位映射"两个 GPU 张量就准备好了，万事俱备，可以让真正读写 KV cache 的那些 GPU kernel（`reshape_and_cache_kernel` 系列、`paged_attention_v1_kernel` / `paged_attention_v2_kernel` 或者 FlashAttention）跑起来了。

---

## 小结

这一章我们把第 4 章的"调度器逻辑"落到了"GPU 实体张量"：

- `BlockTable` 维护**三个核心缓冲区**：`block_table`（页表，CPU+GPU 双份）、`num_blocks_per_row`（每行有效列数，仅 CPU）、`slot_mapping`（每 token 全局槽位，CPU+GPU 双份）；
- `CpuGpuBuffer` + `pin_memory` 让"先 CPU 改、再批量上 GPU"变成几乎零开销的写法；
- 6 个行操作（`append_row` 等）都是 numpy 切片，运行时几乎零成本；
- `commit_block_table` 用一次 H2D 异步拷贝把 CPU 上的修改批量同步到 GPU；
- `compute_slot_mapping` 启动一个 Triton kernel，把"页表 + 每个 token 在自己序列中的位置"翻译成"每个 token 要写入 KV cache 的全局槽位"，并把空位填 PAD_ID = -1 以满足 CUDA Graph 对固定形状的要求；
- `MultiGroupBlockTable` 是多 KV cache group 模型用的薄包装，普通模型完全可以当作一个 `BlockTable`。

下一章进入 CUDA：先看怎么用 `slot_mapping` 把 K / V 写到 paged KV cache 里（`reshape_and_cache_kernel`）。
