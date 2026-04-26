# 第 4 章：Python 端的 KV cache 块管理

> 本章主角：`KVCacheBlock`、`FreeKVCacheBlockQueue`、`BlockPool`、`KVCacheManager`。
> 它们都在 `vllm/v1/core/` 目录下，是调度器（Scheduler）操作 KV cache 的"操作系统级别"接口。

## 4.1 `KVCacheBlock`：一个物理 block 的元数据

文件：`vllm/v1/core/kv_cache_utils.py`

```109:128:vllm/vllm/v1/core/kv_cache_utils.py
@dataclass(slots=True)
class KVCacheBlock:
    """KV-cache block metadata."""

    # Block ID, ranging from 0 to num_gpu_blocks - 1.
    block_id: int
    # Reference count.
    ref_cnt: int = 0
    # The hash key (block hash + group id) of the block, only available
    # when the block is full and cached.
    _block_hash: BlockHashWithGroupId | None = None

    # Used to construct a doubly linked list for free blocks.
    # These two attributes should only be manipulated by FreeKVCacheBlockQueue.
    prev_free_block: "KVCacheBlock | None" = None
    next_free_block: "KVCacheBlock | None" = None

    # Whether the block is a null block that should never be cached.
    is_null: bool = False
```

关键字段一行一行解释：

- `block_id`：物理 block 的全局编号。这就是写入 KV cache 时 `slot_mapping = block_id * block_size + offset` 里的那个 `block_id`。
- `ref_cnt`：引用计数。当有 N 个序列在用这个 block，就是 N。归零才进入 free queue 等待复用 / 被 evict。**这是 prefix caching 的核心机制。**
- `_block_hash`：满了之后才会算的哈希值。命中时让别的请求把它"借过来用"。
- `prev_free_block / next_free_block`：双向链表指针。**这就让一个 block 既能在 free queue 里等待，又能 O(1) 时间内被任意位置摘出来**（命中复用时）。
- `is_null`：vLLM 里 block_id=0 是个特殊的"null block"占位符，永远 ref_cnt 不被维护，不会被 cache，主要用来填充被 sliding window 跳过的 token 槽位。

> 你可以把 `KVCacheBlock` 想成 OS 里的 `struct page`：每个物理页有一个固定 id、一个引用计数、一个哈希链链表节点。

---

## 4.2 `FreeKVCacheBlockQueue`：双向链表 free pool

vLLM 不用 `collections.deque`，而是手写一个 free queue，原因写在源码注释里：

```158:178:vllm/vllm/v1/core/kv_cache_utils.py
class FreeKVCacheBlockQueue:
    """This class organizes a list of KVCacheBlock objects to a doubly linked
    list of free blocks. We implement this class instead of using Python
    builtin deque to support removing a block in the middle of the queue
    in O(1) time. To close the performance gap to the builtin deque which is
    implemented in C++, this class does not allocate any Python objects when
    manipulating the linked list. Instead, this class manipulates the
    prev_free_block and next_free_block attributes of the given blocks.
    ...
```

关键设计：

1. **双向链表**：`popleft()` 取最旧的、`append()` 加到尾。LRU 近似。
2. **支持 O(1) 中间删除**（`remove()`）：当一个本来在 free queue 等待回收的 block，被 prefix cache 命中而被"借走"时，需要把它从队列中间摘出来。如果用 `deque` 这是 O(n) 的。
3. **不分配 Python 对象**：链表节点直接复用 `KVCacheBlock` 的两个指针字段。这避免了 Python 创建/销毁对象的 GC 开销。
4. **首尾用 fake head / fake tail**：减少边界判断。

源码示例（`popleft` 的核心）：

```226:245:vllm/vllm/v1/core/kv_cache_utils.py
        first_block: KVCacheBlock = self.fake_free_list_head.next_free_block

        if first_block.next_free_block is None:
            # This should not happen if the block is from the free list.
            # It indicates a bug in the caller's logic.
            raise RuntimeError(
                "Invalid block found in popleft() "
                "which doesn't have a valid next_free_block"
            )

        # Connect fake_head and the next block of first_block (i.e. second block
        # or fake tail).
        self.fake_free_list_head.next_free_block = first_block.next_free_block
        first_block.next_free_block.prev_free_block = self.fake_free_list_head

        # Remove the block from the linked list.
        first_block.prev_free_block = first_block.next_free_block = None

        self.num_free_blocks -= 1
        return first_block
```

朴素的链表操作而已，关键在于 **整个 vLLM 调度的"分配一个 block"** 这件事最终就是把一个 KVCacheBlock 对象从这个链表的头摘下来。

---

## 4.3 `BlockPool`：物理 block 总管 + prefix cache 哈希表

文件：`vllm/v1/core/block_pool.py`

构造函数初始化时一次性把所有 block 创建好：

```157:172:vllm/vllm/v1/core/block_pool.py
        assert isinstance(num_gpu_blocks, int) and num_gpu_blocks > 0
        self.num_gpu_blocks = num_gpu_blocks
        self.enable_caching = enable_caching
        self.hash_block_size = hash_block_size
        # All kv-cache blocks.
        self.blocks: list[KVCacheBlock] = [
            KVCacheBlock(idx) for idx in range(num_gpu_blocks)
        ]
        # Free block queue that constructs and manipulates a doubly linked
        # list of free blocks (including eviction candidates when caching is
        # enabled).
        self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)

        # Cache for block lookup
        self.cached_block_hash_to_block: BlockHashToBlockMap = BlockHashToBlockMap()
```

字段说明：

- `self.blocks` 是一个 list，下标就是 `block_id`，存所有 `KVCacheBlock` 对象。`num_gpu_blocks` 就是「显存里能装下多少 block」（启动时由 `gpu_memory_utilization` 等参数决定）；
- `self.free_block_queue`：上面那个双向链表，初始把所有 block 都放进去；
- `self.cached_block_hash_to_block`：**prefix cache 的哈希表**。从 `block_hash → KVCacheBlock` 查找命中。

### 4.3.1 分配新 block：`get_new_blocks`

```322:352:vllm/vllm/v1/core/block_pool.py
    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """Get new blocks from the free block pool.

        Note that we do not check block cache in this function.

        Args:
            num_blocks: The number of blocks to allocate.

        Returns:
            A list of new block.
        """
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

        ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)

        # In order to only iterate the list once, we duplicated code a bit
        if self.enable_caching:
            for block in ret:
                self._maybe_evict_cached_block(block)
                assert block.ref_cnt == 0
                block.ref_cnt += 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block)
        else:
            for block in ret:
                assert block.ref_cnt == 0
                block.ref_cnt += 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block)
        return ret
```

逻辑：

1. 从 free queue 头部一次性 pop `num_blocks` 个；
2. 如果开了 prefix caching，这些 block 之前可能是"满"的（在 free queue 里相当于"待 evict")，所以要 `_maybe_evict_cached_block` 把它们从哈希表里移掉、reset hash；
3. 把每个 block 的 `ref_cnt` 设为 1。

注意 `popleft_n`（从队头一批 pop）是 LRU 的：**最早被释放的 block 优先被复用**，因为它最有可能已经"够旧"，里面的 prefix 几乎不会被新请求命中了。

### 4.3.2 命中 prefix cache：`get_cached_block` + `touch`

```184:209:vllm/vllm/v1/core/block_pool.py
    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        """Get the cached block by the block hash for each group in
        `kv_cache_group_ids`, or None if cache miss for any group.
        ...
        """
        cached_blocks = []
        for group_id in kv_cache_group_ids:
            block_hash_with_group_id = make_block_hash_with_group_id(
                block_hash, group_id
            )
            block = self.cached_block_hash_to_block.get_one_block(
                block_hash_with_group_id
            )
            if not block:
                return None
            cached_blocks.append(block)
        return cached_blocks
```

命中之后，`KVCacheManager` 会调用 `touch()` 把这些 block 的引用计数 +1：

```391:406:vllm/vllm/v1/core/block_pool.py
    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        """Touch a block increases its reference count by 1, and may remove
        the block from the free queue. This is used when a block is hit by
        another request with the same prefix.
        ...
        """
        for block in blocks:
            # ref_cnt=0 means this block is in the free list (i.e. eviction
            # candidate), so remove it.
            if block.ref_cnt == 0 and not block.is_null:
                self.free_block_queue.remove(block)
            block.ref_cnt += 1
```

注意：**命中的 block 可能正在 free queue 里待回收**（ref_cnt==0 但还没被覆盖）。这时候要：

1. 用 `remove()` 把它从链表中间摘出来（O(1)，得益于双向链表）；
2. ref_cnt 涨回去。

这就把"待 evict 的 prefix"重新拉回成"活跃的 block"。

### 4.3.3 释放 block：`free_blocks`

```408:422:vllm/vllm/v1/core/block_pool.py
    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        """Free a list of blocks. The blocks should be ordered by their
        eviction priority, where the first block will be evicted first.

        Args:
            ordered_blocks: A list of blocks to free ordered by their eviction
                priority.
        """
        # Materialize the iterable to allow multiple passes.
        blocks_list = list(ordered_blocks)
        for block in blocks_list:
            block.ref_cnt -= 1
        self.free_block_queue.append_n(
            [block for block in blocks_list if block.ref_cnt == 0 and not block.is_null]
        )
```

- `ref_cnt` 减 1；
- 只有 `ref_cnt` 真的归零的才进 free queue 等回收；
- **入队顺序很讲究**：调用者会把 token 链尾的 block 排在前面，这样队头 = 最不可能被命中的"旧链尾"，队尾 = 最可能被命中的"prefix 头"。`popleft_n` 拿队头时，自然先把"价值最低"的回收掉。

### 4.3.4 把满的 block 缓存起来：`cache_full_blocks`

每当 prefill 或 decode 把一个 block 写满时：

```211:275:vllm/vllm/v1/core/block_pool.py
    def cache_full_blocks(
        self,
        request: Request,
        blocks: list[KVCacheBlock],
        num_cached_blocks: int,
        num_full_blocks: int,
        block_size: int,
        kv_cache_group_id: int,
    ) -> None:
        """Cache a list of full blocks for prefix caching.
        ...
        """
        if num_cached_blocks >= num_full_blocks:
            return
        new_full_blocks = blocks[num_cached_blocks:num_full_blocks]
        ...

        new_block_hashes = block_hashes[num_cached_blocks:]
        ...
        for i, blk in enumerate(new_full_blocks):
            # Some blocks may be null blocks when enabling sparse attention like
            # sliding window attention, or Mamba models with prefix-caching in
            # align mode. We skip null blocks here.
            if blk.is_null:
                continue
            assert blk.block_hash is None
            block_hash = new_block_hashes[i]

            # Update and added the full block to the cache.
            block_hash_with_group_id = make_block_hash_with_group_id(
                block_hash, kv_cache_group_id
            )
            blk.block_hash = block_hash_with_group_id
            self.cached_block_hash_to_block.insert(block_hash_with_group_id, blk)
```

block_hash 怎么算？是基于"这个 block 内所有 token 的 token_ids"以及前一个 block 的 hash 做链式哈希（类似 Merkle 链），所以前缀匹配是天然的：只要前 N 个 block 的 token_ids 完全一样，N 个 hash 就一致。

---

## 4.4 `KVCacheManager`：调度器看到的"内存管理器"

文件：`vllm/v1/core/kv_cache_manager.py`

调度器（`Scheduler`）每次循环都干这两件事：

1. 想给请求 `req` 加塞 `n` 个新 token，**KVCacheManager 你帮我看看够不够 block，分给我吧**；
2. 如果请求结束/被抢占了，**KVCacheManager 你把它的 block 还回 pool**。

对应两个核心方法：`allocate_slots` 和 `free`。

### 4.4.1 `get_computed_blocks`：先看 prefix cache

```176:216:vllm/vllm/v1/core/kv_cache_manager.py
    def get_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int]:
        """Get the computed (cached) blocks for the request.
        Note that the computed blocks must be full.
        ...
        """
        if not self.enable_caching or request.skip_reading_prefix_cache:
            return self.empty_kv_cache_blocks, 0

        # NOTE: When all tokens hit the cache, we must recompute the last token
        # to obtain logits. Thus, set max_cache_hit_length to prompt_length - 1.
        ...
        max_cache_hit_length = request.num_tokens - 1
        computed_blocks, num_new_computed_tokens = (
            self.coordinator.find_longest_cache_hit(
                request.block_hashes, max_cache_hit_length
            )
        )
        ...
        return self.create_kv_cache_blocks(computed_blocks), num_new_computed_tokens
```

把 prompt 切成 block_size 段、按链式哈希算 block_hash、查表，返回最长的命中前缀。这是 prefix caching 的入口。

### 4.4.2 `allocate_slots`：核心分配逻辑

`allocate_slots` 长一点，本质上：

```
计算"我现在需要多少 block 才够装新 token" → 查 free pool 够不够
  ├─ 不够 → return None（让 Scheduler 触发 preempt）
  └─ 够   → 把命中的 prefix block touch 一下，再从 free pool 分新的，更新 request 的 block_table
```

关键片段：

```377:410:vllm/vllm/v1/core/kv_cache_manager.py
        num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=num_tokens_need_slot,
            new_computed_blocks=new_computed_block_list,
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=num_local_computed_tokens
            + num_external_computed_tokens,
            num_tokens_main_model=num_tokens_main_model,
        )

        if num_blocks_to_allocate > self.block_pool.get_num_free_blocks():
            # Cannot allocate new blocks
            return None

        if (
            new_computed_block_list is not self.empty_kv_cache_blocks.blocks
            or num_external_computed_tokens > 0
        ):
            # Append the new computed blocks to the request blocks until now to
            # avoid the case where the new blocks cannot be allocated.
            self.coordinator.allocate_new_computed_blocks(
                request_id=request.request_id,
                new_computed_blocks=new_computed_block_list,
                num_local_computed_tokens=num_local_computed_tokens,
                num_external_computed_tokens=num_external_computed_tokens,
            )

        new_blocks = self.coordinator.allocate_new_blocks(
            request.request_id,
            num_tokens_need_slot,
            num_tokens_main_model,
            num_encoder_tokens,
        )
```

**协调者（`coordinator`）做的事**：

- 把 prefix cache 命中的 block 添加到 request 的 block_table（不重新分配，引用计数 +1）；
- 调用 `block_pool.get_new_blocks` 给新 token 分配新 block；
- 返回所有"新增"的 block 列表给 Scheduler，最终会变成 worker 端 `BlockTable.append_row(block_ids, row_idx)` 的输入。

### 4.4.3 释放：`free`

请求结束 / 被抢占：

```429:438:vllm/vllm/v1/core/kv_cache_manager.py
    def free(self, request: Request) -> None:
        """Free the blocks allocated for the request.
        We free the blocks in reverse order so that the tail blocks are evicted
        first when caching is enabled.

        Args:
            request: The request to free the blocks.
        """
        self.coordinator.free(request.request_id)
```

注释里那句"in reverse order"：调度器把 request.block_table **反过来**喂给 `free_blocks`，结果就是：

- 队头（最早被弹出）= request 的最后一个 block（链尾） → 不太可能被别人复用；
- 队尾（最晚被弹出）= request 的第一个 block（公共前缀的开头） → 最有可能被新请求命中。

这是个非常聪明的"近似 LRU + prefix-aware"策略。

---

## 4.5 整张图

```
┌─────────────────────────────────────────────┐
│            Scheduler (一个调度循环)          │
└──────┬──────────────────────────────┬───────┘
       │ allocate_slots(req, n)        │ free(req)
       ▼                              ▼
┌─────────────────────────────────────────────┐
│             KVCacheManager                  │
│  - 上层接口：算需要多少 block，是否够        │
│  - 委托给 coordinator                       │
└──────────────────────┬──────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────┐
│              BlockPool                      │
│  - blocks: list[KVCacheBlock]               │
│  - free_block_queue (双向链表 LRU)          │
│  - cached_block_hash_to_block (prefix cache)│
└─────────────────────────────────────────────┘
```

这一章你应该清楚了：**vLLM 在 Python 层完整地复刻了一个"操作系统页内存管理器"**，所有"申请、释放、复用、命中、淘汰"的策略都在这里完成，零 GPU 开销。

下一章看这些"逻辑分配结果"是怎么变成 GPU 上能用的 `block_table` tensor 的。
