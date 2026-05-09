# 第 4 章：Python 端的 KV cache 块管理

> 本章主角：`KVCacheBlock`、`FreeKVCacheBlockQueue`、`BlockPool`、`KVCacheManager`。
> 它们都在 `vllm/v1/core/` 目录下，是调度器（Scheduler）操作 KV cache 的"操作系统级别"接口。

## 这一章在解决什么？

第 2、3 章把"KV cache 长什么样、为什么这么切"讲清楚了。但是引擎一启动，显存里就躺着 `num_gpu_blocks` 个空 KV block，**怎么把它们高效分配给一波又一波的请求？请求结束后又怎么回收？两条请求 prompt 前缀相同时怎么共享同一个物理 block 不重算？**

这一章讲的就是 vLLM **完全在 Python 层用四个数据结构** 把这套"页内存管理 + LRU（Least Recently Used，最近最少使用）淘汰 + 前缀复用哈希表"做出来的。所有逻辑都不碰 GPU，零 CUDA kernel：

```
                          KVCacheManager      ← 调度器看到的"系统调用"接口
                                │
                                ▼
                          BlockPool           ← 物理 block 池 + 前缀缓存哈希表
                            │       │
                            ▼       ▼
              FreeKVCacheBlockQueue  cached_block_hash_to_block
              （双向链表，自由块）    （哈希表，前缀缓存）
                            │
                            ▼
                       KVCacheBlock           ← 单个物理 block 的元数据
```

四个角色由小到大：`KVCacheBlock`（一个 block 元数据） → `FreeKVCacheBlockQueue`（自由块的双向链表） → `BlockPool`（统管全部 block + 前缀缓存哈希表） → `KVCacheManager`（暴露给调度器的接口）。下面一层一层往上看。

## 本章导航

| 小节 | 主角 | 一句话讲什么 |
|------|------|------|
| **4.1** | `KVCacheBlock` | 一个物理 KV block 的元数据：`block_id` / 引用计数 / 哈希 / 双向链表指针 / 是否是占位 block |
| **4.2** | `FreeKVCacheBlockQueue` | 把所有当前空闲的 block 串成一个双向链表（手写的 LRU 队列），支持 O(1) 队头出队 + O(1) 中间删除 |
| **4.3** | `BlockPool` | 全局物理 block 池 + 前缀缓存哈希表，提供 `get_new_blocks` / `touch` / `free_blocks` / `cache_full_blocks` 四把"工具"|
| **4.3.1** | `get_new_blocks` | **分配新 block**：从 free 队头一次 pop N 个，如果它们带着旧 hash 就先 evict 掉 |
| **4.3.2** | `touch` | **命中前缀缓存时调用**：把命中的 block 从 free 链表中间摘出来，引用计数 +1 |
| **4.3.3** | `free_blocks` | **释放 block**：引用计数归零的真正回到 free 链表尾部，否则只减计数 |
| **4.3.4** | `cache_full_blocks` | **block 装满后登记到哈希表**：算链式哈希、写入 `cached_block_hash_to_block` |
| **4.4** | `KVCacheManager` | 调度器（Scheduler）看到的"内存管理器"上层接口；调用栈在调度循环里的位置图 |
| **4.4 插曲** | `KVCacheCoordinator` | KV cache group 是什么、为什么会有多 group、coordinator 的四类聚合规则（求和 / 分发 / 取最短 / 逐组转发） |
| **4.4.1** | `get_computed_blocks` | 给一条新请求查最长前缀缓存命中（前缀缓存的入口） |
| **4.4.2** | `allocate_slots` | 真正分配槽位：算需要多少新 block，不够就让 Scheduler 触发抢占；够就 touch + 分配 + 缓存 |
| **4.4.3** | `free` | 请求结束/被抢占时回收 block；**把 block_table 反序后再回收**这一步是"prefix-aware LRU"的关键 |
| **4.5** | 整张图 | 一个 block 的状态机生命周期 + 完整调用栈 |

读完之后你应该能回答：

- [ ] 为什么 vLLM 不直接用 `collections.deque` 做 free queue？
- [ ] 为什么一个 block 可以同时出现在 free 链表和前缀缓存哈希表里？
- [ ] `null_block`（占位 block）是怎么来的？为什么 `is_null` 检查到处都要写？
- [ ] 为什么 `free` 时要把 block_table 反过来？这跟 LRU 有什么关系？
- [ ] 链式哈希为什么能让"前 N 个 token 一致 → 前 N 个 block hash 一致"？
- [ ] 什么模型会出现多个 KV cache group？coordinator 在多 group 下查最长前缀时为什么要"取最短"？

> 本章里出现的 "block" **全都是指 KV block（KV cache 的一页）**，不是 CUDA 的 thread block（CUDA 线程块）。两者的区别参见 `名词解释.md` 的"thread block"和"KV block"两条。
>
> 代码引用里看到 `vllm/vllm/v1/core/...` 这种"双 vllm"前缀别奇怪：第一个 `vllm/` 是 vLLM 仓库根目录，第二个 `vllm/` 是 Python 包目录。

---

## 4.1 `KVCacheBlock`：一个物理 block 的元数据

文件：`vllm/v1/core/kv_cache_utils.py`

```113:131:vllm/vllm/v1/core/kv_cache_utils.py
@dataclass(slots=True)
class KVCacheBlock:
    """KV-cache 单个 block 的元数据。"""

    # 物理 block 的全局编号，范围 [0, num_gpu_blocks)
    block_id: int
    # 引用计数：当前有几条请求正在使用这个 block
    ref_cnt: int = 0
    # block 的内容哈希键（block hash + group id）；
    # 仅当 block 装满并被加入前缀缓存时才有值
    _block_hash: BlockHashWithGroupId | None = None

    # 用于把 free block 串成双向链表的前驱/后继指针。
    # 这两个字段只允许 FreeKVCacheBlockQueue 修改。
    prev_free_block: "KVCacheBlock | None" = None
    next_free_block: "KVCacheBlock | None" = None

    # 是否是占位 block；占位 block 永远不会被分配，也不会被缓存
    is_null: bool = False
```

> 题外话：`@dataclass(slots=True)` 的 `slots=True` 让 Python 不再给每个对象建 `__dict__`，而是用固定槽位存字段，省内存也加快属性访问 —— 全 vLLM 会创建几十万个 `KVCacheBlock` 实例，这点优化是值得的。

关键字段一行一行解释：

- `block_id`：物理 block 的全局编号，范围 `[0, num_gpu_blocks)`。这就是写入 KV cache 时 `slot_mapping = block_id * block_size + offset` 里的那个 `block_id`。**slot（槽位）= KV cache 张量里能装 1 个 token 的最小单元；一个 block 等于 `block_size` 个 slot。**
- `ref_cnt`：引用计数（reference count）。当前有几个序列正在用这个 block，就是几。归零才会进 free queue 等待被复用 / 被 evict（淘汰）。**ref_cnt 同时支撑两件事**：
  1. **正常分配/回收**：请求开始 ref_cnt=1，请求结束 ref_cnt=0；
  2. **prefix caching（前缀复用）**：两条 prompt 前 N 个 token 完全一样时，第二条不再分配新 block，而是直接拿第一条的 block，ref_cnt 从 1 涨到 2。详见 4.3 节。
- `_block_hash`：block "装满"之后才会算的内容哈希。后续有别的请求 prompt 前缀算出来的 hash 一样时，就能命中同一个物理 block 直接复用。
- `prev_free_block / next_free_block`：双向链表的"前驱/后继"指针，**当且仅当这个 block 在 free queue 里时这两个字段才有值**。设计成双向链表就是为了支持下一节的 O(1) 中间删除（前缀命中时把 block 从队列中间摘出来）。
- `is_null`：标记这是不是"空洞占位 block"。vLLM 在初始化 BlockPool 时，把 `block_id=0` 这个 block 拎出来设为 null block，**它不会被分配也不会被缓存，只用来填那些"逻辑上需要一个 block，但实际上不会被读"的槽位**（典型场景：sliding window attention 里被滑出窗口的 token、Mamba 模型 align 模式下的占位）。null block 的 `ref_cnt` 不维护，所以代码里凡是判断 `ref_cnt == 0` 的地方都要顺带跳过 `is_null`，避免误把它"还回 free queue"。

> 类比：`KVCacheBlock` 之于 PagedAttention，约等于 OS 里的 `struct page` 之于物理内存管理 —— 一个固定 id、一个引用计数、几个链表指针，仅此而已。

**例子：同一个 `KVCacheBlock(block_id=7)` 在生命周期里的几种状态**

假设引擎刚启动，所有 block 串在 free queue 里。后面跟随请求 A（prompt 完全填满 #7）和请求 B（命中 #7 的前缀）走一遍：

| 时刻 | 发生了什么 | `block_id` | `ref_cnt` | `_block_hash` | `prev/next_free_block` | `is_null` |
|------|------------|-----------|-----------|---------------|------------------------|-----------|
| 启动后 | 在 free queue 里排队，等被分配 | 7 | 0 | `None` | 链上前后两个 block 节点 | `False` |
| A 拿走 #7，正在写 KV（还没满） | 已分配，可写 | 7 | 1 | `None` | 都是 `None`（不在链上） | `False` |
| A 把 #7 写满 → `cache_full_blocks` | 装满后登记到哈希表 | 7 | 1 | `BlockHashWithGroupId(0xabcd, group=0)` | 都是 `None` | `False` |
| A 完成 → `free_blocks` | ref_cnt 归零，重新挂回 free queue 队尾 | 7 | 0 | `0xabcd`（**仍在！**） | 链上前后两个 block 节点 | `False` |
| B 命中前缀 → `touch` | 从链上摘出来，复活 | 7 | 1 | `0xabcd` | 都是 `None` | `False` |
| 真正的占位 block（始终是 `block_id=0`） | 永远不参与分配 | 0 | 不维护 | `None` | 都是 `None` | `True` |

注意倒数第二行：**block 已经回到 free queue（`prev/next` 又有值），但 `_block_hash` 仍然保留**——这就是 4.3 节会反复强调的"FREE & CACHED 双挂状态"。

---

## 4.2 `FreeKVCacheBlockQueue`：双向链表 free pool

> 一句话总结：**这是个手写的 LRU 队列，专门解决"既要队头/队尾 O(1)，又要队列中间也能 O(1) 删除"的问题。**
>
> LRU = Least Recently Used，最近最少使用。"近似 LRU"是因为 vLLM 不维护精确的访问时间戳，而是用"释放时进队尾"这一个动作让"最久没被释放的 block 自然停在队头"，效果上等价于 LRU。

vLLM 不用 `collections.deque`，而是手写一个 free queue，原因写在源码注释里：

```162:178:vllm/vllm/v1/core/kv_cache_utils.py
class FreeKVCacheBlockQueue:
    """把若干个 KVCacheBlock 对象组织成一条双向链表形态的 free block 队列。
    之所以手写这个类而不是直接用 Python 内置的 deque，是因为我们需要支持
    O(1) 时间从队列中间删除某个 block。为了进一步缩小与 C++ 实现的内置
    deque 之间的性能差距，本类在操作链表时不分配任何 Python 对象，而是
    直接在传入 block 的 prev_free_block / next_free_block 字段上做指针腾挪。
    ...
```

关键设计四点：

1. **双向链表**：`popleft()` 取队头（最旧），`append()` 加到队尾（最新）。这就是 LRU 近似。
2. **支持 O(1) 中间删除（`remove()`）**：一个本来在 free queue 里等回收的 block，可能在某一刻被新来的请求 prefix cache 命中、需要被"借走"，这时要把它从队列中间摘出来。Python 的 `collections.deque` 是用块状循环数组实现的，删中间节点要 O(n)；而双向链表只要"前后两个指针对接"就行，是 O(1)。
3. **不在链表操作时分配 Python 对象**：链表节点直接复用 `KVCacheBlock` 自己的 `prev_free_block / next_free_block` 两个字段，所以入队/出队不用 `new` 出包装节点。这样 **避免了 Python 频繁创建/销毁包装对象引发的 GC（垃圾回收）开销** —— vLLM 调度循环每秒执行几百~上千次，这个热路径上一点小开销都被放大。
4. **首尾用 fake head / fake tail 哨兵节点**：真链表的两端各连一个"假"节点（`block_id=-1`），删除/插入时不用判断"我是不是表头/表尾"，**所有真节点都保证有 prev 和 next**，分支判断更少、代码更干净。

下面这张图把 free queue 的形态画出来（假设当前队列里有 4 个自由 block：5、3、9、12）：

```
   ┌─────────┐    ┌─────┐    ┌─────┐    ┌─────┐    ┌─────┐    ┌─────────┐
   │fake_head│ ⇄  │ #5  │ ⇄  │ #3  │ ⇄  │ #9  │ ⇄  │ #12 │ ⇄  │fake_tail│
   └─────────┘    └─────┘    └─────┘    └─────┘    └─────┘    └─────────┘
                     ▲                                ▲
                  popleft()                        命中 #9 时
              （拿队头去新分配）                remove(#9) 把它摘出来
```

prefix cache 命中 `#9` 时，`remove(#9)` 做的就是把 `#3 ⇄ #12` 直接连起来，把 `#9` 摘出来 —— 全过程只动 4 个指针，O(1)。

源码示例（`popleft` 的核心）：

```230:249:vllm/vllm/v1/core/kv_cache_utils.py
        first_block: KVCacheBlock = self.fake_free_list_head.next_free_block

        if first_block.next_free_block is None:
            # 如果 block 来自合法的 free list，这种情况不应该发生
            # 一旦出现说明调用方逻辑有 bug
            raise RuntimeError(
                "Invalid block found in popleft() "
                "which doesn't have a valid next_free_block"
            )

        # 把 fake_head 与 first_block 的下一个 block（第二个 block
        # 或者 fake_tail）连起来
        self.fake_free_list_head.next_free_block = first_block.next_free_block
        first_block.next_free_block.prev_free_block = self.fake_free_list_head

        # 把 first_block 从链表中彻底摘出来
        first_block.prev_free_block = first_block.next_free_block = None

        self.num_free_blocks -= 1
        return first_block
```

朴素的链表操作而已，关键在于 **整个 vLLM 调度的"分配一个 block"** 这件事最终就是把一个 KVCacheBlock 对象从这个链表的头摘下来。

**例子：跟踪一次完整的 free queue 操作序列**

设 `num_gpu_blocks = 6`（block 0~5），引擎启动后 block 0 立刻被拿走当 null block。下面跟着 4 个事件走：

```
t=0  初始：所有 block 都串在 free queue 里（按 id 升序）
     fake_head ⇄ #0 ⇄ #1 ⇄ #2 ⇄ #3 ⇄ #4 ⇄ #5 ⇄ fake_tail
     num_free_blocks = 6

t=1  BlockPool 构造时立刻 popleft() 拿走 #0 当 null block
     fake_head ⇄ #1 ⇄ #2 ⇄ #3 ⇄ #4 ⇄ #5 ⇄ fake_tail
     num_free_blocks = 5
     #0: prev=None, next=None, is_null=True   ← 永远不会再回来

t=2  请求 A 来了，需要 2 个新 block → popleft_n(2) 拿走 #1、#2
     fake_head ⇄ #3 ⇄ #4 ⇄ #5 ⇄ fake_tail
     num_free_blocks = 3
     #1: ref_cnt=1, prev=None, next=None
     #2: ref_cnt=1, prev=None, next=None

t=3  请求 B 来了，前缀命中已经在哈希表里的 #4
     touch(#4) → free_queue.remove(#4)：把 #4 从链表中间摘出来
     做的事：把 #3.next 和 #5.prev 直接对接
     fake_head ⇄ #3 ⇄ #5 ⇄ fake_tail
     num_free_blocks = 2
     #4: ref_cnt=1, prev=None, next=None

t=4  请求 A 完成 → free_blocks([#2, #1])
     （注意：调用方按 reversed 顺序传，#2 在前）
     #2.ref_cnt: 1→0；#1.ref_cnt: 1→0
     append_n([#2, #1]) 把它们挂到队尾：
     fake_head ⇄ #3 ⇄ #5 ⇄ #2 ⇄ #1 ⇄ fake_tail
     num_free_blocks = 4

     ★ 注意此时队头是 #3（启动后没人动过的最旧 block），
       #1、#2 排在最尾——它们的内容是 A 的私有 KV，价值最低，
       下一次 popleft 会从 #3 开始，最后才轮到 #1、#2 被覆盖 ★
```

可以看到这个数据结构同时支持三种 O(1) 操作：队头出（`popleft`）、队尾入（`append_n`）、中间删（`remove`）。指针腾挪几下就完成，不分配任何 Python 对象，这正是 4.2 节开头说的"避开 GC 开销"在跑热路径时的实际收益。

---

## 4.3 `BlockPool`：物理 block 总管 + prefix cache 哈希表

文件：`vllm/v1/core/block_pool.py`

`BlockPool` 是上一节那个 free queue 的"老板"，再加一个哈希表用于前缀缓存。它的内部结构如下：

```
                       BlockPool
   ┌───────────────────────────────────────────────────────────┐
   │ blocks: [KVCacheBlock(0), KVCacheBlock(1), ...]           │  ← 全体物理 block 数组（下标=block_id）
   │                                                           │
   │ free_block_queue: FreeKVCacheBlockQueue                   │  ← 4.2 节那个双向链表
   │   状态：ref_cnt==0 的 block 都串在这里                       │
   │                                                           │
   │ cached_block_hash_to_block: { block_hash → KVCacheBlock } │  ← prefix caching 的哈希表
   │   状态：所有"装满且算过 hash"的 block 都在这里查得到            │
   │                                                           │
   │ null_block: 指向 blocks[0]，is_null=True                   │  ← 占位用，永不参与分配/缓存
   └───────────────────────────────────────────────────────────┘
```

注意一个关键事实：**一个 block 同时出现在 `free_block_queue` 和 `cached_block_hash_to_block` 里是合法的**。这种 block 的状态是"内容还在、但当前没人引用、随时可以被覆盖也随时可以被命中复用"，这正是"延迟 evict"的精髓 —— 见 4.3.2 节。

构造函数一次性把所有 block 创建好：

```157:178:vllm/vllm/v1/core/block_pool.py
        assert isinstance(num_gpu_blocks, int) and num_gpu_blocks > 0
        self.num_gpu_blocks = num_gpu_blocks
        self.enable_caching = enable_caching
        self.hash_block_size = hash_block_size
        # 全部 KV cache 物理 block
        self.blocks: list[KVCacheBlock] = [
            KVCacheBlock(idx) for idx in range(num_gpu_blocks)
        ]
        # free block 双向链表（开启缓存时，链表里同时也包含
        # 那些等着被 evict 的候选 block）
        self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)

        # 前缀缓存查找表：block_hash → KVCacheBlock
        self.cached_block_hash_to_block: BlockHashToBlockMap = BlockHashToBlockMap()

        # 把 block_id=0 这个 block 拎出来作为占位 block。
        # null_block 的 ref_cnt 不维护，相关代码需要特别小心，
        # 不能把它再 free 回 free queue。
        self.null_block = self.free_block_queue.popleft()
        self.null_block.is_null = True
```

字段说明：

- `self.blocks` 是一个 list，下标就是 `block_id`，存所有 `KVCacheBlock` 对象。`num_gpu_blocks` 就是「显存里能装下多少 block」（启动时由 `gpu_memory_utilization` 等参数决定）；
- `self.free_block_queue`：上面那个双向链表，初始把所有 block 都按 id 顺序放进去；
- `self.cached_block_hash_to_block`：**prefix cache 的哈希表**，类型是 `BlockHashToBlockMap`，本质就是 `dict[block_hash → KVCacheBlock]`（同 hash 撞多个 block 时退化成内嵌 dict，细节不重要）；
- `self.null_block`：注意最后两行 —— 初始化时立刻 `popleft()` 一下，把"队头第一个 block"（也就是 `block_id=0`，因为 free queue 初始是按 id 顺序排的）拎出来设为 null block。**之后这个 block 永远不会再回到 free queue，也永远不会被分配**，专门给"逻辑上需要、但用不到 KV"的槽位当占位符用（详见 4.1 节）。

### 4.3.1 分配新 block：`get_new_blocks`

```322:352:vllm/vllm/v1/core/block_pool.py
    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """从 free block pool 中分配新 block。

        注意：本函数不查前缀缓存。

        参数:
            num_blocks: 需要分配的 block 数量。

        返回:
            分配出的新 block 列表。
        """
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

        ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)

        # 为了只遍历一次列表，下面两支稍微做了点代码重复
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

1. **从 free queue 头部一次性 pop `num_blocks` 个**：批量 pop 比单个 pop 少更新几次链表头指针。
2. **如果开了 prefix caching**，这些被 pop 出来的 block 之前可能是"装满了 KV 内容、有 hash、但 ref_cnt==0 暂时没人用"的状态（也就是 4.3 节图里说的"同时在两个数据结构里"的状态）。现在它要被复用了，原来的内容即将被覆盖，所以要：
   - 用 `_maybe_evict_cached_block` 从 `cached_block_hash_to_block` 里把它的 hash 条目删掉（不删的话，后面有人查这个 hash 就会拿到一个内容已经被覆盖的 block，就错了）；
   - 调 `block.reset_hash()` 把 `_block_hash` 字段清成 `None`，让它回到"空白"状态。
3. **`ref_cnt` 从 0 涨到 1**：表示这个 block 现在归这个新请求用了。

注意 `popleft_n`（从队头一批 pop）是 LRU 的：**最早被释放的 block 优先被复用**，因为它最有可能已经"够旧"，里面的 prefix 几乎不会被新请求命中了。
**这就是"延迟 evict"的妙处：一个 block 在 ref_cnt 归零后并不会立刻清空内容，而是先躺在 free queue 里 + cached_block_hash_to_block 里两边挂着，谁先来谁就赢 ——** 有新请求 prefix 命中它，它就被 `touch()` 拉回去（4.3.2）；没人命中、轮到它被 pop 来分配新内容时，才真正 evict（这一步）。

**例子：一次 `get_new_blocks(2)` 同时遇到"空白 block"和"带旧 hash 的 block"**

设此刻 free queue 队头是这样：

```
fake_head ⇄ #3 (空白, hash=None) ⇄ #7 (旧 hash=0xabcd) ⇄ #11 ⇄ ... ⇄ fake_tail
cached_block_hash_to_block = { 0xabcd → #7,  0xef01 → #15,  ... }
```

请求 C 调 `get_new_blocks(2)`，开了 prefix caching。逐步发生：

```
① popleft_n(2) → 拿到 [#3, #7]
   链表变成: fake_head ⇄ #11 ⇄ ... ⇄ fake_tail

② 进入 if self.enable_caching 分支，逐个处理：

   block = #3：
     _maybe_evict_cached_block(#3)
       → #3._block_hash 是 None，没东西好删，直接返回
     assert #3.ref_cnt == 0  ✔
     #3.ref_cnt = 1                    ← 分配给 C

   block = #7：
     _maybe_evict_cached_block(#7)
       → #7._block_hash = 0xabcd（不是 None）
       → cached_block_hash_to_block.pop(0xabcd)   ★ evict 第 1 步：从哈希表删
       → #7.reset_hash()  ⇒ #7._block_hash = None ★ evict 第 2 步：清自己 hash
     assert #7.ref_cnt == 0  ✔
     #7.ref_cnt = 1                    ← 分配给 C

③ 返回 [#3, #7]，C 的 block_table 末尾追加这两个

④ cached_block_hash_to_block 现在变成: { 0xef01 → #15, ... }
   ★ 旧 hash 0xabcd 彻底消失，以后再没人能命中那段 prefix ★
```

关键点：**只有真正要被覆盖的那一刻才动哈希表**，前面 ref_cnt 归零进 free queue 时压根没碰它——所以 #7 一直保留着"被命中复用"的可能性，直到这一刻为止。

如果在第 ① 步之前另有一条请求 D 的前缀命中了 0xabcd，`touch(#7)` 会先把 #7 从队列中间摘出来，C 就拿不到 #7 了，而是拿到 #11 当第二个 block——这就是"谁先来谁就赢"。

### 4.3.2 命中 prefix cache：`get_cached_block` + `touch`

```184:209:vllm/vllm/v1/core/block_pool.py
    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        """根据 block_hash，在 `kv_cache_group_ids` 里的每个 group
        中分别查对应的缓存 block；只要任何一个 group 未命中，就返回 None。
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
        """touch 一个 block 会让它的引用计数 +1，并可能将其从
        free queue 中摘出来。本函数用于：当有新请求的前缀命中了
        某个已存在的 block 时调用。
        ...
        """
        for block in blocks:
            # ref_cnt==0 说明这个 block 当前躺在 free list 里
            # （也就是 evict 候选），先把它从链表中摘出来
            if block.ref_cnt == 0 and not block.is_null:
                self.free_block_queue.remove(block)
            block.ref_cnt += 1
```

注意：**命中的 block 可能正在 free queue 里待回收**（ref_cnt==0 但 hash 还在、内容也还在），也可能已经被某条还没结束的请求引用着（ref_cnt > 0）。`touch()` 同时处理两种情况：

1. 如果 `ref_cnt == 0`（且不是 null block —— null block 不在 free queue 里，跳过避免动到 fake head/tail），用 `remove()` 把它从双向链表中间摘出来。这一步就是 4.2 节强调"为什么必须 O(1) 中间删除"的真正用武之地。
2. `ref_cnt += 1`：从此它至少被一个活跃请求引用，不再是"待 evict"状态。

这就把一个"待 evict 的 prefix"重新拉回成"活跃的 block"，**同一份显存内容被两个或多个请求共享**——这正是 prefix caching 省显存的物理实现。

> 为什么要单独检查 `not block.is_null`？因为 null_block 在 4.3 节构造函数里被一次性 `popleft()` 出来后就再也没回过 free queue，它的 `prev_free_block / next_free_block` 都是 None。如果不跳过，`free_block_queue.remove(null_block)` 会因为 prev/next 是 None 直接抛 `RuntimeError`。null_block 的 `ref_cnt` 不维护正是为了让代码在很多路径上都不需要管它。

### 4.3.3 释放 block：`free_blocks`

```408:422:vllm/vllm/v1/core/block_pool.py
    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        """释放一组 block。传入的 block 必须按 evict 优先级排好序，
        排在最前的 block 会被最先 evict。

        参数:
            ordered_blocks: 待释放的 block 列表，按 evict 优先级排序。
        """
        # 物化成 list，方便后面多次遍历
        blocks_list = list(ordered_blocks)
        for block in blocks_list:
            block.ref_cnt -= 1
        self.free_block_queue.append_n(
            [block for block in blocks_list if block.ref_cnt == 0 and not block.is_null]
        )
```

- `ref_cnt` 减 1（一个使用者撤离）；
- 只有 `ref_cnt` 真的归零的才进 free queue 等回收（>0 说明还有别的请求在用，不能动）；同时跳过 `is_null` 的 block；
- **入队顺序很讲究**：调用者会把 token 链尾（也就是序列末尾）的 block 排在前面、链头（公共前缀的开头）的 block 排在后面。这样进 `append_n` 后：
  - 队头 = 序列尾 block：里面的 KV 是"我这条序列独有的最末一段"，**几乎不可能被别人命中**，价值最低，下次 `popleft_n` 应该最先牺牲它；
  - 队尾 = 序列头 block：里面的 KV 是"system prompt / 公共前缀"，**最可能被新请求命中**，价值最高，应该最晚被覆盖。

  `popleft_n` 始终拿队头，自然就把"价值最低"的回收掉。这是个非常聪明的"近似 LRU + prefix-aware"策略 —— 谁来排好序的呢？见 4.4.3 节。

### 4.3.4 把满的 block 缓存起来：`cache_full_blocks`

每当 prefill（一次性算完整段 prompt） 或 decode（每步生成 1 个 token） 把一个 block 装满 `block_size` 个 token 时，就要给它算 hash 并登记进 `cached_block_hash_to_block`，之后别的请求才有机会命中它：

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
        """把若干个已装满的 block 加入前缀缓存。
        ...
        """
        if num_cached_blocks >= num_full_blocks:
            return
        new_full_blocks = blocks[num_cached_blocks:num_full_blocks]
        ...

        new_block_hashes = block_hashes[num_cached_blocks:]
        ...
        for i, blk in enumerate(new_full_blocks):
            # 在某些稀疏注意力（如 sliding window attention）
            # 或 Mamba 模型 align 模式下开启前缀缓存时，
            # 部分 block 可能是 null_block。这里直接跳过。
            if blk.is_null:
                continue
            assert blk.block_hash is None
            block_hash = new_block_hashes[i]

            # 把这个已装满的 block 登记到前缀缓存哈希表里
            block_hash_with_group_id = make_block_hash_with_group_id(
                block_hash, kv_cache_group_id
            )
            blk.block_hash = block_hash_with_group_id
            self.cached_block_hash_to_block.insert(block_hash_with_group_id, blk)
```

block_hash 怎么算？是基于「**前一个 block 的 hash + 这个 block 内 `block_size` 个 token 的 token_ids（再加上一些可选的额外信息，如 LoRA id、多模态 hash 等）**」做的链式哈希。可以这样直观理解：

```
hash(block_0) = H( NONE_HASH,        token_ids[0       : block_size] )
hash(block_1) = H( hash(block_0),    token_ids[block_size : 2*block_size] )
hash(block_2) = H( hash(block_1),    token_ids[2*block_size : 3*block_size] )
...
hash(block_k) = H( hash(block_{k-1}), token_ids[k*block_size : (k+1)*block_size] )
```

每一个 block 的 hash 都"包含了它前面所有 token"的信息（这就是"链式"的含义，跟区块链/Merkle 链同思路）。所以**前缀匹配是天然的**：只要两条 prompt 前 N 个 token 完全相同，他们前 N 个 block 的 hash 就一定逐一对应相等，第 2 条请求查表能一路命中前 N 个 block，直接复用。

**例子：两条 prompt 共享 system prompt 时哈希链怎么走**

设 `block_size = 4`（实际默认 16，这里为了画得下故意调小）。两条请求的 token 序列：

```
请求 A: ["你","是","一个","助手", "请","写","首","诗", "关于","春天","。"]   (11 tokens)
请求 B: ["你","是","一个","助手", "请","写","首","诗", "关于","秋天","。"]   (11 tokens)
                ↑前 8 个 token 完全相同↑    ↑第 9 个开始才分叉
```

按 `block_size=4` 切块算链式哈希：

```
A 装满 block_0 时（覆盖 token 0~3 = "你/是/一个/助手"）:
  hash_A0 = H( NONE_HASH, ("你","是","一个","助手") ) = 0xAAAA

A 装满 block_1 时（覆盖 token 4~7 = "请/写/首/诗"）:
  hash_A1 = H( 0xAAAA,    ("请","写","首","诗")     ) = 0xBBBB

A 的 block_2 只装到 token 10，没满 → 不算 hash，不进表

cached_block_hash_to_block 现在 = { 0xAAAA → A.block_0,  0xBBBB → A.block_1 }
```

请求 B 来了，调度器先把 B 的 prompt 同样按 block 切：

```
B 算 block_0 的 hash:
  hash_B0 = H( NONE_HASH, ("你","是","一个","助手") ) = 0xAAAA   ← 与 A 一致！
  → cached_block_hash_to_block.get(0xAAAA) 命中 A.block_0  ✔

B 算 block_1 的 hash:
  hash_B1 = H( 0xAAAA,    ("请","写","首","诗")     ) = 0xBBBB   ← 也一致！
  → 命中 A.block_1  ✔

B 算 block_2 的 hash:
  hash_B2 = H( 0xBBBB,    ("关于","秋天","。", PAD) ) = 0xDDDD   ← 与 A 那一段不同
  → 即便巧合 B 这一段 token 跟 A 一致也无所谓——hash 链已经走到这里，
     不可能撞到 A 的任何 hash（A 的 block_2 根本没装满，没有 hash）
  → miss，B 自己分配新 block 来装
```

最终：

- B 的 block_table = `[A.block_0, A.block_1, B 新分配的 block_2]`，**前 8 个 token 的 KV 完全复用 A 的**，B 只需要 prefill 后 3 个 token；
- A.block_0、A.block_1 的 ref_cnt 各 +1（变成 2），它们既被 A 持有也被 B 持有；
- A 完成后 A.block_0/1 的 ref_cnt 减回 1，B 完成后才归零回 free queue。

可以看到链式哈希的关键性质：**在第 9 个 token 处（"春天" vs "秋天"）才真正开始不同，而那个 token 落在 block_2，所以前两个 block 的哈希一定相等，前 8 个 token 必然命中**——前缀对齐到 block 边界这件事完全是哈希链结构天然带来的，不需要额外比较 token。

---

## 4.4 `KVCacheManager`：调度器看到的"内存管理器"

文件：`vllm/v1/core/kv_cache_manager.py`

调度器（`Scheduler`）每一轮调度循环都干这两件事：

1. 想给请求 `req` 加塞 `n` 个新 token，**KVCacheManager 你帮我看看够不够 block，分给我吧**；
2. 如果请求结束/被抢占了，**KVCacheManager 你把它的 block 还回 pool**。

对应三个核心方法：`get_computed_blocks`（先查前缀缓存）、`allocate_slots`（真正分配）、`free`（释放）。

下面这张图先把它在调度器一次 step 里的位置画清楚：

```
   Scheduler.schedule()  一次循环
     │
     │  ① 新来的请求 req（或 running 队列里继续生成的请求）
     ▼
   KVCacheManager.get_computed_blocks(req)        ── 4.4.1
     │  返回：(命中前缀的 block 列表, 命中的 token 数)
     ▼
   KVCacheManager.allocate_slots(req, n_new_tokens, ...)  ── 4.4.2
     │  内部委托给 coordinator → BlockPool
     │  返回：新分配 / 命中的 block ids
     ├─ 不够分 ──> 返回 None ──> Scheduler 触发 preempt（抢占某条请求）
     ▼
   把这些 block_ids 写进 worker 端的 BlockTable tensor
   （由第 5 章详细讲）
     │
     │  ... 执行 model forward & 生成新 token ...
     │
     ▼
   KVCacheManager.free(req)                       ── 4.4.3
     │  请求结束 / 被抢占时调用
     ▼
   把 block 还回 BlockPool.free_block_queue
```

> 名词速通：**"committed prefix"**（已 commit 的前缀）= 已经被算过 K/V 并写到 KV cache、且 block 已经满的那部分 token；**"preempt"**（抢占）= 显存吃紧时，调度器把某条优先级低的请求暂时踢出去（其 KV cache 释放或 swap 到 CPU）让位给新请求。

注意上面图里出现了一个新角色 `coordinator`（也就是 `KVCacheCoordinator`）。后面三节代码里会反复看到 `self.coordinator.xxx(...)`，所以在 4.4.1 之前先开个小插曲把它讲清楚。

### 插曲：KV cache group 与 coordinator

`coordinator` 来自 `vllm/v1/core/kv_cache_coordinator.py`，夹在 `KVCacheManager` 和底层的 `BlockPool` / `SingleTypeKVCacheManager` 之间。它的存在是为了应付一类特殊模型——**一个模型里同时跑好几种结构不同的 KV cache**。

#### 什么叫一个 "KV cache group"？

**一个 group = 一种结构相同、可以共用一个 BlockPool 管理的 KV cache**。绝大多数模型只有一个 group，但在以下场景里会出现多 group：

| 多 group 场景 | 来源 |
|---------------|------|
| **encoder-decoder 模型**（T5、BART） | self-attention 一份 KV、cross-attention 一份 KV——两个 group |
| **混合架构模型**（Gemma 2、部分 Llama 变种） | 全注意力层一组、滑窗注意力层另一组——两个 group |
| **多种 sliding window 大小并存** | 4k 窗口、8k 窗口各一组 |
| **混合 Mamba + Transformer**（Jamba） | Transformer 层一组 KV、Mamba 层一组 SSM state |
| **纯 Llama / Qwen / DeepSeek**（最常见） | 只有一种 self-attention KV——**只有 1 个 group**，是退化情形 |

每个 group **各自拥有一份**：

- `BlockPool`（独立的物理 block 池）
- `SingleTypeKVCacheManager`（专门管这一种 cache 的分配/释放）
- 每条请求在这个 group 里独立的一份 `block_table`（逻辑 block → 物理 block 映射）

> "single type" 是源码里 `SingleTypeKVCacheManager` 的命名来源——"只针对一种 KV cache 类型"。它和 "group" 在本章语境下是同一回事，只是从两个角度起的名字。

#### coordinator 到底在协调什么？

Scheduler 不想关心模型有几个 group，它就想说**"给请求 A 加 5 个 token 的位置"**。`KVCacheCoordinator` 替它把同一条命令**按组分发**给每个 `SingleTypeKVCacheManager`，再把回来的结果**聚合**成一个统一回答。不同操作的聚合规则不一样：

| coordinator 方法 | 聚合规则 | 含义 |
|-----------------|----------|------|
| `get_num_blocks_to_allocate` | **求和** | 所有 group 各需多少新 block，加起来才知道 free pool 够不够 |
| `allocate_new_blocks` | **分发** | 每个 group 各自从自己的 BlockPool 拿 block，结果按 group 分桶返回 |
| `find_longest_cache_hit` | **取最短**（取交集） | 必须 **所有 group 同时命中** 才算真命中 |
| `free` | **逐组转发** | 把请求在每个 group 占的 block 各自反序释放 |

第三条特别关键：**前缀命中必须按"最短的那个 group"对齐**。设想 self-attn 能命中 8 个 token、cross-attn 只能命中 4 个，那 prefill 时第 5~8 个 token 仍然要算 cross-attn 的 K/V，等于没省到底。所以 coordinator 取交集（逐 token 比对每个 group 的命中长度、取最小值），才能保证"被复用的那部分 token 全套 KV 都能跳过重算"。

#### 三层关系一图看清

```
Scheduler                                  ← 不知道有几个 group
   │  allocate_slots / get_computed_blocks / free
   ▼
KVCacheManager                             ← 暴露给 Scheduler 的统一接口
   │  把请求转发给 coordinator
   ▼
KVCacheCoordinator                         ← 按 group 分发 + 聚合 ★ 本插曲主角 ★
   │  for group in groups:
   │      single_managers[group].xxx(...)
   ▼
SingleTypeKVCacheManager × N               ← 每个 group 一个
   │
   ▼
BlockPool × N                              ← 每个 group 一个
```

#### 读后面三节的诀窍

如果你跑的是 Llama / Qwen 这类**单 group 模型**（绝大多数情况），可以直接把 `self.coordinator.xxx(...)` 脑补成 `block_pool.xxx(...)`——语义完全等价，只是多了一层"假装的循环"。只有真去看 T5、Gemma 2 这类多 group 模型的代码时，才需要展开来按上面那张表理解 coordinator 的聚合行为。

### 4.4.1 `get_computed_blocks`：先看 prefix cache

```183:223:vllm/vllm/v1/core/kv_cache_manager.py
    def get_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int]:
        """查询本请求可以直接复用的"已算好"（即被缓存的）block。
        注意：能被复用的 block 必须是已装满的。
        ...
        """
        if not self.enable_caching or request.skip_reading_prefix_cache:
            return self.empty_kv_cache_blocks, 0

        # 注意：如果 prompt 全部命中缓存，必须保留最后一个 token 重算，
        # 才能拿到 logits 用于采样下一个 token。所以 max_cache_hit_length
        # 设为 prompt_length - 1。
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

逻辑很简单：把 prompt 按 `block_size` 切成段、按 4.3.4 的链式哈希算每段的 `block_hash`，逐段查 `cached_block_hash_to_block`，返回**能连续命中的最长前缀**（一旦中间某段 miss，后面就不能再用了，因为 hash 链断了）。

返回值有两个：
- `computed_blocks`：命中的前缀 block 列表（这些 block 当前可能在 free queue 里也可能不在，等 `allocate_slots` 里 `touch()` 一下统一处理）；
- `num_new_computed_tokens`：命中的 token 数 = `len(computed_blocks) * block_size`。

> 注意一个微妙细节：`max_cache_hit_length = request.num_tokens - 1`。如果 prompt 全部命中缓存，最后一个 token 必须保留给 prefill（预填充）重算 —— 否则 prefill 不会跑、就拿不到这一步的 logits（每个候选 token 的得分），也就没办法采样出下一个生成的 token。这是注释里那句话的意思。

### 4.4.2 `allocate_slots`：核心分配逻辑

`allocate_slots` 是本章最关键的方法。剥掉一些边界情况（corner case）后骨架就两步：

```
① 算"我现在还需要多少新 block 才够装新 token"
   ├─ 减去前缀缓存命中的部分（这些不用新分配，直接拿）
   └─ 减去 sliding window attention 跳过的部分（窗口外的 token 不需要新 block）
② 比较 num_blocks_to_allocate 和 free pool 的剩余量
   ├─ 不够  → 返回 None（让 Scheduler 触发 preempt 抢占某条请求腾地方）
   └─ 够    → ③ 把命中的前缀 block 接进 request 的 block_table（touch，ref_cnt += 1）
              ④ 从 free pool 真正 popleft_n 出新 block（ref_cnt = 1）
              ⑤ 把新装满的 block 用 cache_full_blocks 登记进哈希表（以便后面别人命中）
              ⑥ 返回新 block 列表给 Scheduler
```

> sliding window attention（滑动窗口注意力）：一种常见的注意力变体，每个 token 只看自己前面有限范围内（比如 4096 个）的历史 token，超出窗口的 KV 不再需要 —— 这样 KV cache 就有上限，老 block 可以被回收。本章只需要知道"它会让某些老 block 不再被引用"即可，细节不展开。

关键片段：

```384:416:vllm/vllm/v1/core/kv_cache_manager.py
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
            # 显存不够，无法分配新 block
            return None

        if (
            new_computed_block_list is not self.empty_kv_cache_blocks.blocks
            or num_external_computed_tokens > 0
        ):
            # 先把命中的前缀 block 接到 request 当前的 block 列表中，
            # 避免出现"前缀已经登记一半，新 block 又分配失败"的中间态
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

`coordinator` 在这里干了三件事：

1. **`get_num_blocks_to_allocate`**：算清楚"为了给新 token 腾出 slot，到底需要再分配多少**新**的 block"。注意这里是减去了 prefix cache 命中部分的，所以前缀越长、要新分配的就越少。
2. **`allocate_new_computed_blocks`**：把 prefix cache 命中的那些 block "登记"到这条请求的 block_table 里（不去 free pool 抢新的，只是 `touch()` 让 `ref_cnt += 1`，把它们从"待 evict"状态拉回"在用"状态）。
3. **`allocate_new_blocks`**：调 `block_pool.get_new_blocks` 真正从 free pool 头部 pop 出 `num_blocks_to_allocate` 个新 block，挂在 request 的 block_table 末尾。

> **block_table 是什么？** 每条请求私有的一个数组 `[block_id_0, block_id_1, ...]`，记录"这条请求逻辑上第 k 个 block 对应物理 block 的 id"。整个调度器层面 vLLM 维护的是 KVCacheBlock 对象，但 GPU 端只认 block_id 整数；所以 `allocate_slots` 返回的 `KVCacheBlocks` 最终会被翻译成 block_id 列表写到 GPU 上的 BlockTable tensor 里。详见第 5 章。

最终 `allocate_slots` 返回的 `new_blocks` 列表（"这一轮新增到 request 的 block_table 末尾的 block"）就是 Scheduler 拿去写到 worker 端 BlockTable 的输入。

**例子：B 命中前缀 + 不够 block 触发抢占的端到端走查**

仍设 `block_size = 4`，`num_gpu_blocks = 6`（`#0` 是 null block）。继续上一节 4.3.4 的场景：A 已经在跑，占用了 `#1`（满，hash=0xAAAA）+ `#2`（满，hash=0xBBBB）+ `#3`（半满，token 8~10）。哈希表里有 `{0xAAAA→#1, 0xBBBB→#2}`。free queue：

```
fake_head ⇄ #4 ⇄ #5 ⇄ fake_tail        num_free_blocks = 2
```

### 场景一：B 来了，prompt 是 11 个 token，前 8 个 token 跟 A 完全相同

```
[Step 1] Scheduler 调 get_computed_blocks(B)
   ─ 算 B 的 block_hash 链:
       B.block_0 hash = 0xAAAA  → 命中 #1
       B.block_1 hash = 0xBBBB  → 命中 #2
       B.block_2 hash = 0xDDDD  → miss
   ─ 注意 max_cache_hit_length = 11 - 1 = 10，但前缀只能命中到 block 边界，
     所以最多命中 8 个 token（2 个满 block）
   返回: (computed_blocks=[#1, #2], num_new_computed_tokens=8)

[Step 2] Scheduler 调 allocate_slots(B, n_new_tokens=11-8=3, ...)
   ─ get_num_blocks_to_allocate:
       B 一共需要 ceil(11/4) = 3 个 block
       减去命中的 2 个 → 还需 1 个新 block
   ─ free_block_queue 当前还有 2 个 block (≥ 1)，够分 ✔
   ─ allocate_new_computed_blocks([#1, #2]):
       touch(#1): #1 不在 free queue（A 还在用 ref_cnt=1）→ 不 remove，ref_cnt: 1→2
       touch(#2): 同上，ref_cnt: 1→2
       把 #1, #2 接到 B 的 block_table 末尾
   ─ allocate_new_blocks(...) → get_new_blocks(1)
       popleft_n(1) 拿到 #4
       _maybe_evict_cached_block(#4): #4._block_hash 为 None，跳过
       #4.ref_cnt = 1
   ─ B 的 block_table = [#1, #2, #4]
   返回: new_blocks = [#4]

[Step 3] B 跑 prefill（只算后 3 个 token，前 8 个直接读 #1 #2 的 KV）
         3 个 token 写到 #4 的 slot 0~2，#4 还没满，没算 hash

[结果] 节省了 8 个 token 的 attention 计算，仅多用 1 块新显存
```

### 场景二：又来了请求 C，但 free queue 只剩 1 个 block 不够分

接着上面，B 已经在跑（#1 #2 ref_cnt=2，#4 ref_cnt=1），free queue 现在是：

```
fake_head ⇄ #5 ⇄ fake_tail        num_free_blocks = 1
```

C 是个 20-token 的全新 prompt（无前缀命中）：

```
[Step 1] get_computed_blocks(C) → ([], 0)，无命中

[Step 2] allocate_slots(C, n_new_tokens=20, ...)
   ─ get_num_blocks_to_allocate: ceil(20/4) = 5 个新 block
   ─ free_block_queue 只有 1 个 block (< 5) → 显存不够
   ─ 返回 None

[Step 3] Scheduler 看到 None 后触发 preempt(B)
   ─ KVCacheManager.free(B):
       SingleTypeKVCacheManager.free(B):
         req_blocks = [#1, #2, #4]
         ordered_blocks = reversed → [#4, #2, #1]
         block_pool.free_blocks([#4, #2, #1]):
           #4.ref_cnt: 1→0；#2.ref_cnt: 2→1（A 还在用，不入队）；
           #1.ref_cnt: 2→1（同上）
           append_n([#4]) → 只有 #4 真正回到 free queue
   ─ free queue 现在: fake_head ⇄ #5 ⇄ #4 ⇄ fake_tail   num_free_blocks = 2
   ★ 注意：#4 排在 #5 后面（队尾方向），因为它是 reversed 后第一个被 append 的，
     按 append_n 的实现，排在队尾的"序列尾 block 优先"——下次 popleft 从 #5 开始 ★

[Step 4] B 重新排队，等显存够了再跑 prefill 重算（前缀命中仍可复用 #1 #2）

[Step 5] C 重新调 allocate_slots:
   仍然只有 2 个 free block (< 5)，C 也不够 → 继续 preempt 别人
   或：等 A 跑完再分配
```

这两个场景把 4.4 节的三大动作（`get_computed_blocks` / `allocate_slots` / `free`）串起来了。**`allocate_slots` 返回 `None` 的瞬间就是前缀缓存"省下的显存还不够新请求开销"的临界信号**——Scheduler 收到 `None` 后立刻触发抢占，反向释放某条已 running 请求的 block 来腾地方。

### 4.4.3 释放：`free`

请求生成结束 / 被抢占时调用：

```436:444:vllm/vllm/v1/core/kv_cache_manager.py
    def free(self, request: Request) -> None:
        """释放分配给该请求的 block。
        我们按"反向"顺序释放：开启缓存时，序列尾部的 block 会被
        优先 evict（因为它们最不可能被新请求命中）。

        参数:
            request: 要释放 block 的请求。
        """
        self.coordinator.free(request.request_id)
```

`KVCacheManager.free` 自己只甩给 `coordinator.free`，真正干活的在 `single_type_kv_cache_manager.py` 的 `SingleTypeKVCacheManager.free`：

```299:314:vllm/vllm/v1/core/single_type_kv_cache_manager.py
    def free(self, request_id: str) -> None:
        """
        释放该请求所占用的 block。

        参数:
            request_id: 请求 ID。
        """
        # 默认 []：处理"请求还没分配过 block 就被中止"的情况
        req_blocks = self.req_to_blocks.pop(request_id, [])

        # 反向释放：让序列尾的 block 排在最前面，
        # 这样它们会先入 free queue 队头，最先被 evict
        ordered_blocks = reversed(req_blocks)

        self.block_pool.free_blocks(ordered_blocks)
```

注意中间那一行 **`ordered_blocks = reversed(req_blocks)`**：这条请求原来的 block_table 是 `[blk_0, blk_1, ..., blk_n-1]`（按逻辑 token 顺序），`reversed` 之后变成 `[blk_n-1, ..., blk_1, blk_0]`，再丢给 `block_pool.free_blocks`。结合 4.3.3 节那段对入队顺序的解释：

```
free_blocks 的 ordered_blocks 参数:
                  ┌─ 第 1 个 ─┐                    ┌─ 最后 1 个 ─┐
   reversed 后:  [ blk_{n-1}, blk_{n-2}, ..., blk_1, blk_0           ]
                    序列尾                              公共前缀的开头
                    价值低（独有）                       价值高（可被复用）

经过 free_blocks → free_block_queue.append_n 后，自由链表变成:
   fake_head ⇄ ... ⇄ blk_{n-1} ⇄ blk_{n-2} ⇄ ... ⇄ blk_1 ⇄ blk_0 ⇄ fake_tail
              （之前已有的）   ↑队头近：先牺牲    ↑队尾远：最后牺牲
```

结果就是：

- **队头**（下次 `popleft_n` 第一个被掏走、内容被覆盖）= 这条请求的"序列尾 block" —— 大概率是某个独特生成结果，对其他请求没有复用价值；
- **队尾**（最晚才会被覆盖）= 这条请求的"序列头 block" —— 大概率包含 system prompt / 公共前缀，最值得保留以备命中。

这就是 vLLM 那个"近似 LRU + prefix-aware"策略的物理实现：**释放方向倒过来、再 append 到尾部**，三行代码完成。

> 复习：为什么 `free` 链路上多出 `SingleTypeKVCacheManager` 这一层？参见 4.4 节那个"插曲：KV cache group 与 coordinator"——每个 KV cache group 各有一个 `SingleTypeKVCacheManager`，`coordinator` 把它们组合起来。单 group 模型下，`SingleTypeKVCacheManager.free` 就等价于"对唯一的 BlockPool 调一次 `free_blocks(reversed(...))`"。

---

## 4.5 整张图：一个 block 的生命周期

把前面四节串起来，看一个物理 block 的状态机：

```
                  ┌──────────────┐
                  │  引擎启动     │
                  │ blocks 全部   │
                  │ 串入 free_q   │
                  └──────┬───────┘
                         │ popleft_n
                         ▼
   ┌──────────────────────────────────────────────────────┐
   │           ALLOCATED (ref_cnt ≥ 1)                    │
   │   ┌───────────┐                                      │
   │   │ 写满前     │─────────────cache_full_blocks───────┐│
   │   │ (无 hash)  │                                    ││
   │   └─────┬─────┘                                     ││
   │         │ block 装满 block_size 个 token            ▼│
   │   ┌───────────────────────────────┐                  │
   │   │ 写满后 (有 hash, 在 cache 表)   │                  │
   │   └───────────────────────────────┘                  │
   └──────┬──────────────────────────────────┬────────────┘
          │ free_blocks                      │ touch（再被命中）
          │ ref_cnt -= 1, ref_cnt == 0       │ ref_cnt += 1
          ▼                                  │
   ┌──────────────────────────────────────┐  │
   │ FREE & CACHED  (ref_cnt == 0)        │  │
   │   - 在 free_block_queue 里 (排队待覆盖)│   │
   │   - 在 cached_block_hash_to_block 里 │──-┘
   │     (内容还在，可被命中)               │
   └──────┬──────────────────────────────┘
          │ 太久没被命中，被 popleft_n 拿出去
          │ → _maybe_evict_cached_block → reset_hash
          ▼
     回到 ALLOCATED（被新请求覆盖，开始新一轮生命）
```

整个调用栈再看一遍：

```
┌──────────────────────────────────────────────────────────────┐
│   Scheduler (一个调度循环)                                     │
└──┬──────────────────────────────────────────┬────────────────┘
   │ get_computed_blocks(req)                 │ free(req)
   │ allocate_slots(req, n)                   │
   ▼                                          ▼
┌──────────────────────────────────────────────────────────────┐
│   KVCacheManager  (vllm/v1/core/kv_cache_manager.py)         │
│   - 暴露给 Scheduler 的"系统调用"层                             │
└──────────────────────┬───────────────────────────────────────┘
                       │ 委托
                       ▼
┌──────────────────────────────────────────────────────────────┐
│   KVCacheCoordinator  (跨 KV cache group 的批处理层)           │
│   ─────────────────────                                      │
│   逐 group 调 SingleTypeKVCacheManager 然后聚合                │
└──────────────────────┬───────────────────────────────────────┘
                       │ free / allocate / cache_blocks
                       ▼
┌──────────────────────────────────────────────────────────────┐
│   BlockPool   (vllm/v1/core/block_pool.py)                   │
│   ────────                                                   │
│   - blocks: list[KVCacheBlock]            （所有物理 block）   │
│   - free_block_queue                      （双向链表 LRU）     │
│   - cached_block_hash_to_block            （prefix cache）    │
│   - null_block                            （占位 block）      │
└──────────────────────┬───────────────────────────────────────┘
                       │ 操作
                       ▼
┌──────────────────────────────────────────────────────────────┐
│   KVCacheBlock × N    (vllm/v1/core/kv_cache_utils.py)       │
│   一个 block 的元数据：block_id / ref_cnt / _block_hash /      │
│   prev_free_block / next_free_block / is_null                │
└──────────────────────────────────────────────────────────────┘
```

这一章你应该清楚了：**vLLM 在 Python 层完整地复刻了一个"操作系统页内存管理器"**，所有"申请、释放、复用、命中、淘汰"的策略都在这里完成，零 GPU 开销。它配合第 3 章的 KV cache 张量布局、第 5 章的 BlockTable tensor + slot_mapping，构成了 PagedAttention 的完整内存管理栈。

下一章看这些"逻辑分配结果"是怎么变成 GPU 上能用的 `block_table` tensor 的。