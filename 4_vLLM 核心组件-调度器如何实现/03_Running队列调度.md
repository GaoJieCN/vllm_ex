# 03 Running 队列调度

## 本文档是干什么的

这是本章最核心的一篇。前面我们已经把请求送进了 `waiting` 队列，并且了解了调度器的整体结构。现在，我们要真正打开 `Scheduler.schedule()` 这个函数，看看它**在一个时间步里到底做了什么**。

`schedule()` 函数比较长（200+ 行），所以我们把它拆成两部分讲：

- **本文档**：先讲对 **Running 队列**（即正在运行的请求）的调度——为什么先调度它们？怎么算 token？显存不够怎么办（抢占）？
- **下一篇 04**：再讲对 **Waiting 队列**（新请求 / 被抢占请求）的调度，以及前缀缓存的处理。

学完本文档你将能够：

1. 解释为什么 vLLM 把 Running 请求放在调度的最前面；
2. 推导出"这一步要给某个 Running 请求算多少 token"的具体计算式；
3. 讲清楚显存不足时的抢占（Preemption）流程；
4. 看着代码追踪 `token_budget` 是如何被消费的。

## 一、为什么 Running 优先？

设想用户已经在屏幕上看到了模型生成的前半句话，正等着下一个 token。如果调度器突然决定先去伺候一个刚到的新请求，导致这个用户的请求被"卡住"——

- 老用户：屏幕上的文字停在那里，主观体验是"模型死机了"；
- 新用户：等再久都还没开始输出，至少他**已知**自己在排队。

所以 vLLM 选择"**已经开始输出的请求最优先**"。这不是技术决策，而是产品决策。技术实现上就体现在 `schedule()` 函数里：**先一整段 `while` 循环处理 `self.running`，结束之后再去处理 `self.waiting`。**

```python
# scheduler.py:388
# First, schedule the RUNNING requests.
req_index = 0
while req_index < len(self.running) and token_budget > 0:
    ...
```

## 二、`schedule()` 入口：初始化几个本地变量

在循环开始之前，函数先准备好几个"小账本"：

```python
# scheduler.py:364-371
# 本轮中即将进入"首次调度"的请求（之前是 WAITING）
scheduled_new_reqs: list[Request] = []
# 本轮中即将"从 PREEMPTED 复活"的请求
scheduled_resumed_reqs: list[Request] = []
# 本轮中继续推进的 Running 请求
scheduled_running_reqs: list[Request] = []
# 本轮被抢占（踢出）的请求
preempted_reqs: list[Request] = []

# req_id -> 本轮为它分配的新 Block 列表
req_to_new_blocks: dict[str, KVCacheBlocks] = {}
# req_id -> 本轮调度它算的 token 数
num_scheduled_tokens: dict[str, int] = {}
# 整个时间步的 token 预算
token_budget = self.max_num_scheduled_tokens
```

这些变量贯穿整个 `schedule()`，最后会被打包成 `SchedulerOutput` 返回。

### 2.1 一图理清四种"被调度"

后文会反复出现"new / resumed / running"三个词，配上抢占的"preempted"一共四种。一图就能记住：

```
                                  ┌── new      （第一次被调度，原状态 WAITING）
                                  ├── resumed  （恢复运行，原状态 PREEMPTED）
   本轮被 schedule() 包含的请求 ──┤
                                  ├── running  （继续推进的 RUNNING 请求）
                                  └── preempted（本轮被踢出，从 RUNNING 变 PREEMPTED）
```

`scheduled_new_reqs / scheduled_resumed_reqs` 都是在调度 Waiting 队列时填的（下一篇文档讲），`scheduled_running_reqs / preempted_reqs` 则是本文档要讲的对象。

## 三、第一阶段：遍历 Running 列表

源码主干（[scheduler.py:388-462](../vllm-main/vllm/v1/core/sched/scheduler.py#L388-L462)，做了简化和中文注释）：

```python
# 第一阶段：调度 RUNNING 队列
req_index = 0
while req_index < len(self.running) and token_budget > 0:
    request = self.running[req_index]

    # ─── 步骤 1：计算这一步该给它算多少 token ───
    # 总共还有多少 token 没算 = 实际总 token 数 - 已计算 token 数
    num_new_tokens = (request.num_tokens_with_spec
                      + request.num_output_placeholders
                      - request.num_computed_tokens)

    # 如果配置了"超长 prompt 一次最多切多少"，则截断
    if 0 < self.scheduler_config.long_prefill_token_threshold < num_new_tokens:
        num_new_tokens = self.scheduler_config.long_prefill_token_threshold

    # 不能超过本轮剩余的 token 预算
    num_new_tokens = min(num_new_tokens, token_budget)

    # 不能让 num_computed_tokens 超出模型最大长度
    num_new_tokens = min(
        num_new_tokens,
        self.max_model_len - 1 - request.num_computed_tokens)

    # 边界情况：没有 token 要算
    if num_new_tokens == 0:
        req_index += 1
        continue

    # ─── 步骤 2：试图为这一段 token 申请显存 Block ───
    while True:
        new_blocks = self.kv_cache_manager.allocate_slots(
            request,
            num_new_tokens,
            num_lookahead_tokens=self.num_lookahead_tokens,
        )
        if new_blocks is not None:
            break                            # 申请成功，跳出 while

        # ─── 步骤 3：申请失败，触发抢占 ───
        if self.policy == SchedulingPolicy.PRIORITY:
            preempted_req = max(
                self.running,
                key=lambda r: (r.priority, r.arrival_time))
            self.running.remove(preempted_req)
            ...
        else:
            # FCFS 策略下，直接踢最后一个
            preempted_req = self.running.pop()

        self._preempt_request(preempted_req, scheduled_timestamp)
        preempted_reqs.append(preempted_req)

        if preempted_req == request:
            # 把自己抢占了，说明已经没人可踢——彻底失败
            break

    if new_blocks is None:
        # 调度失败，跳出整个 while
        break

    # ─── 步骤 4：调度成功，记账 ───
    scheduled_running_reqs.append(request)
    req_to_new_blocks[request.request_id] = new_blocks
    num_scheduled_tokens[request.request_id] = num_new_tokens
    token_budget -= num_new_tokens
    req_index += 1
```

下面我们把这 4 个步骤逐个掰开。

## 四、步骤 1：计算 `num_new_tokens`

这一行是整个调度器最重要的算式，请一定看懂：

```python
num_new_tokens = (request.num_tokens_with_spec
                  + request.num_output_placeholders
                  - request.num_computed_tokens)
```

- `request.num_tokens_with_spec`：当前请求"应该被算的 token 总数"（包括 prompt 和已生成的 output 以及推测解码的 spec token）。
- `request.num_output_placeholders`：异步调度（async scheduling）场景下，提前占位的 output token 数量。普通同步场景下为 0。
- `request.num_computed_tokens`：到目前为止已经被算过的 token 数。

它们相减，得到的就是**"还差几个 token 没算"**。在最直观的 decode 场景里，已经做完 prefill 的请求每步只需多算 1 个 token，所以 `num_new_tokens == 1`。

### 4.1 三层"上限"约束

光知道还差几个不够，调度器还要保证它不超过下面三条上限：

1. **`long_prefill_token_threshold`**：单步最多算多少个 prefill token，用于把超长 prompt 切片（chunked prefill）。
2. **`token_budget`**：整个时间步的全局预算。
3. **`max_model_len - 1 - num_computed_tokens`**：模型上下文长度上限，避免越界。

最终：

```
num_new_tokens = min(
    剩余未计算 token 数,
    long_prefill_token_threshold,   # 若启用
    token_budget,
    max_model_len - 1 - num_computed_tokens
)
```

> **例子**：假设 `request.num_tokens_with_spec=2048`，`num_computed_tokens=1500`，`token_budget=300`，`long_prefill_token_threshold=512`。  
> 那么 `num_new_tokens = min(2048-1500, 512, 300, ...) = 300`，即这一步给它 300 个 token。

### 4.2 什么是 Chunked Prefill？

如果一个 prompt 有 8000 个 token，把它一口气塞 GPU 可能：

- 单步 token 数远超 `token_budget`；
- 让其他 decode 请求一个时间步都跑不上，造成"队头阻塞"。

vLLM 的做法是：**允许把 prefill 切成多块**，比如每次只算 512 个 token，一个 prompt 分成 16 步陆续完成。在调度器层面就体现在 `long_prefill_token_threshold` 这个截断。这就是 **Chunked Prefill（分块预填充）**。

```
   传统做法                        Chunked Prefill
   ┌─────────────────┐            ┌────┐┌────┐┌────┐┌────┐
   │  一步算 8000    │            │512 ││512 ││512 ││... │
   │                 │            │ tk ││ tk ││ tk ││    │
   └─────────────────┘            └────┘└────┘└────┘└────┘
   显存爆炸/卡顿                  每步保持稳定负载
```

## 五、步骤 2：申请 Block

```python
new_blocks = self.kv_cache_manager.allocate_slots(
    request,
    num_new_tokens,
    num_lookahead_tokens=self.num_lookahead_tokens,
)
```

`allocate_slots` 会去 Block Pool（显存块池）里找空闲块，挂到这个请求名下。需要分配的块数大致是：

```
ceil(num_new_tokens / block_size)
```

例如 `block_size=16`，`num_new_tokens=300`，那么需要新增 `ceil(300/16) = 19` 块。

### 5.1 两种结果

- **返回非 None**：分配成功，返回新分配 Block 的句柄；
- **返回 None**：显存不足，无法分配；调度器进入抢占流程。

### 5.2 关于 `num_lookahead_tokens`

如果启用了 **Speculative Decoding（推测解码）**，调度器需要为"草稿模型"产生的若干 spec token 提前留出位置。`num_lookahead_tokens` 就是这部分预留长度。对于本章主线，可以把它当作 0。

## 六、步骤 3：显存不足时的抢占

当 `allocate_slots` 返回 None 时，意味着显存装不下了。这时调度器执行抢占。源码（[scheduler.py:478-510](../vllm-main/vllm/v1/core/sched/scheduler.py#L478-L510)）核心如下：

```python
# 选择"最该被踢"的请求
if self.policy == SchedulingPolicy.PRIORITY:
    # 优先级策略：踢优先级最低 + 到达最晚的
    preempted_req = max(
        self.running,
        key=lambda r: (r.priority, r.arrival_time))
    self.running.remove(preempted_req)
    ...   # 还要回滚之前已经为它分配的 token 预算和 block
else:
    # FCFS：直接踢队列末尾（最后加进来的）
    preempted_req = self.running.pop()

# 真正释放资源
self._preempt_request(preempted_req, scheduled_timestamp)
preempted_reqs.append(preempted_req)

if preempted_req == request:
    # 极端情况：要踢的就是自己
    break
```

`_preempt_request` 干的事是 [scheduler.py:965-985](../vllm-main/vllm/v1/core/sched/scheduler.py#L965-L985)：

```python
def _preempt_request(self, request: Request, timestamp: float) -> None:
    """抢占一个请求，把它放回 waiting 队列。
    注意：调用本函数前必须先把它从 self.running 里移除。
    """
    assert request.status == RequestStatus.RUNNING

    # 1) 释放它占用的所有 KV Cache Block
    self.kv_cache_manager.free(request)
    self.encoder_cache_manager.free(request)

    # 2) 修改状态
    request.status = RequestStatus.PREEMPTED
    request.num_computed_tokens = 0     # 进度归零，下一轮要重算
    if request.spec_token_ids:
        request.spec_token_ids = []
    request.num_preemptions += 1

    # 3) 放回 waiting 队列的"头部"，下一轮优先调度
    self.waiting.prepend_request(request)
```

### 6.1 抢占流程图示

```
   时间步 t 开始：
       running: [R1, R2, R3, R4]   ← R4 是最晚加入的
       waiting: [W1, W2]

   schedule() 想给 R1 多分配 Block，但显存不够：
                              ▼  preempt 队尾
       running: [R1, R2, R3]
       waiting: [R4, W1, W2]       ← R4 被插到 waiting 头部

   再试一次为 R1 分配 → 成功 → 记账并继续。
```

### 6.2 为什么踢"队尾"？

FCFS 下，**最后进入 running 的请求一定是最年轻的**——它"享受"系统资源的时间最短，被中断的"已沉没成本"最小。从公平性的角度，先踢它对系统中其他更老的请求干扰最小。

### 6.3 如果自己把自己踢了？

源码里有这一段：

```python
if preempted_req == request:
    # No more request to preempt.
    break
```

这表示 `self.running` 已经被踢空到只剩当前这一个，再踢就是踢自己——显然行不通。此时**调度本身失败**，跳出 while，本时间步该请求得不到调度。这条逻辑保护了系统不会进入死循环。

## 七、步骤 4：调度成功后的记账

```python
scheduled_running_reqs.append(request)
req_to_new_blocks[request.request_id] = new_blocks
num_scheduled_tokens[request.request_id] = num_new_tokens
token_budget -= num_new_tokens
req_index += 1
```

- 把请求记入 `scheduled_running_reqs`（最终会写到 `SchedulerOutput`）。
- 记录新分配的 Block。
- 从 `token_budget` 中扣掉本次消耗。
- `req_index += 1` 处理下一个 running 请求。

注意 `token_budget` 是循环不变量——每次记账后都会变小，触发 `while req_index < len(self.running) and token_budget > 0` 的退出条件。

## 八、一个完整的小例子

假设：

- `token_budget = 3`
- `block_size = 16`（不关键，这里只算 token 数）
- 当前 running = `[R1(剩 1 token), R2(剩 2 token), R3(剩 5 token)]`
- 没有 long_prefill_token_threshold 限制
- 显存充裕，不会触发抢占

调度过程：

```
迭代 1：处理 R1
  num_new_tokens = min(1, 3) = 1
  申请 block 成功
  scheduled_running_reqs = [R1]
  num_scheduled_tokens = {R1: 1}
  token_budget = 3 - 1 = 2

迭代 2：处理 R2
  num_new_tokens = min(2, 2) = 2
  申请 block 成功
  scheduled_running_reqs = [R1, R2]
  num_scheduled_tokens = {R1: 1, R2: 2}
  token_budget = 2 - 2 = 0

迭代 3：token_budget == 0，退出循环
  R3 这一步得不到调度，留待下一时间步。
```

跑完上半段后，`token_budget == 0`，所以接下来对 waiting 队列的调度也跳过——这一时间步只算了 3 个 token，正好不超预算。

## 九、本节小结

1. `schedule()` 函数**先调度 running 队列**：保障已有用户体验。
2. 每个 running 请求本步要算的 token 数由三层 min 决定：未算完的总量、`long_prefill_token_threshold`、`token_budget`、模型最大长度。
3. 显存不够时触发 **抢占**：FCFS 下踢队尾，Priority 下踢 (priority, arrival_time) 最大者。
4. 抢占动作 = 释放 Block + 状态置为 PREEMPTED + 重置 `num_computed_tokens` + 放回 waiting 头部。
5. 若自己被自己踢，说明无人可踢，本时间步该请求调度失败。
6. 调度成功后扣减 `token_budget`，进入下一个请求或退出循环。

下一篇文档我们会讲：**Running 队列处理完之后，调度器如何接着处理 Waiting 队列**——以及前缀缓存如何让"新请求"也能省掉大部分计算。
