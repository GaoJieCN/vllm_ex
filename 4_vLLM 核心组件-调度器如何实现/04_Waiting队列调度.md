# 04 Waiting 队列调度

## 本文档是干什么的

上一篇我们看完了 `schedule()` 函数的"上半场"——对 Running 队列的调度。如果上半场顺利（没有发生抢占、`token_budget` 还有剩），调度器会接着进入"下半场"：**对 Waiting 队列中的请求做调度**。

这一阶段的难点比上半场多：

- 需要考虑 **Prefix Caching（前缀缓存）** 的命中；
- 需要先确定 prompt 中已经有多少 token 是不用重算的；
- 需要在 KV Cache 申请失败时直接退出（而不是抢占）。

读完本文档你将能够：

1. 复述 Waiting 队列调度的前置条件（preempted_reqs 必须为空）；
2. 解释 `num_computed_tokens` 在 prefix caching 场景下是怎么从 0 跳到一个正数的；
3. 看懂为什么 Waiting 队列调度失败时是 `break` 而不是抢占；
4. 区分 `scheduled_new_reqs` 与 `scheduled_resumed_reqs` 的不同含义。

## 一、调度 Waiting 的两个前置条件

打开 [scheduler.py:568-573](../vllm-main/vllm/v1/core/sched/scheduler.py#L568-L573)：

```python
# Next, schedule the WAITING requests.
if not preempted_reqs and self._pause_state == PauseState.UNPAUSED:
    step_skipped_waiting = create_request_queue(self.policy)

    while (self.waiting or self.skipped_waiting) and token_budget > 0:
        if len(self.running) == self.max_num_running_reqs:
            break
        ...
```

只有以下两个条件**同时**满足时，才会调度 Waiting 队列：

1. **`preempted_reqs` 为空**：上半场没有发生抢占。  
   理由：如果显存已经紧张到要踢人，再把 Waiting 里的新请求拉进来只会让情况更糟。
2. **`token_budget > 0`**：本时间步还有 token 配额。

进入 while 之后，还要满足：

3. **`self.waiting` 或 `self.skipped_waiting` 非空**；
4. **`len(self.running) < max_num_running_reqs`**：不能超过最大并发请求数。

## 二、流程总览

下面这张图按时间顺序梳理了 Waiting 调度的内部步骤。建议你在阅读源码时一边对照这张图，一边定位"我现在到哪一步了"：

```
   while (有 waiting 请求且 token_budget > 0):
     │
     ├─ 1) peek_request()：偷看队首请求 X
     │
     ├─ 2) Prefix Caching 查询：
     │       new_computed_blocks, num_new_local_computed_tokens
     │       (+ 外部 KV connector 命中量)
     │
     ├─ 3) 计算本步要算的 num_new_tokens
     │       = num_tokens - num_computed_tokens
     │       ↳ 受 long_prefill_token_threshold、token_budget 限制
     │
     ├─ 4) 申请 KV Block：allocate_slots(...)
     │       └─ 失败：break（不抢占）
     │
     ├─ 5) pop_request()：正式从 waiting 移除
     │
     ├─ 6) 把请求加入 self.running
     │       └─ 原 WAITING → scheduled_new_reqs
     │       └─ 原 PREEMPTED → scheduled_resumed_reqs
     │
     └─ 7) 记账：req_to_new_blocks / num_scheduled_tokens / token_budget -= ...
            status = RUNNING；request.num_computed_tokens = num_computed_tokens
```

## 三、第一步：偷看队首请求

```python
# scheduler.py:578
request = request_queue.peek_request()
```

注意是 `peek_request`（**只看不取**）而不是 `pop_request`，因为我们要先判断能不能给它分配显存。如果分配失败就要原封不动地把它留在队首；只有在确认能调度后才会真正 `pop_request`。

> Python 类比：`peek_request` 相当于 `deque[0]`，`pop_request` 相当于 `deque.popleft()`。

## 四、第二步：前缀缓存查询

这是 Waiting 队列调度独有的一块逻辑——Running 请求肯定已经算过了一些 token，不需要再去"命中前缀缓存"，但 Waiting 请求是新来的，需要先看看自己的 prompt 开头能不能找到现成的 KV Cache。

源码（[scheduler.py:613-656](../vllm-main/vllm/v1/core/sched/scheduler.py#L613-L656)）：

```python
num_external_computed_tokens = 0
load_kv_async = False

if request.num_computed_tokens == 0:
    # 1) 在本地（同一进程的 Block Pool）查命中
    new_computed_blocks, num_new_local_computed_tokens = \
        self.kv_cache_manager.get_computed_blocks(request)

    # 2) 如果配置了外部 KV Connector（例如跨节点），再查外部
    if self.connector is not None:
        ext_tokens, load_kv_async = (
            self.connector.get_num_new_matched_tokens(
                request, num_new_local_computed_tokens))
        ...
        num_external_computed_tokens = ext_tokens

    # 3) 命中的 token 总数 = 本地命中 + 外部命中
    num_computed_tokens = (num_new_local_computed_tokens
                           + num_external_computed_tokens)
else:
    # 这条分支专用于"异步 KV 传输"完成后的请求：
    # 它的 num_computed_tokens 已经被异步过程提前设好
    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
    num_new_local_computed_tokens = 0
    num_computed_tokens = request.num_computed_tokens
```

### 4.1 怎么理解 `get_computed_blocks`？

`KVCacheManager` 内部维护着一个"哈希表"，键是"前缀 token 序列的哈希值"，值是对应的 Block。它会：

1. 对请求 prompt 的前几个 Block 大小的 token 序列分别算哈希；
2. 如果某个哈希在表里查得到，就说明这段 KV Cache 已经存在 → 可以直接复用。

```
    Prompt = [T1, T2, T3, T4, T5, T6, T7, T8, T9, ...]
                ┌──────block1──────┐ ┌──────block2──────┐
                |    16 个 token   | |    16 个 token   |
                hash(b1)? 命中     hash(b2)? 未命中
    
    结果：num_new_local_computed_tokens = 16
    （只有 block1 是命中的；block2 及之后需要计算）
```

### 4.2 一个具体例子

假设有两条请求：

- 请求 A：`"请翻译以下段落：" + "I have a dream"`
- 请求 B：`"请翻译以下段落：" + "To be or not to be"`

A 先到，它的 prompt 已经全部 prefill 完毕，KV Cache 留在了 Block Pool 里。  
B 后到，调度时：

```
get_computed_blocks(B) → 发现"请翻译以下段落："这部分前缀的哈希命中 → 复用 A 留下的 Block
num_new_local_computed_tokens = 8  （假设这段中文是 8 个 token）
num_computed_tokens = 8
```

下一步算 `num_new_tokens` 时，就只需要算 `"To be or not to be"` 那部分了，节省的就是前缀部分的算力。

## 五、第三步：计算 `num_new_tokens`

```python
if load_kv_async:
    # 异步 KV 传输模式：本步不真正算 token，先占位
    assert num_external_computed_tokens > 0
    num_new_tokens = 0
else:
    # 总 token 数 - 已经计算过的 token 数
    num_new_tokens = request.num_tokens - num_computed_tokens

    threshold = self.scheduler_config.long_prefill_token_threshold
    if 0 < threshold < num_new_tokens:
        num_new_tokens = threshold

    # 如果没启用 chunked prefill，且预算装不下整段，就直接停止
    if (not self.scheduler_config.enable_chunked_prefill
            and num_new_tokens > token_budget):
        break

    num_new_tokens = min(num_new_tokens, token_budget)
    assert num_new_tokens > 0
```

观察点：

- 与 Running 阶段类似，受 `long_prefill_token_threshold` 与 `token_budget` 共同约束。
- **如果禁用了 chunked prefill 而预算又装不下**，调度器选择直接 `break`——而不是切一小段——因为不切的话只能等下一时间步整个 prompt 一起 prefill。
- **`load_kv_async`** 是 P/D 分离（Prefill/Decode 分布在不同实例）场景下的特殊路径，本章可暂时忽略。

## 六、第四步：申请 Block

```python
new_blocks = self.kv_cache_manager.allocate_slots(
    request,
    num_new_tokens,
    num_new_computed_tokens=num_new_local_computed_tokens,
    new_computed_blocks=new_computed_blocks,
    num_lookahead_tokens=effective_lookahead_tokens,
    num_external_computed_tokens=num_external_computed_tokens,
    delay_cache_blocks=load_kv_async,
    num_encoder_tokens=num_encoder_tokens,
)

if new_blocks is None:
    # 注意：这里不抢占，而是直接 break！
    if request.has_encoder_inputs:
        self.encoder_cache_manager.free(request)
    break
```

### 6.1 为什么不抢占？

- **设计原则**：Running 请求拥有"既得利益"，相比之下 Waiting 队列的请求是"潜在工作"。"用现有 Running 请求的资源去喂一个还没开始的新请求"违背了"已开始优先"原则。
- **工程原因**：Waiting 调度发生在"`preempted_reqs` 为空"的前提下。如果这里又允许抢占，会让调度逻辑出现两段截然不同的抢占语义，难以维护。

所以这里的策略很简单：**装不下就停手**，剩余的 waiting 请求留给下一时间步。

## 七、第五~七步：调度成功后的"上岗"流程

```python
# 5) 真正从队列移除
request = request_queue.pop_request()

if load_kv_async:
    # 异步 KV：进入 WAITING_FOR_REMOTE_KVS 状态，不立即跑模型
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    step_skipped_waiting.prepend_request(request)
    request.num_computed_tokens = num_computed_tokens
    continue

# 6) 加入 running
self.running.append(request)
if request.status == RequestStatus.WAITING:
    scheduled_new_reqs.append(request)
elif request.status == RequestStatus.PREEMPTED:
    scheduled_resumed_reqs.append(request)
else:
    raise RuntimeError(f"Invalid request status: {request.status}")

# 7) 记账
req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(request_id)
num_scheduled_tokens[request_id] = num_new_tokens
token_budget -= num_new_tokens
request.status = RequestStatus.RUNNING
request.num_computed_tokens = num_computed_tokens
```

### 7.1 `scheduled_new_reqs` vs `scheduled_resumed_reqs`

- 原状态是 `WAITING`：**第一次**被调度 → `scheduled_new_reqs`。  
  下游 Executor 会收到完整的请求数据（prompt、采样参数等），因为它从没见过这个请求。
- 原状态是 `PREEMPTED`：**被抢占后复活**的请求 → `scheduled_resumed_reqs`。  
  Executor 可能还缓存着它的元数据，但这个请求的进度（`num_computed_tokens`）已经在被抢占时清零了，所以本质上和"新请求"差不多。

之所以分两个列表，是为了下游做精细的数据传输优化（详见下一篇文档 05 中关于 `NewRequestData / CachedRequestData` 的讨论）。

### 7.2 `request.num_computed_tokens = num_computed_tokens` 的含义

注意这里只是写入"前缀缓存命中的部分"。`num_new_tokens` 本身要在 `schedule()` 末尾的 `_update_after_schedule()` 里再加上。两者加起来才是本步结束后的总进度。

## 八、用一个例子串起来

假设状态：

```
   waiting = [W1(prompt=20 tokens, 前缀缓存命中 8), W2(prompt=50, 无命中)]
   running = []   token_budget = 30
   max_num_running_reqs = 4
```

**迭代 1：处理 W1**

```
peek → W1
get_computed_blocks → num_new_local_computed_tokens = 8
num_computed_tokens = 8
num_new_tokens = 20 - 8 = 12
min(12, 30) = 12
allocate_slots(12 tokens) → 成功
pop_request → W1 出队
running = [W1]，W1.status = RUNNING
scheduled_new_reqs = [W1]
num_scheduled_tokens = {W1: 12}
token_budget = 30 - 12 = 18
W1.num_computed_tokens = 8   ←（注意是 8，不是 8+12）
```

**迭代 2：处理 W2**

```
peek → W2
num_new_local_computed_tokens = 0
num_computed_tokens = 0
num_new_tokens = 50 - 0 = 50
受 token_budget 限制：min(50, 18) = 18
allocate_slots(18 tokens) → 成功
pop_request → W2 出队
running = [W1, W2]
scheduled_new_reqs = [W1, W2]
num_scheduled_tokens = {W1: 12, W2: 18}
token_budget = 18 - 18 = 0
W2.num_computed_tokens = 0
```

**迭代 3：`token_budget == 0`，while 退出**

本时间步小结：

- 总调度 token 数 = 12 + 18 = 30，正好等于 `token_budget` 上限。
- W1 经过这一步后将完成 prompt 的全部 prefill（8 命中 + 12 计算 = 20）。
- W2 在这一步只 prefill 了 18 个 token，剩下 50 - 18 = 32 个要等下一步——典型的 chunked prefill。

## 九、`skipped_waiting` 是什么？

源码里出现了 `self.skipped_waiting` 这条次要队列：

```python
while (self.waiting or self.skipped_waiting) and token_budget > 0:
    ...
    request_queue = self._select_waiting_queue_for_scheduling()
```

它存放那些**因为某种暂时性原因不能现在调度**的请求，例如：

- `WAITING_FOR_REMOTE_KVS`：等远程 KV 传输完成；
- `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`：等待结构化输出语法编译；
- LoRA 配额暂时被占满。

这些请求会被临时放进 `skipped_waiting`，每次进入调度时再检查能否"晋升"回正式调度。本章主线无需深究，知道有这层"暂留区"即可。

## 十、Waiting 与 Running 的对照表

把两阶段并排放一下，区别更清晰：

| 维度 | Running 阶段 | Waiting 阶段 |
| ---- | ------------ | ------------ |
| 是否参与 | 始终参与 | 仅在 `preempted_reqs` 为空时参与 |
| 调度顺序 | 按 `self.running` 下标遍历 | 按 `self.waiting` 队列头出队 |
| Prefix Caching | 不查（已经算过） | 必查，可能大幅减少 `num_new_tokens` |
| 显存不足 | **触发抢占** | 直接 `break`，不抢占 |
| 写入哪个列表 | `scheduled_running_reqs` | `scheduled_new_reqs` 或 `scheduled_resumed_reqs` |
| 状态变化 | 一直 `RUNNING` | `WAITING / PREEMPTED → RUNNING` |
| 边界检查 | 退出条件含 `token_budget > 0` | 退出条件含 `token_budget > 0` 且 `running < max_num_running_reqs` |

## 十一、本节小结

1. Waiting 调度只在"没有抢占发生 + 还有 token 预算"时启动。
2. Prefix Caching 是 Waiting 调度的"省时利器"——`num_computed_tokens` 一开始就可能不为 0。
3. 显存不足时调度器选择直接 `break`，而不是抢占。
4. 进入 running 时，按原状态把请求分别记到 `scheduled_new_reqs` 或 `scheduled_resumed_reqs`。
5. `request.num_computed_tokens` 在这里只赋成"前缀命中的部分"，本步真正算的部分会在 `_update_after_schedule()` 里再补上（见下一篇）。

下一篇文档我们就来谈谈：调度完之后，调度器把这些决策怎么打包成 `SchedulerOutput`，并怎么更新各请求的内部状态。
