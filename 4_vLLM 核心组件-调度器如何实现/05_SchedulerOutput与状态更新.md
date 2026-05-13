# 05 SchedulerOutput 与调度后的状态更新

## 本文档是干什么的

到上一篇为止，调度器已经决定好"这一时间步要算哪些请求、算多少 token、用哪些 Block"。但这些信息目前还只是分散在 `schedule()` 函数内部的局部变量里。

要把它们传给执行引擎（Executor / Worker）去真正跑模型，就需要打包成一个结构化的对象——`SchedulerOutput`。同时调度器还必须**就地更新每个请求的内部状态**，否则下一时间步的调度就会"分不清状态"。

读完本文档你将能够：

1. 说出 `SchedulerOutput` 包含的字段及其作用；
2. 解释为什么要把请求分成 `NewRequestData` 和 `CachedRequestData` 两种结构；
3. 看懂 `_update_after_schedule()` 函数为什么必须存在；
4. 理解 `is_prefill_chunk` 标志位是怎么算出来的。

## 一、`SchedulerOutput`：调度器的"调度单"

`SchedulerOutput` 定义在 [vllm-main/vllm/v1/core/sched/output.py:178-253](../vllm-main/vllm/v1/core/sched/output.py#L178-L253)。它是一个普通的 dataclass：

```python
@dataclass
class SchedulerOutput:
    # ── 1) 哪些请求本步要执行 ─────────────────────────
    # 第一次被调度的请求（包括 PREEMPTED 复活的）
    scheduled_new_reqs: list[NewRequestData]
    # 之前已经被调度过的请求（数据已缓存在 Worker 端）
    scheduled_cached_reqs: CachedRequestData

    # ── 2) 每个请求本步要算多少 token ─────────────────
    num_scheduled_tokens: dict[str, int]
    total_num_scheduled_tokens: int

    # ── 3) 推测解码相关 ──────────────────────────────
    scheduled_spec_decode_tokens: dict[str, list[int]]

    # ── 4) 多模态编码器输入 ─────────────────────────
    scheduled_encoder_inputs: dict[str, list[int]]

    # ── 5) 公共前缀块数（用于 cascade attention） ────
    num_common_prefix_blocks: list[int]

    # ── 6) 已结束的请求（让 Worker 释放缓存） ────────
    finished_req_ids: set[str]
    free_encoder_mm_hashes: list[str]

    # ── 7) 本步被抢占的请求 ─────────────────────────
    preempted_req_ids: set[str] | None = None

    # ── 8) 结构化输出相关 ───────────────────────────
    has_structured_output_requests: bool = False
    pending_structured_output_tokens: bool = False
    num_invalid_spec_tokens: dict[str, int] | None = None

    # ── 9) KV 连接器、EC 连接器元数据 ───────────────
    kv_connector_metadata: KVConnectorMetadata | None = None
    ec_connector_metadata: ECConnectorMetadata | None = None

    # ── 10) 新分配的 Block ID（用于在 GPU 上清零） ──
    new_block_ids_to_zero: list[int] | None = None
```

字段虽多，但记忆方式很简单：**做什么 / 做多少 / 用哪些资源 / 结束了谁**。

### 1.1 一张分类表

| 类别 | 字段 | 用途 |
| ---- | ---- | ---- |
| 做什么 | `scheduled_new_reqs`, `scheduled_cached_reqs` | 本步要执行的请求 |
| 做多少 | `num_scheduled_tokens`, `total_num_scheduled_tokens` | 各请求算 token 数 |
| 资源 | （req 中的）`block_ids`, `new_block_ids_to_zero` | KV Cache 块 |
| 结束/抢占 | `finished_req_ids`, `preempted_req_ids` | 让 Worker 清理状态 |
| 特殊场景 | `scheduled_spec_decode_tokens`, `scheduled_encoder_inputs`, `num_common_prefix_blocks` 等 | 推测解码、多模态、cascade attention |
| 元数据 | `kv_connector_metadata`, `ec_connector_metadata` | 跨进程/跨节点的 KV 传输 |

## 二、为什么要区分 `NewRequestData` 和 `CachedRequestData`？

这两个类长这样（节选自 [output.py:30-145](../vllm-main/vllm/v1/core/sched/output.py#L30-L145)）：

```python
@dataclass
class NewRequestData:
    req_id: str
    prompt_token_ids: list[int] | None
    mm_features: list[MultiModalFeatureSpec]
    sampling_params: SamplingParams | None
    pooling_params: PoolingParams | None
    block_ids: tuple[list[int], ...]
    num_computed_tokens: int
    lora_request: LoRARequest | None
    prompt_embeds: "torch.Tensor | None" = None
    prefill_token_ids: list[int] | None = None

@dataclass
class CachedRequestData:
    req_ids: list[str]
    resumed_req_ids: set[str]
    new_token_ids: list[list[int]]
    all_token_ids: dict[str, list[int]]
    new_block_ids: list[tuple[list[int], ...] | None]
    num_computed_tokens: list[int]
    num_output_tokens: list[int]
```

差别一目了然：

- **`NewRequestData`** 携带的是**完整的请求元数据**：prompt token、采样参数、多模态特征……  
  目的：让 Worker"认识"这个请求；
- **`CachedRequestData`** 只携带"**增量信息**"：本步新分配的 Block、新生成的 token、新的计算位置等。  
  目的：Worker 在之前的调度步已经收到过这个请求的元数据，再传一次纯属浪费——只发 diff 就够了。

> **类比**：第一次拜访客户时要给他完整名片（NewRequestData），之后再约见面只发"今天几点哪条街"（CachedRequestData）。

## 三、`schedule()` 末尾的打包过程

```python
# scheduler.py:884-911
if self.use_v2_model_runner:
    scheduled_new_reqs = scheduled_new_reqs + scheduled_resumed_reqs
    scheduled_resumed_reqs = []
    new_reqs_data = [
        NewRequestData.from_request(
            req,
            req_to_new_blocks[req.request_id].get_block_ids(),
            req._all_token_ids,
        )
        for req in scheduled_new_reqs
    ]
else:
    new_reqs_data = [
        NewRequestData.from_request(
            req, req_to_new_blocks[req.request_id].get_block_ids()
        )
        for req in scheduled_new_reqs
    ]

cached_reqs_data = self._make_cached_request_data(
    scheduled_running_reqs,
    scheduled_resumed_reqs,
    num_scheduled_tokens,
    scheduled_spec_decode_tokens,
    req_to_new_blocks,
)
```

两步：

1. 把 `scheduled_new_reqs` 中的每个请求转成 `NewRequestData`；
2. 把 `scheduled_running_reqs` + `scheduled_resumed_reqs` 一起转成 `CachedRequestData`（一个对象里装多条请求，提高遍历效率）。

下面紧接着是构造 `SchedulerOutput`：

```python
scheduler_output = SchedulerOutput(
    scheduled_new_reqs=new_reqs_data,
    scheduled_cached_reqs=cached_reqs_data,
    num_scheduled_tokens=num_scheduled_tokens,
    total_num_scheduled_tokens=total_num_scheduled_tokens,
    scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
    scheduled_encoder_inputs=scheduled_encoder_inputs,
    num_common_prefix_blocks=num_common_prefix_blocks,
    preempted_req_ids={req.request_id for req in preempted_reqs},
    finished_req_ids=self.finished_req_ids,
    free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
    new_block_ids_to_zero=new_block_ids_to_zero,
)
```

到这里，整个调度结果已经成为一个**不可变快照**（dataclass 没改成 frozen，但语义上看作不变），可以原样交给 Executor。

## 四、循环不变量的最终检查

打包之前，源码里有一段断言（assert）很重要：

```python
# scheduler.py:861-872
total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens
assert token_budget >= 0
assert len(self.running) <= self.max_num_running_reqs
# 不是所有 running 请求都会被调度，所以这是 <=
assert len(scheduled_new_reqs) + len(scheduled_resumed_reqs) + len(
    scheduled_running_reqs
) <= len(self.running)
```

把这几条放在脑子里有助于理解调度器的"行为契约"：

1. 本步总 token 数不超过设定上限；
2. token_budget 不会变成负数；
3. running 列表不会超过最大并发；
4. 被调度的请求数不会超过当前 running 列表长度。

## 五、`_update_after_schedule()`：调度后的状态推进

打开 [scheduler.py:987-1011](../vllm-main/vllm/v1/core/sched/scheduler.py#L987-L1011)：

```python
def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
    """在 schedule_output 构造完成、即将返回前，推进各请求的计算进度。"""
    num_scheduled_tokens = scheduler_output.num_scheduled_tokens
    for req_id, num_scheduled_token in num_scheduled_tokens.items():
        request = self.requests[req_id]
        # ★ 关键一步：把本步要算的 token 数累加到 num_computed_tokens
        request.num_computed_tokens += num_scheduled_token

        # 标记是否还处于 prefill chunk 阶段
        request.is_prefill_chunk = request.num_computed_tokens < (
            request.num_tokens + request.num_output_placeholders
        )
        scheduler_output.has_structured_output_requests |= (
            request.use_structured_output and not request.is_prefill_chunk
        )

    # 清空"已结束请求"集合
    self.finished_req_ids = set()
```

它本质上只做一件事：

```
for 每个本步调度的请求:
    request.num_computed_tokens += num_scheduled_token
```

### 5.1 为什么必须现在更新？

考虑这种情景：

```
step T 开始时       R 有 num_computed_tokens = 100，本步要算 16 个 token
step T 结束时       SchedulerOutput 已经送出去了
step T+1 开始时     scheduler.schedule() 又遍历 running，看到 R
                  - 如果 num_computed_tokens 还是 100，调度器以为"还没算"
                  - 于是再分配 16 个 token，又跑一遍 → 重复！
```

为了避免这种"重复调度"，**调度器在 `schedule()` 返回前就要把进度推进到 116**。这样下次再看 R 时，它就明白"我应该接着算下一段了"。

> 你可能会疑惑：模型还没真正跑完呢，怎么就先把进度记账了？  
> 这是 vLLM 的一个"流水线"设计：调度和执行解耦。调度器立刻推进，是为了**让下一步调度能马上开始计划**，而不是必须等执行结束。如果执行出现 spec token 被拒等异常情况，会在 `update_from_output()` 里把 `num_computed_tokens` 校正回来。

### 5.2 `is_prefill_chunk` 标志位

```python
request.is_prefill_chunk = request.num_computed_tokens < (
    request.num_tokens + request.num_output_placeholders
)
```

- `num_tokens` 是当前已知 token 总数（prompt + 已输出）；
- 如果 `num_computed_tokens < num_tokens`：说明 prompt 还没完全 prefill 完 → **本步是一个 prefill chunk**；
- 反之则进入 decode 阶段。

这个标志主要供 **structured output**（结构化输出，例如 JSON 约束生成）使用，因为只有 prefill 阶段才需要"等 prompt 全部算完再开始施加语法约束"。本章主线可以把这条等式当作一个"是不是还在 prefill"的判断式。

## 六、整体时序回顾

把"调度 → 打包 → 状态更新"三者合在一起看一次完整时间步：

```
   ┌──────────────────────── schedule() ────────────────────────┐
   │                                                              │
   │   1. 处理 running 队列                                       │
   │       ├─ 遍历 running，分配 num_new_tokens                   │
   │       ├─ 申请 Block                                         │
   │       └─ 不足则抢占（preempted_reqs ↑）                     │
   │                                                              │
   │   2. （若无抢占）处理 waiting 队列                           │
   │       ├─ Prefix Caching 查询                                │
   │       ├─ 计算 num_new_tokens / 申请 Block                  │
   │       └─ 移入 running                                        │
   │                                                              │
   │   3. 一致性断言（assert 系列）                                │
   │                                                              │
   │   4. 打包                                                     │
   │       ├─ NewRequestData.from_request(...)                    │
   │       ├─ _make_cached_request_data(...)                      │
   │       └─ SchedulerOutput(...)                                │
   │                                                              │
   │   5. _update_after_schedule(scheduler_output)                │
   │       └─ request.num_computed_tokens += num_scheduled_token  │
   │                                                              │
   │   6. return scheduler_output                                  │
   └──────────────────────────────────────────────────────────────┘
                              │
                              ▼
                ┌──────────────────────────────┐
                │  Executor / Worker 调用模型  │
                └──────────────────────────────┘
                              │
                              ▼
                ┌──────────────────────────────┐
                │  scheduler.update_from_output│  ← 用模型实际输出修正
                │   - 处理采样得到的新 token   │
                │   - 修正 num_computed_tokens │
                │   - 检查 stop 条件           │
                └──────────────────────────────┘
```

> `update_from_output()` 不在本章主线，但它是闭环的另一半——下一次 `schedule()` 调用前一定会被执行。

## 七、一个完整的小例子复盘

承接 [04_Waiting队列调度.md](04_Waiting队列调度.md) 末尾的例子（W1 / W2 都被调度），假设：

- `num_scheduled_tokens = {W1: 12, W2: 18}`
- 调度前 `W1.num_computed_tokens = 8`, `W2.num_computed_tokens = 0`
- `W1.num_tokens = 20`, `W2.num_tokens = 50`

`_update_after_schedule` 执行后：

```
W1.num_computed_tokens = 8 + 12 = 20
W1.is_prefill_chunk = (20 < 20 + 0) = False  → 已完成 prefill，下一步开始 decode

W2.num_computed_tokens = 0 + 18 = 18
W2.is_prefill_chunk = (18 < 50 + 0) = True   → 还需要继续 prefill 32 个 token
```

也就是说，下一步调度时调度器会看到：

- W1 已经进入 decode 阶段，每步只需要 1 个 token；
- W2 还要再 prefill 几次才能开始 decode。

## 八、本节小结

1. `SchedulerOutput` 是调度器与执行引擎之间的**结构化指令**，包含"做什么、做多少、用哪些资源、谁结束了"四类信息。
2. 新请求走 `NewRequestData`（完整元数据），老请求走 `CachedRequestData`（仅 diff）——节省进程间通信开销。
3. 打包之后必须调用 `_update_after_schedule()` 把 `num_computed_tokens` 推进，否则下一步会出现重复调度。
4. `is_prefill_chunk` 用来判断请求是否还处在 prefill 阶段，主要服务于结构化输出场景。

到这里，你已经完整看过了一次 `schedule()` 调用的所有步骤。下一篇我们换个节奏：你将亲手修改一段 vLLM 源码，给调度器加一个属于自己的小特性。
