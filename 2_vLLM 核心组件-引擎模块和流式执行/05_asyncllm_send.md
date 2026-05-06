# 第 5 章：AsyncLLM 发送请求 —— 从 `add_request` 到 ZMQ `send_multipart`

## 这一章要讲什么？

第 3 章我们讲了引擎进程**怎么收**请求，但这个故事是从「ZMQ 已经有 bytes 到达」开始讲的。这一章我们补上 **请求方向的另一半**——**前端 AsyncLLM 是怎么把一条用户 HTTP 请求一步步包装、序列化、写进 ZMQ 套接字**的。

具体来说：

- 当 FastAPI 收到一条 `/v1/chat/completions` 请求时，发生了什么？
- `AsyncLLM.add_request()` 被调用后做了哪些事？
- 「为每个请求创建一条专属队列」是什么意思？为什么要这么做？
- `AsyncMPClient.add_request_async()` 是怎么把请求通过 ZMQ 发出去的？

> **专有名词速查**：
>
> - **`AsyncLLM`**：异步引擎客户端类。在线服务的"最外层"接口，提供 `add_request()` / `generate()` / `abort()` 等异步方法。注意：**它本身并不直接持有模型，模型在另一个进程的 `EngineCoreProc` 里**。
> - **`AsyncMPClient`**：`AsyncLLM` 内部持有的"引擎客户端"对象。它**真正持有 ZMQ 套接字**，负责把 Python 对象编码成 ZMQ 消息发出去、又把收到的 ZMQ 消息解码成 Python 对象。`MP` 是 multi-process 的缩写。
> - **`OutputProcessor`**：把 `EngineCoreOutputs`（引擎来的原始 token id 等）转换成 `RequestOutput`（用户接口的最终对象）的处理器。维护着一张 `request_states[req_id] → RequestState` 表。本章会涉及一部分，主要在第 6 章详讲。
> - **`RequestOutputCollector`**：每个请求专属的"私有队列"，本质是一个带 `asyncio.Event` 的容器。**第 7 章流式 yield 就是从它里面 get**。
> - **`EngineCoreRequest`**：一条已被 InputProcessor 预处理过的、引擎可以直接吃的请求结构体（字段含 `request_id`、`prompt_token_ids`、`sampling_params`、`mm_inputs`、`client_index` 等）。

---

## 5.1 入口：HTTP 请求是怎么走到 AsyncLLM 的

完整调用链顶部大概是这样：

```
HTTP 请求（curl / OpenAI client）
   │
   ▼
FastAPI 路由：POST /v1/chat/completions
   │
   ▼
async def chat_completion(request):
   ...
   async for output in async_llm.generate(prompt, sampling_params, request_id):
       yield format_sse(output)
```

`async_llm.generate(...)` 是 AsyncLLM 给 OpenAI Server 提供的核心异步生成器接口。**第 7 章** 会专门拆开它的 `yield` 循环。本章只看 `generate()` 调用链中的**第一步**——把请求"提交"到引擎进程。

`generate()` 的开头就是：

```python
q = await self.add_request(request_id, prompt, sampling_params, ...)
```

所以本章的真正主角是 `AsyncLLM.add_request()`，以及它内部调用的 `_add_request()` 和 `engine_core.add_request_async()`。

---

## 5.2 `AsyncLLM.add_request` 全貌

源码位置：`vllm-main/vllm/v1/engine/async_llm.py`，从 280 行开始。

为了突出主线，下面我截取**单请求路径**（即 `params.n == 1`、不是流式输入）的核心片段：

```python
async def add_request(
    self,
    request_id: str,
    prompt: ...,
    params: SamplingParams | PoolingParams,
    ...
) -> RequestOutputCollector:
    """Add new request to the AsyncLLM."""

    if self.errored:
        raise EngineDeadError()

    is_pooling = isinstance(params, PoolingParams)

    # ① 把 prompt 等文本预处理成 EngineCoreRequest
    request = self.input_processor.process_inputs(
        request_id, prompt, params, ...
    )
    prompt_text, _, _ = extract_prompt_components(self.model_config, prompt)

    self.input_processor.assign_request_id(request)

    # ② 启动 output_handler 后台任务（如果还没启动的话）
    self._run_output_handler()

    # ③ 为这个请求创建一条独占的输出队列
    queue = RequestOutputCollector(params.output_kind, request.request_id)

    # ④ 把请求和它的队列一起注册并发送到引擎
    if is_pooling or params.n == 1:
        await self._add_request(request, prompt_text, None, 0, queue)
        return queue
    ...
```

我们一句一句讲。

### 5.2.1 ① 预处理：把任意输入变成 `EngineCoreRequest`

```python
request = self.input_processor.process_inputs(
    request_id, prompt, params, ...
)
```

`prompt` 进来时可能是各种各样的形态：纯字符串、`{"role": ..., "content": ...}` 列表、Token ID 列表、带图片的多模态字典……`InputProcessor`（在 `vllm/v1/engine/input_processor.py`）做的事情就是：

1. 用 tokenizer 把文本变成 token ID；
2. 校验 sampling 参数；
3. 处理多模态输入（图片/音频/视频解码、特征提取等）；
4. 把所有结果打包成一个 `EngineCoreRequest` 对象。

**`EngineCoreRequest` 是引擎进程吃的"标准饲料"**——结构固定、字段齐全、可以直接塞进 ZMQ 消息。这个对象的字段大致包含：

```python
request_id: str
prompt_token_ids: list[int]
mm_inputs: list[MultiModalKwargs] | None
sampling_params: SamplingParams | None
pooling_params: PoolingParams | None
arrival_time: float
lora_request: LoRARequest | None
client_index: int           # 第 4 章看到引擎要用它路由响应！
...
```

注意：`InputProcessor.process_inputs` **运行在 AsyncLLM 进程内**——也就是 API Server 进程。这意味着 tokenization、多模态特征提取这些 CPU 重活儿是**前端做**，引擎进程不用做，**让昂贵的 GPU 进程专心算 GPU 任务**。

### 5.2.2 ② 启动后台 output handler 任务

```python
self._run_output_handler()
```

这一行是 vLLM 一个有意思的"懒启动"设计。

如果回忆第 1 章 1.6 节那张全景图，AsyncLLM 进程内部需要**一个常驻的后台任务**专门做：「持续从引擎拉结果 → 拆分 → 塞进每个请求的私有队列」。

这个任务在两种时机启动：
1. `AsyncLLM.__init__` 里，**如果**当前进程已经有 asyncio 事件循环就立刻启动；
2. 否则就等到第一次 `add_request` 被调用时——这时候肯定有事件循环了——再启动。

`_run_output_handler` 内部会判断 `self.output_handler` 是否为 None，已经启动过就直接返回。所以不管调用多少次都是安全的。

> 这一行只是"确保后台任务在跑"。**真正干活的循环体在第 6 章**。

### 5.2.3 ③ 为每个请求创建一条专属输出队列

```python
queue = RequestOutputCollector(params.output_kind, request.request_id)
```

这是流式输出能工作的**最关键一行**。

`RequestOutputCollector` 是一个**带 `asyncio.Event` 的单元素容器**：

```45:96:vllm-main/vllm/v1/engine/output_processor.py
class RequestOutputCollector:
    """
    Collects streamed RequestOutputs per individual request,
    for hand-off to the consuming asyncio generate task.

    When streaming deltas, RequestOutputs are merged if the
    producer gets ahead of the consumer.
    """

    def __init__(self, output_kind: RequestOutputKind, request_id: str):
        self.aggregate = output_kind == RequestOutputKind.DELTA
        self.request_id = request_id
        self.output: RequestOutput | PoolingRequestOutput | Exception | None = None
        self.ready = asyncio.Event()

        self._input_stream_task: asyncio.Task | None = None

    def put(self, output: RequestOutput | PoolingRequestOutput | Exception) -> None:
        """Non-blocking put operation."""
        if self.output is None or isinstance(output, Exception):
            self.output = output
            self.ready.set()
        elif isinstance(self.output, RequestOutput) and isinstance(
            output, RequestOutput
        ):
            # This ensures that request outputs with different request indexes
            # (if n > 1) do not override each other.
            self.output.add(output, aggregate=self.aggregate)
        elif isinstance(self.output, PoolingRequestOutput) and isinstance(
            output, PoolingRequestOutput
        ):
            self.output = output

    async def get(self) -> RequestOutput | PoolingRequestOutput:
        """Get operation blocks on put event."""
        while (output := self.output) is None:
            await self.ready.wait()
        self.output = None
        self.ready.clear()
        if isinstance(output, Exception):
            raise output
        return output

    def get_nowait(self) -> RequestOutput | PoolingRequestOutput | None:
        """Non-blocking get operation."""
        output = self.output
        if output is not None:
            self.output = None
            self.ready.clear()
        if isinstance(output, Exception):
            raise output
        return output
```

这个对象提供 3 个核心方法：

| 方法 | 作用 | 谁来调？ |
|---|---|---|
| `put(output)` | 把一条新输出塞进来。如果上一条还没被消费，就**合并**（DELTA 模式）或**覆盖**（FULL 模式） | OutputProcessor.process_outputs（第 6 章） |
| `await get()` | 异步等队列里有东西，有就立刻返回 | AsyncLLM.generate 的循环（第 7 章） |
| `get_nowait()` | 不等，立即返回 None 或当前数据 | 同上，避免每次都进 await 提高性能 |

**为什么不用 `asyncio.Queue`？** 因为 `Queue` 没有"合并"语义。流式生成场景下，引擎可能比客户端消费快得多——一个 step 出 8 个 token、客户端 100ms 才 yield 一次——这时候如果用 Queue，队列会堆满；用 `RequestOutputCollector` 则会把多个 token 合并成一条更大的 `RequestOutput` 一起返回，**没有积压**。

> 第 7 章会从「消费者」的角度详细讲这个 collector 的 `get()` 是怎么被 await 的。

### 5.2.4 ④ 调用 `_add_request` 真正提交

```python
if is_pooling or params.n == 1:
    await self._add_request(request, prompt_text, None, 0, queue)
    return queue
```

走到 `_add_request`，就是把 `(request, queue)` 一起交给"内部注册逻辑 + ZMQ 发送逻辑"。

> 关于 `params.n > 1`：当用户希望同一个 prompt 采样出 N 个不同的回答（OpenAI API 的 `n` 参数）时，AsyncLLM 会把它**展开**成 N 个 child request，**共用一个 queue**——因为客户端只关心总的 N 个结果。这个逻辑见 `add_request` 的剩余部分，本章不展开。

---

## 5.3 `_add_request`：注册 + 发送

源码（`vllm/v1/engine/async_llm.py`，第 397 行起）：

```397:412:vllm-main/vllm/v1/engine/async_llm.py
    async def _add_request(
        self,
        request: EngineCoreRequest,
        prompt: str | None,
        parent_req: ParentRequest | None,
        index: int,
        queue: RequestOutputCollector,
    ):
        # Add the request to OutputProcessor (this process).
        self.output_processor.add_request(request, prompt, parent_req, index, queue)

        # Add the EngineCoreRequest to EngineCore (separate process).
        await self.engine_core.add_request_async(request)

        if self.log_requests:
            logger.info("Added request %s.", request.request_id)
```

只做两件事，但都很关键。

### 5.3.1 注册到 OutputProcessor

```python
self.output_processor.add_request(request, prompt, parent_req, index, queue)
```

`OutputProcessor.add_request` 把 `(request_id → RequestState（含 queue）)` 注册到一个字典里，让后续从引擎收到的所有结果都能**按 request_id 找到对应的私有队列**。

源码（`vllm/v1/engine/output_processor.py`，第 508 行起）：

```508:537:vllm-main/vllm/v1/engine/output_processor.py
    def add_request(
        self,
        request: EngineCoreRequest,
        prompt: str | None,
        parent_req: ParentRequest | None = None,
        request_index: int = 0,
        queue: RequestOutputCollector | None = None,
    ) -> None:
        request_id = request.request_id
        req_state = self.request_states.get(request_id)
        if req_state is not None:
            self._update_streaming_request_state(req_state, request, prompt)
            return

        req_state = RequestState.from_new_request(
            tokenizer=self.tokenizer,
            request=request,
            prompt=prompt,
            parent_req=parent_req,
            request_index=request_index,
            queue=queue,
            log_stats=self.log_stats,
            stream_interval=self.stream_interval,
        )
        self.request_states[request_id] = req_state
        if parent_req:
            self.parent_requests[parent_req.request_id] = parent_req

        # Track the external_req_id -> [internal_req_id, ...] mapping
        self.external_req_ids[req_state.external_req_id].append(request_id)
```

逐句解析：

- `request_id = request.request_id`：每个请求拥有独有的 req id（由 InputProcessor 在前面 `assign_request_id` 时分配，全局唯一）。
- `RequestState.from_new_request(...)`：构造一个**请求状态对象**，包含这条请求所需的所有上下文：tokenizer、queue（私有队列）、detokenizer（增量解码器，用于把 token id → 文本）、logprobs processor、stats 等。
- `self.request_states[request_id] = req_state`：**把 (req_id → state) 注册进字典**。这是后续按 ID 查找的入口。
- 后面两行是 LoRA 和 parent request（n>1 场景）的辅助登记，本章不展开。

到这里位置，我们当前请求对应的队列就已经初始化完毕了——`OutputProcessor` 已经知道「req_id = X 这个请求专门用这个 queue」。

### 5.3.2 转发到引擎

```python
await self.engine_core.add_request_async(request)
```

`self.engine_core` 是 AsyncLLM 在 `__init__` 时通过 `EngineCoreClient.make_async_mp_client(...)` 创建出来的 `AsyncMPClient` 实例。

注意调用位置：**`add_request_async` 在 AsyncLLM 进程里跑**——它是个 `async` 方法，但它要做的事是「把数据序列化、写入 ZMQ 套接字」。

下一节我们就钻进 `AsyncMPClient.add_request_async`。

> **这一段对应第 3 章的前置**：第 3 章我们讲过引擎进程一启动，前端的 ROUTER 就 bind 在那等着了。**bind 这件事就是在 `AsyncLLM.__init__` 里通过 `MPClient.__init__` 干的**。我们顺便看一眼：
>
> ```511:533:vllm-main/vllm/v1/engine/core_client.py
>                 self.input_socket = self.resources.input_socket = make_zmq_socket(
>                     self.ctx,
>                     input_address,
>                     zmq.ROUTER,
>                     bind=True,
>                     router_handover=enable_input_socket_handover,
>                 )
>                 self.resources.output_socket = make_zmq_socket(
>                     self.ctx, output_address, zmq.PULL
>                 )
>             else:
>                 # Engines are managed by this client.
>                 addresses = get_engine_zmq_addresses(vllm_config)
>                 self.input_socket = self.resources.input_socket = make_zmq_socket(
>                     self.ctx,
>                     addresses.inputs[0],
>                     zmq.ROUTER,
>                     bind=True,
>                     router_handover=enable_input_socket_handover,
>                 )
>                 self.resources.output_socket = make_zmq_socket(
>                     self.ctx, addresses.outputs[0], zmq.PULL
>                 )
> ```
>
> 注意两个套接字：
> - `self.input_socket`：**ROUTER** 套接字，bind=True，**用于发送请求到引擎**（取名 input 是因为对引擎而言这是输入）。
> - `self.resources.output_socket`：**PULL** 套接字，**用于接收引擎结果**。它会被第 6 章里的协程使用。

---

## 5.4 `AsyncMPClient.add_request_async`：踩下 ZMQ 加速踏板

源码：`vllm/v1/engine/core_client.py`，第 1058 行起：

```1058:1061:vllm-main/vllm/v1/engine/core_client.py
    async def add_request_async(self, request: EngineCoreRequest) -> None:
        request.client_index = self.client_index
        await self._send_input(EngineCoreRequestType.ADD, request)
        self._ensure_output_queue_task()
```

三件事：

1. **打上自己的 client_index**——回想第 4 章 4.5.2 节，引擎按 `client_index` 路由响应。AsyncLLM 必须告诉引擎「我是 N 号客户端」，引擎才知道把结果回给谁。
2. **`_send_input(ADD, request)`**：序列化 + ZMQ 发送，下面展开。
3. **`_ensure_output_queue_task()`**：确保结果接收协程已启动。同样的"懒启动"设计——保证不管 `__init__` 里有没有启动，第一次 add 时一定会启动。第 6 章会重点讲这个协程。

### 5.4.1 `_send_input`：编码后调用 `_send_input_message`

```1001:1011:vllm-main/vllm/v1/engine/core_client.py
    def _send_input(
        self,
        request_type: EngineCoreRequestType,
        request: Any,
        engine: EngineIdentity | None = None,
    ) -> Awaitable[Any]:
        if engine is None:
            engine = self.core_engine

        message = (request_type.value, *self.encoder.encode(request))
        return self._send_input_message(message, engine, request)
```

逐句解析：

- `engine = self.core_engine`：选目标引擎的 identity。`self.core_engine` 是个 bytes（如 `b'\x00\x00'`，0 号引擎），就是第 3 章我们讲过的、引擎在 `process_input_sockets` 里自己设置的 identity。
- `message = (request_type.value, *self.encoder.encode(request))`：

  - `request_type.value`：枚举对应的 1 字节 bytes，例如 `EngineCoreRequestType.ADD.value = b'\x00'`。这是消息的**第一帧**，对应第 3 章我们看到的 `type_frame, *data_frames = recv_multipart()` 中的 `type_frame`。
  - `self.encoder.encode(request)`：把 `EngineCoreRequest` 这个 `msgspec.Struct` 对象编码成**多帧 bytes**（含主体一帧 + 可能的 OOB 张量帧）。
  - 用 `*` 展开成元组，最终 `message` 是 `(type_frame, payload_frame_1, payload_frame_2, ...)`。
- 调用 `_send_input_message(message, engine, request)` 真正发出去。

### 5.4.2 `_send_input_message`：拼上 identity，调用 ZMQ

```1013:1036:vllm-main/vllm/v1/engine/core_client.py
    def _send_input_message(
        self, message: tuple[bytestr, ...], engine: EngineIdentity, objects: Any
    ) -> Awaitable[Any]:
        """
        objects is a reference to retain until zmq is finished with the
        buffers, in case they were extracted from tensors in the request.
        """
        self.ensure_alive()
        self.free_pending_messages()

        msg = (engine,) + message
        if not objects or len(msg) <= 3:
            # No auxiliary buffers => no tensor backing buffers in request.
            return self.input_socket.send_multipart(msg, copy=False)

        future: asyncio.Future[zmq.MessageTracker]
        future = self.input_socket.send_multipart(msg, copy=False, track=True)

        def add_pending(f: asyncio.Future[zmq.MessageTracker]):
            with contextlib.suppress(BaseException):
                self.add_pending_message(f.result(), objects)

        future.add_done_callback(add_pending)
        return future
```

逐句解析：

- `self.ensure_alive()` / `self.free_pending_messages()`：先做两件清理工作——确认引擎还活着、回收已发完的 pending 消息。这跟第 4 章的 `pending`/`reuse_buffers` 思路一样，只不过这里维护的是请求侧的 pending。
- `msg = (engine,) + message`：在消息**最前面拼上引擎 identity**——这是 ROUTER 套接字的语法要求！

  ```
  msg = [
      engine_id,        ← ROUTER 用这个 identity 找到目标 DEALER
      type_frame,       ← 引擎拿到后用这个识别请求类型
      payload_1,        ← msgpack 主体
      payload_2,        ← OOB 张量帧 1（可选）
      ...
  ]
  ```

  > **回忆第 2 章 2.2.3 节**：从 ROUTER 发往 DEALER 的消息**必须**第一帧是目标 identity，否则 ROUTER 不知道往哪发。这与第 3 章 DEALER 收消息时**没有** identity 帧的原因相互呼应。
- `if not objects or len(msg) <= 3`：判断有没有"额外要保留引用"的对象。`objects` 这里就是原始的 `request` 对象。`len(msg) <= 3` 表示 `[engine, type, payload]` 三帧——没有额外张量帧，意味着 payload 完全是新分配的 buffer，发出去之后无所谓 GC，**直接 fire-and-forget**。
- 如果有 OOB 张量帧（多模态请求），就要 `track=True`，在 future 完成时**调用 `add_pending_message` 把 `objects` 加入 pending 列表**，防止 GC 在 ZMQ 还没发完时就回收掉张量内存——这是第 4 章见过的同样思路，反向版本。

到这里，请求方向就走完了：

```
self.input_socket.send_multipart(msg, copy=False, ...)
                  ↓
          ZeroMQ 内核 / 网卡
                  ↓
[跨进程 / 跨主机]
                  ↓
        引擎进程的 DEALER 套接字接收
                  ↓
        process_input_sockets 醒过来（第 3 章！）
                  ↓
        type_frame, *data_frames = input_socket.recv_multipart(copy=False)
```

闭环了。

---

## 5.5 端到端示意图

把上面所有内容画成一张图：

```
HTTP /v1/chat/completions
   │
   ▼
┌──────────────────────────── AsyncLLM 进程 ───────────────────────────────────┐
│                                                                                │
│  AsyncLLM.add_request(request_id, prompt, params, ...)                         │
│   │                                                                            │
│   ├── ① InputProcessor.process_inputs()                                        │
│   │       prompt → tokens → EngineCoreRequest                                  │
│   │                                                                            │
│   ├── ② _run_output_handler()                                                  │
│   │       确保后台输出处理协程已启动（详见第 6 章）                              │
│   │                                                                            │
│   ├── ③ queue = RequestOutputCollector(...)                                    │
│   │       为该请求创建私有的输出队列                                            │
│   │                                                                            │
│   └── ④ await _add_request(request, ..., queue)                                │
│             │                                                                  │
│             ├── output_processor.add_request(request, ..., queue)              │
│             │     注册到 self.request_states[request_id] = RequestState(queue) │
│             │                                                                  │
│             └── await engine_core.add_request_async(request)  ← AsyncMPClient  │
│                       │                                                        │
│                       ├── request.client_index = self.client_index             │
│                       ├── _send_input(ADD, request)                            │
│                       │     │                                                  │
│                       │     ├── message = (RequestType.ADD.value,              │
│                       │     │              *encoder.encode(request))           │
│                       │     │                                                  │
│                       │     └── _send_input_message(message, engine, request)  │
│                       │           │                                            │
│                       │           ├── msg = (engine_id,) + message             │
│                       │           └── input_socket.send_multipart(msg,         │
│                       │                       copy=False, track=...)           │
│                       │                                                        │
│                       └── _ensure_output_queue_task()                          │
│                                                                                │
│  return queue   ← AsyncLLM.generate() 拿到这个 queue 进入 yield 循环            │
└────────────────────────────────────────────────────────────────────────────────┘
                       │
        ZeroMQ：ROUTER ──► DEALER（跨进程）
                       │
                       ▼
                第 3 章：process_input_sockets
                       │
                       ▼
                input_queue.put_nowait((ADD, request))
                       │
                       ▼
                引擎主线程从 input_queue 取出 → Scheduler.add_request
                       │
                       ▼
                进入调度循环 → GPU forward → 产生 token
                       │
                       ▼
                第 4 章：process_output_sockets PUSH 推回
                       │
                第 6 章：AsyncLLM 一侧 PULL 接收并分发到 queue
                       │
                第 7 章：generate() 从 queue.get() yield 给 HTTP 客户端
```

---

## 5.6 attach 调试：抓客户端进程

有接收请求，就必然有客户端发送请求。我们知道 Engine 端用的是 `DEALER`，那么客户端就是 `ROUTER`，因此只要在代码里搜 `ROUTER` 就能定位。很快找到了 AsyncLLM 在客户端侧用 `ROUTER` 套接字转发请求，同时为每个请求维护一个队列，用来接收 Engine 回传的新 token。

因此这次要 attach 的是**客户端进程**（也就是 API Server 进程，**不是占用显存的引擎进程**），所以需要在 attach process 的时候选择对应的 PID。如果开了多个 vLLM 服务，要注意对应的运行端口（`--port`）是哪个。

这个进程的特征：

- 不出现在 `nvidia-smi` 占显存的列表里；
- `ps -ef | grep vllm` 一般能看到 `vllm.entrypoints.openai.api_server` 字样；
- 监听用户指定的 HTTP 端口（如 `--port 13311`）。

attach 之后把断点放在以下三个位置看一次完整流程：

| 文件 | 行附近 | 关注点 |
|---|---|---|
| `vllm/v1/engine/async_llm.py` | `add_request` 内 `queue = RequestOutputCollector(...)` 那一行 | 看 queue 创建，确认 request_id |
| `vllm/v1/engine/output_processor.py` | `add_request` 内 `self.request_states[request_id] = req_state` | 看 queue 是怎么注册到字典的 |
| `vllm/v1/engine/core_client.py` | `_send_input_message` 中 `self.input_socket.send_multipart(msg, ...)` | 看消息真正发出，注意 `msg` 第一帧就是 engine identity |

---

## 5.7 小结 & 给下一章的引子

到这里你应该已经能回答：

> Q：vLLM 的 AsyncLLM 是怎么把一条 HTTP 请求送到引擎进程的？
>
> A：分 4 步：
>
> 1. **预处理**：`InputProcessor.process_inputs` 把 prompt 变成 `EngineCoreRequest`；
> 2. **创建私有队列**：`queue = RequestOutputCollector(...)`，作为本次请求结果回流的"信箱"；
> 3. **注册队列**：`OutputProcessor.add_request(request, queue)` 把 `request_id → queue` 加进 `request_states` 字典；
> 4. **ZMQ 发送**：`AsyncMPClient.add_request_async → _send_input → _send_input_message → input_socket.send_multipart([engine_id, RequestType.ADD, msgpack...])`，借助 ROUTER 套接字按 engine identity 路由到引擎进程的 DEALER。

下一章我们要回答的问题：

> 现在请求已经送到引擎了，**结果**也被引擎 PUSH 出来了（第 4 章），那这些结果在 AsyncLLM 一侧是被谁、按什么顺序、怎么分发到每个请求的私有 queue 里的？

答案见 [`06_asyncllm_recv.md`](./06_asyncllm_recv.md) ——下一站是 `process_outputs_socket`（PULL 端）+ `OutputProcessor.process_outputs`（按 request_id 分发）。
