# 第 6 章：AsyncLLM 接收结果 —— 从 ZMQ `PULL` 到每个请求的私有队列

## 这一章要讲什么？

第 4 章我们已经看到引擎进程是怎么把每一步的结果**通过 PUSH 套接字推**出去的。第 5 章我们看到 AsyncLLM 怎么发送请求。

这一章我们要把响应方向的另一半补上：在 AsyncLLM 进程一侧，**结果是被谁、按什么顺序、怎么分发**到第 5 章建好的"每个请求专属队列"里的？

具体来说：

- AsyncLLM 进程一侧的 PULL 套接字是哪段代码在监听？
- 收到结果后是直接 yield 给客户端吗？还是有"中间队列"？
- `OutputProcessor.process_outputs` 是怎么按 `request_id` 找到对应私有队列的？
- 解码（detokenize）发生在哪里？为什么要分两次「中间队列 → 私有队列」？

> **专有名词速查**：
>
> - **`process_outputs_socket`**（注意名字里**没有 s**）：定义在 `AsyncMPClient` 内部的**异步协程**。它是 PULL 套接字的"主人"，循环 `await output_socket.recv_multipart()` 拉数据。本章主角之一。
> - **`outputs_queue`**：`AsyncMPClient` 内部的一个 `asyncio.Queue`，公共结果队列。所有客户端的所有请求的结果都先进这里，再被 `_run_output_handler` 取出来。
> - **`get_output_async`**：`AsyncMPClient` 提供的一个 `await` 接口——`outputs = await self.outputs_queue.get()`。
> - **`_run_output_handler`**：`AsyncLLM` 中创建的**后台 asyncio 任务**，循环调用 `engine_core.get_output_async()` → `output_processor.process_outputs(...)`。
> - **`OutputProcessor.process_outputs`**：把一批 `EngineCoreOutput`（每个对应一个请求本步的输出）按 `request_id` **拆分到各自私有队列**的核心函数。本章主角之一。
> - **`RequestOutput`**：vLLM 对外的最终输出对象（OpenAI Server 拿到这个对象再格式化成 SSE 推给浏览器）。
> - **`detokenize`（反 token 化）**：把 token id 序列恢复成文本字符串。LLM 输出的是 token id（整数），用户要的是文本，必须解码。

---

## 6.1 全景：从 PUSH 到私有队列要走两段

在 AsyncLLM 中，每个请求都会创建一个专属队列并注册到 `OutputProcessor`（第 5 章已讲）。后续结果返回时，需通过 `OutputProcessor` 的方法进行拆分和后处理。同时，需要有一个**独立流程**持续从 Engine 拉取推理输出，即通过 `PULL` 方式从管道中获取结果。

具体流程如下：

1. **拉取结果**：使用 `PULL` 方法拉取推理结果，并将其放入对应 `AsyncMPClient` 的 `output_queue` 中；
2. **放入队列**：从 `output_queue` 中取出推理结果，根据结果中携带的请求 ID，将其分发至 `OutputProcessor` 中**对应的请求专属队列**。

```
┌────────────────── AsyncLLM 进程 ───────────────────────────┐
│                                                              │
│  [协程 A] AsyncMPClient.process_outputs_socket (PULL 端)      │
│             │                                                │
│             │ await output_socket.recv_multipart()           │
│             │ outputs = decoder.decode(frames)               │
│             ▼                                                │
│       outputs_queue (asyncio.Queue, 公共)                    │
│             │                                                │
│             ▼                                                │
│  [协程 B] AsyncLLM._run_output_handler ── output_handler()   │
│             │                                                │
│             │ outputs = await engine_core.get_output_async() │
│             │ output_processor.process_outputs(outputs.outputs)
│             ▼                                                │
│       按 req_id 找 RequestState.queue                        │
│             │                                                │
│             ▼                                                │
│  RequestOutputCollector (每请求私有，第 5 章建的)             │
│             │                                                │
│             ▼                                                │
│  AsyncLLM.generate() 的 while 循环 q.get() / yield (第 7 章) │
└──────────────────────────────────────────────────────────────┘
```

**为什么要拆成两段（公共队列 → 私有队列）？**

答案：解耦"网络 I/O"和"业务处理"。

- 协程 A 只做一件事：**从套接字拉数据**。它不解析 token、不查字典、不做 detokenize，跑得越快越好。
- 协程 B 做"重活"：**detokenize、按 ID 分发、计算 stats、判断停止条件**等。这些是 CPU 密集的 Python 代码，可能比较慢。
- 用 `asyncio.Queue` 把它俩解耦——一个写、一个读，互不阻塞对方。

---

## 6.2 第 1 段：协程 A —— 从 PULL 拉到公共队列

源码：`vllm/v1/engine/core_client.py` 中 `AsyncMPClient._ensure_output_queue_task`，第 921 ~ 988 行。剔除掉**协调器（DP coordinator）相关分支**和**utility 调用响应分支**后，主线条非常干净：

```python
async def process_outputs_socket():
    try:
        while True:
            # 1) 从 engine 处 pull 结果
            frames = await output_socket.recv_multipart(copy=False)
            resources.validate_alive(frames)
            outputs: EngineCoreOutputs = decoder.decode(frames)

            # 2) 放入到 AsyncMPClient 的 outputs_queue
            if outputs.outputs or outputs.scheduler_stats:
                outputs_queue.put_nowait(outputs)
    except Exception as e:
        outputs_queue.put_nowait(e)
```

我们逐步详解。

### 6.2.1 这里的 `output_socket` 是什么？

回忆第 5 章 5.3.2 节末尾的小节，AsyncLLM 在 `MPClient.__init__` 时创建过两个套接字：

```python
self.input_socket = make_zmq_socket(self.ctx, ..., zmq.ROUTER, bind=True)
self.resources.output_socket = make_zmq_socket(self.ctx, ..., zmq.PULL)
```

`output_socket` 就是这里的 `zmq.PULL` 套接字。它是与引擎端 `PUSH` 套接字配对的 PULL 套接字（第 4 章 4.4 节所讲），AsyncLLM 一侧 bind，引擎一侧 connect 过来。

### 6.2.2 `await output_socket.recv_multipart(copy=False)`

这是个**异步**调用——注意整个 `process_outputs_socket` 是个 `async def`，跑在 asyncio 事件循环里。`await ...recv_multipart()` 会让出执行权（不阻塞事件循环），等真有消息到达时才被唤醒继续执行。

`copy=False` 与第 3 章的同名参数一样——**零拷贝**返回 `zmq.Frame` 列表。

### 6.2.3 `validate_alive(frames)` 检测引擎是否挂了

回忆第 4 章末尾的"告别消息"——引擎正常关机时会先给所有客户端 PUSH 一条 `b"ENGINE_CORE_DEAD"`。`validate_alive` 就是用来识别这条特殊消息：

```python
def validate_alive(self, frames):
    if len(frames) == 1 and frames[0].buffer == ENGINE_CORE_DEAD:
        self.engine_dead = True
        raise EngineDeadError(...)
```

一旦检测到，立即 raise `EngineDeadError`，被外层 `except Exception` 捕获后塞进 `outputs_queue`，第 2 段协程 B 取出后会传播给所有正在生成的请求。

### 6.2.4 `decoder.decode(frames)` 反序列化

`self.decoder` 是 `AsyncMPClient.__init__` 里创建的 `MsgpackDecoder(EngineCoreOutputs)`——类型化解码，直接得到 `EngineCoreOutputs` 对象。

`EngineCoreOutputs` 的关键字段：

```python
@dataclass
class EngineCoreOutputs:
    outputs: list[EngineCoreOutput]            # 每个元素对应一个请求的本步输出
    scheduler_stats: SchedulerStats | None
    timestamp: float
    engine_index: int                          # 第 4 章塞进来的
    utility_output: UtilityOutput | None       # utility 调用响应（不走业务路径）
    ...
```

`EngineCoreOutput`（注意没 s）的关键字段：

```python
@dataclass
class EngineCoreOutput:
    request_id: str                  # 关键！按它找私有队列
    new_token_ids: list[int]         # 本步新生成的 token id
    finish_reason: FinishReason | None
    stop_reason: ...
    new_logprobs: ...
    kv_transfer_params: ...
    ...
```

### 6.2.5 `outputs_queue.put_nowait(outputs)` 入公共队列

```python
if outputs.outputs or outputs.scheduler_stats:
    outputs_queue.put_nowait(outputs)
```

只有在确实有业务输出（推理结果或调度统计）时才入队。

`outputs_queue` 是个 `asyncio.Queue`，定义在 `AsyncMPClient.__init__`：

```python
self.outputs_queue = asyncio.Queue[EngineCoreOutputs | Exception]()
```

到这里，第 1 段就完成了：**ZMQ → asyncio.Queue**。

### 6.2.6 这个协程是谁启动的？什么时候启动？

回到第 5 章 5.4 节：`AsyncMPClient.add_request_async` 末尾有一行 `self._ensure_output_queue_task()`。它的实现就是上面看到的 `_ensure_output_queue_task`——内部用 `asyncio.create_task(process_outputs_socket(), ...)` 创建一个永不退出的后台任务，并把它存到 `resources.output_queue_task`。

下次再调用 `_ensure_output_queue_task` 会发现已经创建过，直接 `return`。

`AsyncLLM.__init__` 也会在创建 `AsyncMPClient` 之后**主动**调用一次 `_ensure_output_queue_task`，所以一般在第一个请求到达之前这个协程就已经在跑了。

---

## 6.3 第 2 段：协程 B —— 从公共队列拆到私有队列

源码：`vllm/v1/engine/async_llm.py` 中 `_run_output_handler`，第 632 行起。我们截取核心循环（去掉 logger 和异常处理）：

```python
async def output_handler():
    try:
        while True:
            # 1) Pull EngineCoreOutputs from the EngineCore.
            #    从 AsyncMPClient 的 outputs_queue 中获取输出
            outputs = await engine_core.get_output_async()
            num_outputs = len(outputs.outputs)

            iteration_stats = (
                IterationStats() if (log_stats and num_outputs) else None
            )

            # 切 chunk 是为了避免一次处理太多 outputs 长时间阻塞事件循环
            engine_core_outputs = outputs.outputs
            for start in range(0, num_outputs, chunk_size):
                end = start + chunk_size
                outputs_slice = engine_core_outputs[start:end]
                # 2) Process EngineCoreOutputs.
                #    将新产生的结果放入到每个请求特有的队列中。
                processed_outputs = output_processor.process_outputs(
                    outputs_slice, outputs.timestamp, iteration_stats
                )
                assert not processed_outputs.request_outputs

                if end < num_outputs:
                    await asyncio.sleep(0)

                # 3) Abort any reqs that finished due to stop strings.
                if processed_outputs.reqs_to_abort:
                    await engine_core.abort_requests_async(
                        processed_outputs.reqs_to_abort
                    )
            output_processor.update_scheduler_stats(outputs.scheduler_stats)
```

逐行解析。

### 6.3.1 `await engine_core.get_output_async()`

`engine_core` 是 `AsyncMPClient` 实例，它的 `get_output_async`：

```990:999:vllm-main/vllm/v1/engine/core_client.py
    async def get_output_async(self) -> EngineCoreOutputs:
        self._ensure_output_queue_task()
        # If an exception arises in process_outputs_socket task,
        # it is forwarded to the outputs_queue so we can raise it
        # from this (run_output_handler) task to shut down the server.
        assert self.outputs_queue is not None
        outputs = await self.outputs_queue.get()
        if isinstance(outputs, Exception):
            raise self._format_exception(outputs) from None
        return outputs
```

就是一句 `await self.outputs_queue.get()`。这就完成了从协程 A 到协程 B 的"接力"。

### 6.3.2 chunk 切片避免阻塞事件循环

```python
chunk_size = envs.VLLM_V1_OUTPUT_PROC_CHUNK_SIZE
...
for start in range(0, num_outputs, chunk_size):
    end = start + chunk_size
    outputs_slice = engine_core_outputs[start:end]
    processed_outputs = output_processor.process_outputs(
        outputs_slice, outputs.timestamp, iteration_stats
    )
    ...
    if end < num_outputs:
        await asyncio.sleep(0)
```

如果一批 `outputs` 里包含了几百个请求的输出，串行处理会**长时间占用事件循环**，让其他协程（比如 HTTP 接收新请求的协程）饿死。

vLLM 的做法是把 outputs 切成 chunk，每处理完一片就 `await asyncio.sleep(0)`——这是 asyncio 的"礼让"惯用语，意思是「主动让出执行权一帧，让其他协程跑一下」。

### 6.3.3 `output_processor.process_outputs(...)`

这是把"公共结果"拆到"私有队列"的真正动作。下一节展开。

### 6.3.4 reqs_to_abort：detokenizer 检测到停止字符串后通知引擎

```python
if processed_outputs.reqs_to_abort:
    await engine_core.abort_requests_async(processed_outputs.reqs_to_abort)
```

LLM 推理有个微妙的事情：模型生成 token 时只能按 token 边界停，但用户 sampling 参数里可能配了"遇到字符串 `</s>` 就停"——这种**字符串级别**的停止条件**只有 detokenize 出文本之后才能判断**。

所以引擎自己不知道要停（它还在傻傻地推下一个 token），是 AsyncLLM 这边的 `OutputProcessor` 解码后才发现「啊该停了」，然后**反向**告诉引擎：**别再算这个 req_id 了，把它从调度器里 abort 掉**。

`abort_requests_async` 走的就是第 5 章一样的 `_send_input(EngineCoreRequestType.ABORT, request_ids)` 路径——通过 ROUTER 套接字把"abort 请求"发回引擎，引擎在 `process_input_sockets` 里收到后调用 `abort_requests`。

---

## 6.4 重头戏：`OutputProcessor.process_outputs` 按 req_id 分发

`output_processor.process_outputs` 是把"一批 EngineCoreOutput"拆成"每个请求独立的 RequestOutput 并塞进各自队列"的核心函数。源码很长，我们截取最核心的循环：

```572:687:vllm-main/vllm/v1/engine/output_processor.py
    def process_outputs(
        self,
        engine_core_outputs: list[EngineCoreOutput],
        engine_core_timestamp: float | None = None,
        iteration_stats: IterationStats | None = None,
    ) -> OutputProcessorOutput:
        """
        Process the EngineCoreOutputs:
        1) Compute stats for logging
        2) Detokenize
        3) Create and handle RequestOutput objects:
            * If there is a queue (for usage with AsyncLLM),
              put the RequestOutput objects into the queue for
              handling by the per-request generate() tasks.

            * If there is no queue (for usage with LLMEngine),
              return a list of RequestOutput objects.
        ...
        """

        request_outputs: list[RequestOutput | PoolingRequestOutput] = []
        reqs_to_abort: list[str] = []
        for engine_core_output in engine_core_outputs:
            req_id = engine_core_output.request_id
            req_state = self.request_states.get(req_id)
            if req_state is None:
                # Ignore output for already-aborted request.
                continue

            # 1) Compute stats for this iteration.
            self._update_stats_from_output(
                req_state, engine_core_output, engine_core_timestamp, iteration_stats
            )

            new_token_ids = engine_core_output.new_token_ids
            pooling_output = engine_core_output.pooling_output
            finish_reason = engine_core_output.finish_reason
            stop_reason = engine_core_output.stop_reason
            kv_transfer_params = engine_core_output.kv_transfer_params
            routed_experts = engine_core_output.routed_experts

            if req_state.is_prefilling:
                if engine_core_output.prefill_stats is not None:
                    req_state.num_cached_tokens = (
                        engine_core_output.prefill_stats.num_cached_tokens
                    )
                req_state.is_prefilling = False

            if pooling_output is None:
                assert req_state.detokenizer is not None
                assert req_state.logprobs_processor is not None
                # 2) Detokenize the token ids into text and perform stop checks.
                stop_string = req_state.detokenizer.update(
                    new_token_ids, finish_reason == FinishReason.STOP
                )
                if stop_string:
                    finish_reason = FinishReason.STOP
                    stop_reason = stop_string

                # 3) Compute sample and prompt logprobs for request,
                # if required.
                req_state.logprobs_processor.update_from_output(engine_core_output)

            # 4) Create and handle RequestOutput objects.
            if request_output := req_state.make_request_output(
                new_token_ids,
                pooling_output,
                finish_reason,
                stop_reason,
                kv_transfer_params,
                routed_experts,
            ):
                if req_state.streaming_input:
                    request_output.finished = False

                if req_state.queue is not None:
                    # AsyncLLM: put into queue for handling by generate().
                    req_state.queue.put(request_output)
                else:
                    # LLMEngine: return list of RequestOutputs.
                    request_outputs.append(request_output)

            # Free completed requests.
            if finish_reason is not None:
                if req_state.streaming_input:
                    if req_state.input_chunk_queue:
                        update = req_state.input_chunk_queue.popleft()
                        req_state.apply_streaming_update(update)
                    else:
                        req_state.input_chunk_queue = None
                else:
                    self._finish_request(req_state)
                    if not engine_core_output.finished:
                        # If req not finished in EngineCore, but Detokenizer
                        # detected stop string, abort needed in EngineCore.
                        reqs_to_abort.append(req_id)
                    ...
```

我们简化一下，**只保留 4 个关键步骤**（其他都是 stats / pooling / 多请求绑定等辅助）：

```python
def process_outputs(self, engine_core_outputs, ...):
    for engine_core_output in engine_core_outputs:

        # 1) 找到唯一的队列
        req_id = engine_core_output.request_id
        req_state = self.request_states.get(req_id)
        if req_state is None:
            continue   # 已被 abort，忽略

        # 2) 解码输出的 token id（在 detokenizer 内部累积、维护 prefix）
        stop_string = req_state.detokenizer.update(
            new_token_ids, finish_reason == FinishReason.STOP
        )

        # 3) 如果解码中出现了 stop 字符串，标记这次输出结束
        if stop_string:
            finish_reason = FinishReason.STOP
            stop_reason = stop_string

        # 4) 找到唯一的队列后放入当前解码后的输出
        if request_output := req_state.make_request_output(
                new_token_ids, pooling_output, finish_reason, ...):
            if req_state.queue is not None:
                req_state.queue.put(request_output)
```

逐句解析：

### 6.4.1 找到 `RequestState`

```python
req_id = engine_core_output.request_id
req_state = self.request_states.get(req_id)
if req_state is None:
    continue
```

`self.request_states` 就是第 5 章 5.3.1 节注册到的字典 `{request_id → RequestState}`。

可能 `req_state is None` 吗？可以——比如这个请求刚刚被 abort 掉（从字典里 pop 了），但引擎之前已经为它跑了一步、结果在路上。这种"过期输出"直接忽略。

### 6.4.2 增量 detokenize

```python
stop_string = req_state.detokenizer.update(
    new_token_ids, finish_reason == FinishReason.STOP
)
```

每个请求独立持有一个 `IncrementalDetokenizer`，**增量**式地把新 token id 解成文本（保留前缀缓存，避免每次重新跑）。返回值是「这一步是否触碰到了用户配置的 stop 字符串」。

### 6.4.3 把 stop 字符串提升为 finish reason

```python
if stop_string:
    finish_reason = FinishReason.STOP
    stop_reason = stop_string
```

如果解码中包括了 stop token 就需要加上停止符号，用于控制客户端后续的输出。

### 6.4.4 构造 `RequestOutput` 并塞进队列

```python
if request_output := req_state.make_request_output(
        new_token_ids, pooling_output, finish_reason, ...):
    if req_state.queue is not None:
        req_state.queue.put(request_output)
```

`make_request_output` 把当前累积的所有上下文（detokenize 出的文本、token id、logprob、finish reason 等）打包成一个 `RequestOutput` 对象。然后**找到唯一的队列后放入当前解码后的输出**——`req_state.queue` 就是第 5 章 5.2.3 节为这个请求 new 出来的 `RequestOutputCollector`。

到这里，第 6 章的核心使命就完成了：**ZMQ PULL 收到的 `EngineCoreOutputs` 已经被按 request_id 拆分、解码、塞进了每个请求的私有队列**。下一步就是第 7 章——`generate()` 协程从队列里 `await get()` 一条就 `yield` 一条。

---

## 6.5 端到端示意图

```
                  引擎进程 PUSH 推回
                          │
                          ▼ ZeroMQ
                    PULL 套接字
                          │
                          ▼
┌─────────────────────────┴──────────────────────────────────┐
│ 协程 A: AsyncMPClient.process_outputs_socket               │
│   while True:                                              │
│     frames = await output_socket.recv_multipart(copy=False)│
│     outputs = decoder.decode(frames)  # EngineCoreOutputs  │
│     outputs_queue.put_nowait(outputs)                      │
└────────────────────┬───────────────────────────────────────┘
                     │
                     ▼ asyncio.Queue
              outputs_queue (AsyncMPClient 内)
                     │
                     ▼
┌────────────────────┴──────────────────────────────────────┐
│ 协程 B: AsyncLLM._run_output_handler.output_handler       │
│   while True:                                             │
│     outputs = await engine_core.get_output_async()        │
│       → outputs_queue.get()                               │
│     for chunk in outputs.outputs.chunked(N):              │
│       output_processor.process_outputs(chunk)             │
│         for o in chunk:                                   │
│           req_state = request_states[o.request_id]        │
│           text_delta = req_state.detokenizer.update(...)  │
│           ro = req_state.make_request_output(...)         │
│           req_state.queue.put(ro)        ◄── 私有队列     │
│       await asyncio.sleep(0)  # 礼让事件循环              │
│     if reqs_to_abort:                                     │
│       await engine_core.abort_requests_async(...)         │
└────────────────────┬──────────────────────────────────────┘
                     │
                     ▼
        每个请求的 RequestOutputCollector
                     │
                     ▼
        AsyncLLM.generate() while 循环 (第 7 章)
                     │
                     ▼
              yield 给 HTTP 客户端
```

---

## 6.6 一些容易被忽略的细节

### 6.6.1 为什么协程 A 不直接调用 `process_outputs`？

理论上协程 A 收到 outputs 之后立刻调用 `output_processor.process_outputs(...)` 是更短的代码路径，为什么要多走一道公共队列？

主要原因是 **`process_outputs` 内部可能 `await abort_requests_async(...)` 反向给引擎发消息**。如果协程 A 跑这段，就会出现"我（PULL 协程）一边在收消息一边又给 ROUTER 发消息"的耦合，并且**在等待 abort 发出去的过程中无法继续 recv**——下游引擎可能因为前端没人收 PUSH 消息而堆积。

拆开后：协程 A 永远只 `recv`，永不阻塞；协程 B 慢慢做 detokenize 和反向 abort，互不干扰。

### 6.6.2 `process_outputs` 同时支持 `LLMEngine` 和 `AsyncLLM`

注意源码里有这两段：

```python
if req_state.queue is not None:
    # AsyncLLM: put into queue for handling by generate().
    req_state.queue.put(request_output)
else:
    # LLMEngine: return list of RequestOutputs.
    request_outputs.append(request_output)
```

也就是说同一个 `OutputProcessor` 类既被 AsyncLLM 用，也被 LLMEngine 用：

- **AsyncLLM**：每个请求有专属 queue，结果**塞进 queue**；
- **LLMEngine**：没有 queue，结果**塞进列表返回**给调用方（同步用）。

这就是为什么 `OutputProcessor` 注册请求时 `queue` 参数是 Optional 的。

### 6.6.3 弱引用避免循环引用

```python
_self_ref = weakref.ref(self) if output_handler else None
```

`process_outputs_socket` 协程是个长寿命的 asyncio 任务，如果它**持有 `self` 的强引用**，就会形成循环引用：`AsyncMPClient ↔ asyncio.Task`，哪怕外面没人用了 GC 也回收不了。

vLLM 用 `weakref.ref(self)` 弱引用，需要时 `_self_ref()` 临时解出来用——一旦外部全部释放，弱引用解出来就是 None，协程会自然退出。这是个非常重要的工程细节，否则线上服务会出现"流量打过去就涨内存、流量停了也不下来"的诡异现象。

---

## 6.7 attach 调试建议

attach 客户端（API Server）进程，把断点放在以下位置看一次完整流程：

| 文件 | 行附近 | 关注点 |
|---|---|---|
| `vllm/v1/engine/core_client.py` | `process_outputs_socket` 中 `outputs_queue.put_nowait(outputs)` | 看 PULL 收到一批新 outputs |
| `vllm/v1/engine/async_llm.py` | `_run_output_handler.output_handler` 中 `outputs = await engine_core.get_output_async()` | 看协程 B 取出一批 outputs |
| `vllm/v1/engine/output_processor.py` | `process_outputs` 中 `req_state.queue.put(request_output)` | 看一条 RequestOutput 真正塞进私有队列 |

调用 curl 一次 `--max-tokens 5` 的请求，应该能看到第 3 个断点被触发 5 ~ 6 次（每个 token 一次 + 终止一次）。

---

## 6.8 小结 & 给下一章的引子

到这里你应该已经能回答：

> Q：vLLM 的 AsyncLLM 是怎么把引擎 PUSH 出来的结果分发到每个请求的私有队列的？
>
> A：分两段流水线：
>
> **第 1 段（协程 A）**：`AsyncMPClient.process_outputs_socket`
> 1. `await output_socket.recv_multipart(copy=False)` 从 PULL 套接字拉数据；
> 2. `decoder.decode(frames)` 反序列化成 `EngineCoreOutputs`；
> 3. `outputs_queue.put_nowait(outputs)` 放进公共队列。
>
> **第 2 段（协程 B）**：`AsyncLLM._run_output_handler.output_handler`
> 1. `outputs = await engine_core.get_output_async()` 从公共队列取出；
> 2. 把 outputs 切 chunk，遍历每个 `EngineCoreOutput`；
> 3. 用 `request_id` 在 `OutputProcessor.request_states` 找到 `RequestState`；
> 4. 增量 detokenize、构造 `RequestOutput`、`req_state.queue.put(request_output)` 塞进私有队列；
> 5. 如果发现 stop 字符串就 `abort_requests_async` 反向通知引擎。

下一章我们要回答的最后一个问题：

> 既然每个请求的 token 都已经按时被塞进了它的私有队列，那 `AsyncLLM.generate()` 协程是怎么把它们**流式**地 `yield` 给 HTTP 客户端、最终变成浏览器看到的 SSE 推送的？

答案见 [`07_streaming.md`](./07_streaming.md) ——下一站是 `AsyncLLM.generate()` 的 `while` 循环，看它如何"来一个 yield 一个"。
