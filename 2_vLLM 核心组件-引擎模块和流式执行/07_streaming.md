# 第 7 章：流式返回 —— `AsyncLLM.generate` 的 `yield` 循环

## 这一章要讲什么？

到第 6 章为止，整条流水线已经基本走完：

```
HTTP 请求 → AsyncLLM.add_request → 引擎进程跑模型 → 引擎 PUSH 推回
            → AsyncLLM PULL 收到 → process_outputs → 塞进每请求私有队列
```

这一章我们补上**最后一公里**——这条私有队列里的 `RequestOutput` 是怎么变成 HTTP 客户端浏览器里"一个字一个字蹦出来"的流式输出的？

具体来说：

- `AsyncLLM.generate()` 是怎么定义的？为什么是 `async def` + `yield`？
- 这种"异步生成器（async generator）"在 Python 层面是怎么工作的？
- 私有队列、`asyncio.Event`、`yield` 三者之间是什么关系？
- `q.get_nowait() or await q.get()` 这种古怪写法是为了什么？
- 客户端如果中途断开连接，整个调用栈会发生什么？

> **专有名词速查**：
>
> - **异步生成器（async generator）**：Python 3.6 引入的语法。一个用 `async def` 定义、内部使用 `yield` 的函数。它返回 `AsyncGenerator` 对象，调用方用 `async for x in gen():` 消费。每个 `yield` 处都会让出执行权给事件循环，不会阻塞其他协程。
> - **SSE（Server-Sent Events，服务端推送事件）**：HTTP 协议上的一种服务端→客户端单向推送机制。响应头是 `Content-Type: text/event-stream`，响应体是一系列 `data: ...\n\n` 块。OpenAI Streaming API 用的就是 SSE。
> - **`STREAM_FINISHED`**：vLLM 内部的一个哨兵对象（sentinel），表示"流式输入已结束，请关闭这个生成器"。

---

## 7.1 入口：FastAPI 路由如何调用 `generate`

为了定位本章的视角，先看一下"上面"是怎么调 `generate` 的。OpenAI Server 里大致是这样：

```python
# 简化版的 vLLM OpenAI 兼容 server 代码（伪代码）

@app.post("/v1/chat/completions")
async def chat_completion(request: ChatCompletionRequest):
    if not request.stream:
        # 非流式：等全部生成完一次性返回
        final_output = None
        async for output in async_llm.generate(prompt, sampling_params, request_id):
            final_output = output
        return final_output.to_openai_response()
    else:
        # 流式：用 SSE 推送
        async def event_stream():
            async for output in async_llm.generate(prompt, sampling_params, request_id):
                delta = output.to_openai_delta()
                yield f"data: {json.dumps(delta)}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(event_stream(), media_type="text/event-stream")
```

注意两点：

- **非流式**也用 `async for`，只是丢弃中间结果，只保留最后一个；
- **流式**则在每条 output 到达时立刻 `yield` 一段 SSE 数据，HTTP 框架（Starlette）就会把它推到客户端。

所以**无论 stream 是否开启**，底层都是 `async for output in async_llm.generate(...)`。我们这一章关注的就是 `generate` 这个**异步生成器**。

---

## 7.2 `generate` 完整源码

源码：`vllm/v1/engine/async_llm.py`，第 521 行起：

```521:631:vllm-main/vllm/v1/engine/async_llm.py
    async def generate(
        self,
        prompt: EngineCoreRequest
        | PromptType
        | EngineInput
        | AsyncGenerator[StreamingInput, None],
        sampling_params: SamplingParams,
        request_id: str,
        *,
        prompt_text: str | None = None,
        lora_request: LoRARequest | None = None,
        tokenization_kwargs: dict[str, Any] | None = None,
        trace_headers: Mapping[str, str] | None = None,
        priority: int = 0,
        data_parallel_rank: int | None = None,
        reasoning_ended: bool | None = None,
    ) -> AsyncGenerator[RequestOutput, None]:
        """
        Main function called by the API server to kick off a request
            * 1) Making an AsyncStream corresponding to the Request.
            * 2) Processing the Input.
            * 3) Adding the Request to the Detokenizer.
            * 4) Adding the Request to the EngineCore (separate process).

        A separate output_handler loop runs in a background AsyncIO task,
        pulling outputs from EngineCore and putting them into the
        per-request AsyncStream.

        The caller of generate() iterates the returned AsyncGenerator,
        returning the RequestOutput back to the caller.
        """

        q: RequestOutputCollector | None = None
        try:
            q = await self.add_request(
                request_id,
                prompt,
                sampling_params,
                lora_request=lora_request,
                tokenization_kwargs=tokenization_kwargs,
                trace_headers=trace_headers,
                priority=priority,
                data_parallel_rank=data_parallel_rank,
                prompt_text=prompt_text,
                reasoning_ended=reasoning_ended,
            )

            # The output_handler task pushes items into the queue.
            # This task pulls from the queue and yields to caller.
            finished = False
            while not finished:
                # Note: drain queue without await if possible (avoids
                # task switching under load which helps performance).
                out = q.get_nowait() or await q.get()

                # Note: both OutputProcessor and EngineCore handle their
                # own request cleanup based on finished.
                assert isinstance(out, RequestOutput)
                finished = out.finished
                if out is not STREAM_FINISHED:
                    yield out

        # If the request is disconnected by the client, generate()
        # is cancelled or the generator is garbage collected. So,
        # we abort the request if we end up here.
        except (asyncio.CancelledError, GeneratorExit):
            if q is not None:
                await self.abort(q.request_id, internal=True)
            if self.log_requests:
                logger.info("Request %s aborted.", request_id)
            raise
        ...
```

去掉异常处理后，主线条只有 3 块：

```python
async def generate(self, prompt, sampling_params, request_id, ...):
    # 1) 增加请求
    q = await self.add_request(
        request_id, prompt, sampling_params, ...
    )

    # 2) 等队列就绪、即时 yield
    finished = False
    while not finished:
        out = q.get_nowait() or await q.get()
        finished = out.finished
        if out is not STREAM_FINISHED:
            yield out
```

正如类的 docstring 所说，**`output_handler` 后台任务负责把推理输出 push 进队列；`generate()` 这个协程则只负责从队列里 pull、并 yield 给 HTTP 调用方**。

**步骤极简**：
1. **提交请求**：`add_request` 为当前 `request_id` 创建唯一队列 `q`；
2. **等待就绪**：循环 `q.get_nowait() or await q.get()`，一旦 `process_outputs` 方法把解码后的输出放进 `q`，就即刻返回；
3. **即时 yield**：拿到一条就 `yield` 一条，**不攒完整响应**，实现流式输出。

我们逐句拆开。

---

## 7.3 第 1 步：`q = await self.add_request(...)`

第 5 章已经详细讲过 `add_request`。一句话回顾：

```
add_request() 内部：
  ├── input_processor.process_inputs(...)        # 文本→token id→EngineCoreRequest
  ├── _run_output_handler()                       # 确保后台任务在跑（懒启动）
  ├── queue = RequestOutputCollector(...)         # ★创建本请求的私有信箱
  ├── _add_request(request, ..., queue):
  │     ├── output_processor.add_request(req, queue)   # 注册 req_id → queue
  │     └── engine_core.add_request_async(request)     # ZMQ 发到引擎
  └── return queue                                # ★把信箱交给 generate
```

所以这一行干的事就是：

- 把请求送到引擎；
- 拿到这个请求**专属的、用来收 token 的"信箱"** `q`。

后面 `generate` 就专心从 `q` 里取东西。

---

## 7.4 第 2 步：等队列就绪、yield 给调用方

```python
finished = False
while not finished:
    out = q.get_nowait() or await q.get()
    finished = out.finished
    if out is not STREAM_FINISHED:
        yield out
```

短短 5 行，把所有"流式"的奥秘都包进来了。我们一行一行讲。

### 7.4.1 `q.get_nowait() or await q.get()`：性能优化的小巧思

回忆第 5 章 5.2.3 节 `RequestOutputCollector` 的两个 get 方法：

```python
def get_nowait(self) -> RequestOutput | PoolingRequestOutput | None:
    """Non-blocking get operation."""
    output = self.output
    if output is not None:
        self.output = None
        self.ready.clear()
    if isinstance(output, Exception):
        raise output
    return output

async def get(self) -> RequestOutput | PoolingRequestOutput:
    """Get operation blocks on put event."""
    while (output := self.output) is None:
        await self.ready.wait()
    self.output = None
    self.ready.clear()
    if isinstance(output, Exception):
        raise output
    return output
```

为什么要先 `get_nowait`、再 `await get`？

**原因**：每次 `await` 都意味着"协程让出执行权 → 事件循环调度 → 协程再被唤醒"，至少有一次 task 切换开销（几十微秒级）。在**高并发场景**下，这个开销会累积成可观的延迟。

**优化逻辑**：

- 大多数时候 `process_outputs` 把 token 塞进队列后，`generate` 的下一次循环就能立刻取到数据；
- 这种情况下 `q.get_nowait()` 就直接拿到了，**根本不进入 await**——零切换开销！
- 只有当队列暂时是空的（没新 token 到达）、`get_nowait()` 返回 `None` 时，才退而求其次 `await q.get()`（等 `asyncio.Event` 被 set）。

`A or await B` 利用了 Python 的短路求值——如果 A 是 truthy（`RequestOutput` 对象总是 truthy），就跳过 await B。这个写法在 vLLM 注释里也说得很清楚：

> Note: drain queue without await if possible (avoids task switching under load which helps performance).

### 7.4.2 `finished = out.finished`：何时退出循环

每条 `RequestOutput` 都有一个 `finished: bool` 字段，由 `OutputProcessor.process_outputs` 在构造时填好——只有该请求的**最后一个 output**（包含 `finish_reason` 不为 None 的那一个）会被标 `finished=True`。

所以这个 while 循环的退出条件就是「**收到最后一个 output**」。

### 7.4.3 `if out is not STREAM_FINISHED: yield out`

`STREAM_FINISHED` 是个特殊的哨兵对象（在 `vllm/outputs.py` 中定义）。它**不是**给客户端看的真正 output，而是 `OutputProcessor` 内部用来通知 `generate`：「流式输入已经被消费完了，可以收摊」。具体场景在流式输入（streaming input）才会出现，普通 chat completion 几乎不会触发。所以一般情况你看不到这条分支。

如果不是 `STREAM_FINISHED`，就 `yield out`——这是整个流程**最重要**的一行：

- `yield` 让出执行权，把 `out` 交给 `async for` 的调用方（比如 OpenAI Server 的 SSE 处理）；
- 调用方处理完 `out`（写入 HTTP 响应、推送给浏览器）之后，**再回来**让 `generate` 继续走 while 循环；
- 如此反复，直到 `finished = True`。

### 7.4.4 一张时序图

我们用一张时序图把"塞进队列"和"yield 出去"的协作过程画清楚：

```
时间 →
                                                                
[output_handler  协程]   put,put            put                   put(finished)
                       ▲     ▲              ▲                     ▲
                       │     │              │                     │
                ─■─■─■─┘     │  ─■─■─■─■─■─┘  ─■─■─■─■─■─■─■─■─■─┘
                  推理 step 1     推理 step 2          推理 step 3 (最后)
                                                                
  RequestOutputCollector q
   self.output / self.ready   ●     ●        ●                    ●
                                                                
                       │     │              │                     │
                       ▼     ▼              ▼                     ▼
[generate 协程]      get   get             get                   get
                     yld   yld             yld                   yld
                       │     │              │                     │
                       ▼     ▼              ▼                     ▼
[FastAPI / SSE]     send  send           send                   send "[DONE]"
                                                                
                       │     │              │                     │
                       ▼     ▼              ▼                     ▼
[客户端浏览器]      "你"    "好"         "，"                   "！"
```

可以看到：

- 推理是按 step 节奏的（每 step 几十毫秒），**所以 token 经常成批到达**；
- `get_nowait` 在批内能连续拿到几次，省掉切换开销；
- `yield` 和 SSE write 之间是真正的"实时"，每 step 一次 token 都能立刻推到浏览器。

这就是 vLLM 流式输出"打字机效果"的真相。

---

## 7.5 异常路径：客户端断连怎么办？

`generate()` 还有一段**关键的异常处理**：

```python
except (asyncio.CancelledError, GeneratorExit):
    if q is not None:
        await self.abort(q.request_id, internal=True)
    if self.log_requests:
        logger.info("Request %s aborted.", request_id)
    raise
```

什么时候会进这里？

1. **`asyncio.CancelledError`**：客户端的 HTTP 连接断了，FastAPI / Starlette 检测到后会 `cancel()` 这个 task，传到 `generate()` 体内变成 `CancelledError`。
2. **`GeneratorExit`**：上层 `async for` 被中断（比如调用方代码抛了别的异常），Python 在销毁生成器时会注入这个异常。

不管哪种，**vLLM 的反应都是：调用 `self.abort(request_id, internal=True)`**——把这个请求从队列、调度器、引擎里全部清掉。

`abort` 内部还是走我们熟悉的 ROUTER 套接字 → ABORT 类型消息 → 引擎的 `process_input_sockets` → `aborts_queue` → `abort_requests` 路径。引擎收到后把这个请求从 `Scheduler` 的 active list 里删掉，**不再为它跑下一步推理**——这样就能立刻释放它占的 KV cache，让其他请求用。

> **没有这个 abort 会发生什么？**  
> 客户端断了，但引擎不知道，会继续给这个请求生成 token、push 出来。AsyncLLM 一侧的 `OutputProcessor` 能识别"已 abort"的过期 outputs 直接丢弃（第 6 章 6.4.1 节），但**KV cache 一直占着不释放**——并发上来后会很快导致 OOM 或者吞吐崩盘。所以这个 abort 是**生产环境必不可少**的健壮性机制。

---

## 7.6 完整流式调用链回顾

把 1 ~ 7 章的所有内容用一张图串起来：

```
┌────────────────── HTTP 客户端（浏览器/curl） ──────────────────┐
│  POST /v1/chat/completions  stream=true                       │
└────────────────────────────────┬───────────────────────────────┘
                                 │
                                 ▼
┌────────────────── API Server / AsyncLLM 进程 ──────────────────┐
│ FastAPI 路由处理函数                                            │
│   async for out in async_llm.generate(prompt, params, req_id): │
│     yield format_sse(out)                  ◄────────┐          │
│                                                     │          │
│ AsyncLLM.generate(...)                              │          │
│   q = await add_request(...)              ┌──── ── ── ── ──┐   │
│   while not finished:                     │ 协程 B：output_handler│
│     out = q.get_nowait() or await q.get() │ outputs = await       │
│     finished = out.finished               │   engine_core.        │
│     yield out                             │   get_output_async()  │
│                                           │ output_processor.     │
│ AsyncLLM.add_request(...)                 │   process_outputs(...)│
│   queue = RequestOutputCollector(...)     │  → req_state.queue.put│
│   output_processor.add_request(req, queue)│                       │
│   await engine_core.add_request_async(req)│                       │
│                                           │ 协程 A：              │
│ AsyncMPClient.add_request_async(req)      │  process_outputs_     │
│   request.client_index = self.client_index│  socket               │
│   _send_input(ADD, request)               │   while True:         │
│     msg = (req_type, *encoder.encode(req))│     frames = await    │
│     _send_input_message(msg, engine, req) │       output_socket.  │
│       msg = (engine_id,) + msg            │       recv_multipart()│
│       input_socket.send_multipart(msg)    │     outputs = decoder.│
│                  │                        │       decode(frames)  │
└──────────────────┼────────────────────────┴────▲──────────────────┘
                   │ ROUTER → DEALER       PUSH   │ → PULL
                   ▼ （第 3 章）                  │ （第 6 章）
┌──────────────────┴───────────────────────┬─────┴──────────────────┐
│ EngineCoreProc 进程                       │                        │
│                                           │                        │
│ Thread 1: process_input_sockets           │ Thread 3: process_     │
│   poller.poll() → recv_multipart →        │   output_sockets       │
│   decode → input_queue.put                │   while True:          │
│                                           │     output =           │
│                  ▼                        │       output_queue.get │
│ Thread 2: 主线程 run_busy_loop             │     buffers = encoder. │
│   _process_input_queue():                 │       encode_into(...) │
│     req = input_queue.get()               │     sockets[ci].       │
│     _handle_client_request(...)           │       send_multipart   │
│       scheduler.add_request(req)          │       (buffers)        │
│   _process_engine_step():                 │                        │
│     scheduler.schedule()                  │                        │
│     executor.execute() (跑模型)           │                        │
│     for o in outputs:                     │                        │
│       output_queue.put((ci, o)) ──────────┘                        │
└────────────────────────────────────────────────────────────────────┘
```

---

## 7.7 一个常被问到的问题：流式输出和 KV cache

> 问：每生成一个 token 就要 PUSH 一次 ZeroMQ 消息，会不会很慢？要不要攒一批再发？

答：vLLM **不主动攒**。原因有两点：

1. **延迟敏感**：流式输出的核心目标是**首字节延迟**和**token 间间隔**——每多攒一拍就多几十毫秒延迟。
2. **背压自动**：如果客户端消费不过来，`process_outputs` 在 `req_state.queue.put` 时会**合并**多条 output（见第 5 章 5.2.3 的 `RequestOutputCollector.put`），自然形成"消费快就细粒度推、消费慢就粗粒度推"的弹性。这是个非常优雅的设计——**生产端永远不需要决策"该不该攒"，由消费端决定**。

> 问：多个 GPU 进程（TP > 1）的话，谁来 PUSH？

答：永远是**主引擎进程（rank 0 那个 EngineCoreProc）**。其他 TP rank 的 Worker 进程只跑 GPU 计算，**不直接和 AsyncLLM 通信**。引擎把 RPC 收回的多 worker 输出聚合后再统一 PUSH。

---

## 7.8 调试小贴士

attach API Server 进程，断点放在：

| 文件 | 位置 | 关注 |
|---|---|---|
| `vllm/v1/engine/async_llm.py` | `generate` 中 `out = q.get_nowait() or await q.get()` | 看每次取到 output 的内容 |
| `vllm/v1/engine/async_llm.py` | `generate` 中 `yield out` | 看每条 output 是怎么被 yield 出去 |
| `vllm/v1/engine/async_llm.py` | 异常分支 `await self.abort(q.request_id, internal=True)` | 模拟客户端断连，看 abort 路径 |

模拟客户端断连：

```bash
# 启动一个流式请求，然后立即 Ctrl+C 中断
curl -N --noproxy '*' http://127.0.0.1:13311/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3-1.7B","messages":[{"role":"user","content":"用1000字介绍vLLM"}],"max_tokens":2000,"stream":true}'
# 这时候 Ctrl+C
```

观察：
1. `generate` 应该接到 `CancelledError`；
2. `self.abort` 被调用；
3. 引擎 `process_input_sockets` 收到 ABORT 消息（在引擎进程的 attach session 里能看到）；
4. 该请求的 KV cache 立即被释放。

---

## 7.9 小结

到这里你应该已经能回答：

> Q：vLLM 是怎么把生成的 token 流式 yield 给 HTTP 客户端的？
>
> A：核心就是 `AsyncLLM.generate()` 这个**异步生成器**：
>
> 1. **提交请求**：`q = await self.add_request(...)` 创建并拿到本次请求的私有队列（`RequestOutputCollector`）；
> 2. **等队列就绪 + 即时 yield**：在 `while not finished` 循环里反复 `q.get_nowait() or await q.get()`，拿到一条 `RequestOutput` 立即 `yield`，**不攒完整响应**；
> 3. **`get_nowait or await get`** 是性能小优化——多数情况队列里有数据就跳过 `await`，避免 task 切换；
> 4. **客户端断连**会触发 `CancelledError`/`GeneratorExit`，进异常分支调用 `self.abort(request_id)`，沿 ROUTER 套接字反向通知引擎释放该请求的资源。

下一章是本章的总结，包含一页纸全景图、调试方法手册和常见问答，帮你建立长期记忆——见 [`08_summary.md`](./08_summary.md)。
