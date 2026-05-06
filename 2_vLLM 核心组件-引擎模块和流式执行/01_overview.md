# 第 1 章：vLLM 引擎模块整体架构

## 这一章要讲什么？

在正式扎进 ZeroMQ 套接字与源码细节之前，我们需要先建立一个**世界观**：vLLM 在线推理服务到底由哪些进程组成？它们之间用什么方式通信？一条用户请求从 HTTP 接入到 GPU 推理结果返回，**总体路径**是什么？

后续 2 ~ 7 章会分别深入讲：

- 第 2 章：vLLM 用到的 ZeroMQ（ZMQ）三种通信模式各自的特点
- 第 3、4 章：引擎进程（`EngineCoreProc`）如何用 ZeroMQ 接收请求、发送结果
- 第 5、6 章：前端进程（`AsyncLLM`）如何把请求转发给引擎、又把引擎结果分发回每个请求
- 第 7 章：异步生成器 `generate()` 如何把队列里的 token **流式 yield** 给客户端

---

## 1.1 入场背景：vLLM 在线服务启动时发生了什么

先建立一个粗略的世界观。当你执行下面这条命令时：

```bash
vllm serve Qwen/Qwen3-1.7B --port 13311
```

vLLM 在你机器上启动的进程结构大致如下：

```
┌──────────────────────────────────────────────────┐
│ 进程 A：API Server 进程                           │
│  ┌────────────────────────────────────────────┐  │
│  │ FastAPI / Uvicorn HTTP 服务                │  │
│  │   - /v1/chat/completions                  │  │
│  │   - /v1/completions                       │  │
│  └─────────────────┬──────────────────────────┘  │
│                    │ Python 函数调用             │
│                    ▼                              │
│  ┌────────────────────────────────────────────┐  │
│  │ AsyncLLM（asyncio 引擎客户端）              │  │
│  │   - add_request() / generate() / abort()  │  │
│  │   - OutputProcessor                       │  │
│  │   - 内部持有 AsyncMPClient                 │  │
│  └─────────────────┬──────────────────────────┘  │
└────────────────────┼─────────────────────────────┘
                     │
        ZeroMQ（基于 TCP / IPC，跨进程通信）
                     │
┌────────────────────▼─────────────────────────────┐
│ 进程 B：EngineCoreProc 进程                       │
│  ┌────────────────────────────────────────────┐  │
│  │ EngineCore 主类                            │  │
│  │   - Scheduler                             │  │
│  │   - Executor → Worker 进程组（每张 GPU 1 个）│  │
│  │   - input_queue / output_queue            │  │
│  └────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────┘
                     │
            通过 RPC（基于 ZeroMQ + 共享内存）
                     │
   ┌─────────┬───────┴───────┬─────────┐
   ▼         ▼               ▼         ▼
┌──────┐ ┌──────┐         ┌──────┐ ┌──────┐
│Worker│ │Worker│   ...   │Worker│ │Worker│
│GPU 0 │ │GPU 1 │         │GPU N │ │GPU N │
└──────┘ └──────┘         └──────┘ └──────┘
```

几个关键概念先讲清楚：

| 名词 | 含义 |
|---|---|
| **API Server 进程** | 跑 HTTP 服务的进程，对外暴露 OpenAI 兼容接口（如 `/v1/chat/completions`）。它内部不做模型推理，只负责协议转换、转发请求、流式返回响应 |
| **AsyncLLM** | API Server 进程内部的「引擎客户端」对象。是 `asyncio` 风格的 Python 类，提供 `add_request()`、`generate()` 等异步接口 |
| **EngineCoreProc** | 真正跑模型的「引擎进程」。它是一个独立的操作系统进程（通常用 `multiprocessing` 启动），加载了模型、调度器、执行器，是 GPU 推理的总指挥 |
| **EngineCore** | 引擎核心类。`EngineCoreProc` 继承自它并加了一层 ZeroMQ 通信外壳。注意：「Engine」这个词在 vLLM 里有时指 `LLMEngine`，有时指 `EngineCore`/`EngineCoreProc`，本章后面统一用「引擎进程」「引擎核心」这种全称避免歧义 |
| **Scheduler（调度器）** | 在引擎核心内部，负责决定「下一步要把哪些请求送进 GPU 跑」。本章不展开，会有专门一章讲 |
| **Executor（执行器）** | 调度器决定要算什么后，由执行器把任务派发给所有 Worker 进程，让它们各自在自己的 GPU 上做一次 forward |
| **Worker** | 工作进程，**每张 GPU 一个 Worker**。第 1 章已经讲过 |
| **RPC（Remote Procedure Call，远程过程调用）** | "跨进程调函数"机制。本章里出现两层 RPC：1) API Server 进程与引擎进程之间（基于 ZeroMQ 自定义协议）；2) 引擎进程与 Worker 进程组之间（vLLM `Executor` 抽象） |
| **ZeroMQ（ZMQ）** | 一个轻量级的高性能消息队列库。它不需要中间消息代理（broker-less），直接在两个进程之间建立 TCP 或 Unix 套接字连接传消息。我们后面会用一整章讲它 |

> **为什么 API Server 和 引擎进程要分开？**
>
> 因为 GPU 推理是 CPU 重 + GIL 占用严重的工作（msgpack 编解码、调度逻辑等都吃 CPU），如果跟 HTTP 服务放在同一个 Python 进程里，HTTP 协程就会被周期性卡死，请求延迟抖动很大。
>
> 拆成两个进程后：API Server 进程**只跑 asyncio 协程**，永远不阻塞；引擎进程**专心管 GPU**。两边通过 ZeroMQ 通信，HTTP 高并发和 GPU 重负载互不干扰。

---

## 1.2 LLMEngine vs AsyncLLM：离线 vs 在线

vLLM 提供两套引擎客户端，对应两种使用场景：

### 离线推理（Offline Inference）—— `LLMEngine`

```python
from vllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen3-1.7B")
prompts = ["你好，世界！", "vLLM 是什么？", "解释一下 KV cache。"]
outputs = llm.generate(prompts, SamplingParams(max_tokens=128))
for o in outputs:
    print(o.outputs[0].text)
```

特点：
- **同步**：`generate()` 调一次返回全部结果，**等所有 token 都出完才返回**。
- **批量**：一次性给一批 prompts，引擎内部连续推理直到全部完成。
- **场景**：评测、离线数据生成、批量翻译、批量打标签等。

### 在线服务（Online Serving）—— `AsyncLLM`

```python
async for output in async_llm.generate(prompt, sampling_params, request_id="req-1"):
    yield output  # 每生成一个 token（或一段）就 yield 出去
```

特点：
- **异步**：`generate()` 是 `async` 函数，返回一个 `AsyncGenerator`（异步生成器），用 `async for` 消费。
- **流式**：每生成一个 token 就立即返回给客户端（OpenAI 协议下表现为 `data: ...\n\n` 的 SSE 推送），不用等全部完成。
- **多请求并发**：同一时刻可能有几十甚至上百个请求处于「生成中」状态，互相之间是连续批处理（continuous batching）。
- **场景**：在线聊天服务、API Gateway、Agent 应用等。

> **本章的全部精力都放在 `AsyncLLM` 上**，因为它涉及到的进程通信、流式输出、并发请求管理才是 vLLM 真正复杂的地方。`LLMEngine` 是它的简化版：跑在同一个进程里，没有 ZeroMQ，不需要异步队列。

---

## 1.3 为什么用 ZeroMQ，不用 `multiprocessing.Queue`？

很多读者第一次看到这个架构会问：Python 的 `multiprocessing` 模块自带 `Queue`，不也能跨进程通信吗？为什么 vLLM 要引入 ZeroMQ？

原因有以下几点：

1. **`multiprocessing.Queue` 必须由父进程 fork 出来的子进程使用，跨机部署完全做不到**。而 vLLM 在生产环境经常跨机器部署（比如前端 API Server 在 Pod A，引擎在 Pod B），ZeroMQ 天然支持 TCP 跨主机连接。
2. **`multiprocessing.Queue` 是「点对点」的**——两个进程之间得各自维护一个队列对象，做 N 个引擎的负载均衡时代码会很丑。ZeroMQ 的 `ROUTER` / `DEALER` 套接字内置「客户端身份识别 + 自动路由」，写出来非常优雅。
3. **`multiprocessing.Queue` 在 Python 端做 pickle，性能受限**。ZeroMQ 是 C 写的，配合 vLLM 自己用 `msgpack` + zero-copy buffer 的序列化方案，能把同样大小的消息传输延迟降低一个数量级。
4. **`multiprocessing.Queue` 不天然支持「事件就绪通知」**。要等多个队列同时有数据，要么开多个轮询线程，要么用 select 系列 syscall 自己造。ZeroMQ 提供 `zmq.Poller`，一行代码搞定。

所以 vLLM 选择 ZeroMQ 是工程上必然的选择，不是某种炫技。

---

## 1.4 双工通信的两套套接字

注意上面的全景图里：**请求方向**和**响应方向**用的是**两套不同的 ZeroMQ 套接字**：

```
                    请求（用户的 prompt）
   AsyncLLM ──[ROUTER]────────────────────────────►[DEALER] EngineCoreProc
                                                              │
                                                              │ 跑模型
                                                              ▼
   AsyncLLM ◄[PULL]─────────────────────────────────[PUSH] EngineCoreProc
                    响应（模型生成的 token 流）
```

为什么要拆成两套？为什么不用一套套接字双向通信？

**核心原因：通信特性完全不同。**

| 维度 | 请求方向 | 响应方向 |
|---|---|---|
| **消息频率** | 客户端发一次请求就完事，不再发 | 引擎一旦开跑，每 step 都有结果要返回，频率高 |
| **消息大小** | 可能很大（完整 prompt + 多模态张量） | 通常很小（每次几个 token id） |
| **是否需要请求方等响应** | 否（提交完就回 add_request，不等结果） | 否（引擎只管推，不关心 client 收到没） |
| **是否需要识别消息来源** | 是（多个 API Server 都向一个引擎发请求） | 是（引擎要把结果按 client_index 路由回去） |
| **是否需要双向能力** | 引擎有时要回探测包给客户端 | 客户端从不主动给引擎回消息 |

总结：

- **请求方向需要双向、可识别身份、异步发送** → 选 `DEALER/ROUTER`（第 2 章会详细讲）。
- **响应方向只需要单向、高频、流式** → 选 `PUSH/PULL`（第 2 章会详细讲）。

> **一个反直觉的点**：在 vLLM 的实现里，**「请求方向」上 `EngineCoreProc` 是 DEALER（"客户端"角色），AsyncLLM 是 ROUTER（"服务端"角色）**。这跟我们直觉上「AsyncLLM 是客户端、Engine 是服务端」恰好相反。
>
> 这是因为 ZeroMQ 中 `DEALER/ROUTER` 的角色由「谁绑定端口、谁连过去」决定，而不是由「业务上谁是客户端」决定。AsyncLLM 在初始化时绑定 ROUTER 端口，引擎进程启动后主动连过去注册——所以技术上 AsyncLLM 是 ROUTER。第 3 章和第 5 章会详细解释这一点。

---

## 1.5 引擎进程内部的三线程协作

AsyncLLM 与引擎进程之间的 ZeroMQ 通信只是「外壳」。我们再放大一层，看引擎进程**内部**：

```
┌──────────────────────── EngineCoreProc 进程 ────────────────────────┐
│                                                                       │
│  ┌────────────────────────────┐                                       │
│  │ 线程 1：process_input_sockets │                                       │
│  │  - DEALER 套接字              │                                       │
│  │  - zmq.Poller 监听            │                                       │
│  │  - 收到请求 → 反序列化         │                                       │
│  │  - put 到 input_queue         │                                       │
│  └────────────────┬─────────────┘                                       │
│                   │                                                     │
│                   ▼                                                     │
│           input_queue (queue.Queue, 线程安全)                            │
│                   │                                                     │
│                   ▼                                                     │
│  ┌────────────────────────────┐                                        │
│  │ 线程 2：run_busy_loop         │  ←── 主线程，负责跑模型                │
│  │  while True:                 │                                       │
│  │    _process_input_queue()    │  从 input_queue 取请求 → Scheduler    │
│  │    _process_engine_step()    │  Scheduler.schedule + Executor.exec   │
│  │      └→ outputs.put()        │  把结果放进 output_queue              │
│  └────────────────┬─────────────┘                                       │
│                   │                                                     │
│                   ▼                                                     │
│           output_queue (queue.Queue, 线程安全)                           │
│                   │                                                     │
│                   ▼                                                     │
│  ┌────────────────────────────┐                                        │
│  │ 线程 3：process_output_sockets│                                        │
│  │  - PUSH 套接字                │                                       │
│  │  - get 出 output_queue        │                                       │
│  │  - 序列化 → send_multipart    │                                       │
│  └──────────────────────────────┘                                       │
└───────────────────────────────────────────────────────────────────────┘
```

注意一个关键设计：**主线程（线程 2）专心跑 GPU，不直接碰 ZeroMQ**。所有 ZeroMQ I/O 都委托给两个 daemon 线程做。这样设计的理由有两个：

1. **GIL 友好**：ZeroMQ 的 `recv` / `send` 在底层会**释放 GIL**（因为底层是 C 实现的网络 I/O）。让 I/O 线程占着这部分时间，主线程就有更多 GIL 时间用来调度模型，整体吞吐更高。
2. **解耦延迟**：模型一次 step 要几十毫秒，ZeroMQ 收发只要几十微秒。如果主线程串行做这两件事，请求响应就总会有「等模型 step 完才能收发」的卡顿。两个 I/O 线程独立异步跑就完全没这个问题。

这一设计对应的源码就在 `vllm/v1/engine/core.py` 中 `EngineCoreProc.__init__`，我们简单看一下：

```884:911:vllm-main/vllm/v1/engine/core.py
            # Background Threads and Queues for IO. These enable us to
            # overlap ZMQ socket IO with GPU since they release the GIL,
            # and to overlap some serialization/deserialization with the
            # model forward pass.
            # Threads handle Socket <-> Queues and core_busy_loop uses Queue.
            ready_event = threading.Event()
            input_thread = threading.Thread(
                target=self.process_input_sockets,
                args=(
                    addresses.inputs,
                    addresses.coordinator_input,
                    identity,
                    ready_event,
                ),
                daemon=True,
            )
            input_thread.start()

            self.output_thread = threading.Thread(
                target=self.process_output_sockets,
                args=(
                    addresses.outputs,
                    addresses.coordinator_output,
                    self.engine_index,
                ),
                daemon=True,
            )
            self.output_thread.start()
```

可以看到引擎进程一启动就 fork 出 2 个 daemon 线程：

- `input_thread` 跑 `process_input_sockets`（**第 3 章主角**）
- `output_thread` 跑 `process_output_sockets`（**第 4 章主角**）

而主线程自己之后会进入 `run_busy_loop`，那是「线程 2」的位置。

---

## 1.6 一条请求的完整生命周期（剧透版）

最后，我们用「上帝视角」把一条请求的完整生命周期串一遍，让你心里有个总图。后续每一章就是把下面某一步「放大 100 倍」来讲。

```
[1] curl 发起 HTTP 请求
     POST /v1/chat/completions  {"messages": [...], "stream": true}
                │
                ▼
[2] FastAPI 路由处理函数
     async def chat_completion(request):
         async for output in async_llm.generate(...):
             yield format_sse(output)
                │
                ▼
[3] AsyncLLM.generate(prompt, sampling_params, request_id)
     - q = await self.add_request(...)             # 建一个私有队列
     - while not finished:
         out = await q.get()                       # 等队列里有 token
         yield out                                 # 立即流式返回
                │
                ▼
[4] AsyncLLM.add_request → AsyncLLM._add_request
     - output_processor.add_request(...)           # 在 OutputProcessor 注册私有队列
     - await engine_core.add_request_async(req)    # 真正把请求扔过去
                │
                ▼
[5] AsyncMPClient.add_request_async → _send_input → _send_input_message
     - msg = (engine_id, RequestType.ADD, msgpack 编码的请求体)
     - await self.input_socket.send_multipart(msg)  # ROUTER 套接字发出
                │
                ▼   ─────── 跨进程边界 ────────
                │
[6] EngineCoreProc 内的 input_thread（process_input_sockets 函数）
     - poller.poll() 唤醒
     - msg = input_socket.recv_multipart()
     - request = decoder.decode(msg)               # msgpack 解码
     - input_queue.put((RequestType.ADD, request)) # 放进输入队列
                │
                ▼
[7] EngineCoreProc 主线程（run_busy_loop）
     - _process_input_queue() 拿出请求 → Scheduler.add_request(req)
     - _process_engine_step()
         - Scheduler 决定本次 step 跑谁
         - Executor 调度所有 Worker 跑一次 forward
         - 拿到 EngineCoreOutputs（含若干新生成的 token）
         - output_queue.put((client_index, outputs))
                │
                ▼
[8] EngineCoreProc 内的 output_thread（process_output_sockets 函数）
     - output = output_queue.get()
     - buffers = encoder.encode_into(outputs)     # msgpack 编码
     - sockets[client_index].send_multipart(buffers)  # PUSH 套接字推出
                │
                ▼   ─────── 跨进程边界 ────────
                │
[9] AsyncLLM 内的 output_handler 协程（process_outputs_socket）
     - frames = await output_socket.recv_multipart()  # PULL 套接字收
     - outputs = decoder.decode(frames)              # msgpack 解码
     - outputs_queue.put_nowait(outputs)             # 放进 AsyncMPClient 的公共队列
                │
                ▼
[10] AsyncLLM._run_output_handler 后台任务
     - outputs = await engine_core.get_output_async()  # 从公共队列取
     - output_processor.process_outputs(outputs)
         - 遍历每个 EngineCoreOutput
         - 按 request_id 找到 OutputProcessor 中对应的 RequestState
         - detokenize 转成文本
         - req_state.queue.put(request_output)        # 塞进该请求的私有队列
                │
                ▼
[3] 回到 generate() 那个 while 循环
     - q.get() 拿到 RequestOutput → yield 出去
     - FastAPI 把它格式化成 SSE 推送给浏览器 ✓
```

> **这就是本章后续所有内容的整体路线图**。每一步都对应后续某一章。比如第 5 步是第 5 章的内容，第 6 步是第 3 章，第 7 步是后续课程「调度器」的内容（不在本章范围），第 8 步是第 4 章……依此类推。

---

## 1.7 小结 & 给下一章的引子

到这里你应该已经能回答：

> Q：vLLM 在线推理服务由哪些进程组成？它们怎么通信？
>
> A：至少两个进程：
>
> 1. **API Server 进程**（含 `AsyncLLM`）：负责 HTTP 服务、请求转换、流式响应；
> 2. **EngineCoreProc 进程**：负责调度模型、跑 GPU、产生 token。
>
> 两者通过 **ZeroMQ** 跨进程通信，分两套套接字：
> - 请求方向：`DEALER ↔ ROUTER`（双向、异步、带身份识别）
> - 响应方向：`PUSH → PULL`（单向、流式）

下一章我们就要回答的问题是：

> ZeroMQ 的 `DEALER / ROUTER / PUSH / PULL / REQ / REP` 这一堆套接字到底是什么？它们的语义和限制是什么？vLLM 为什么这样选型？

答案见 [`02_zmq_basics.md`](./02_zmq_basics.md) ——我们用最小可运行的示例代码，把每种模式都跑一遍。
