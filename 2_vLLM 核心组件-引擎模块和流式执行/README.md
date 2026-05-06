# 第 2 章：vLLM 引擎模块与流式执行

> 目标读者：计算机科学本科生（懂 Python、了解过 HTTP 服务、对协程/线程有基本概念即可）
>
> 目标：读完之后，你能够把 vLLM 在线推理服务**从客户端发出 HTTP 请求一路追到 GPU 推理结果按 token 流式返回**的完整链路讲清楚，并且看懂源码里每一个 ZeroMQ 套接字的角色。

---

## 这是什么？

第 1 章我们已经知道：vLLM 启动后会把模型加载到 GPU，等着接活。但「接活」这件事到底是怎么发生的？一个 HTTP 请求经过多少进程、多少个队列才能把第一个 token 吐回给用户？

在 vLLM 的架构中，**Engine（引擎）** 模块根据使用场景分为两种：

| 场景 | 类名 | 用途 |
|---|---|---|
| **离线推理（Offline Inference）** | `LLMEngine` | 你写 Python 脚本批量跑模型，所有请求一次性提交、按顺序拿结果 |
| **在线服务（Online Serving）** | `AsyncLLM` | 启动一个 HTTP 服务（比如 OpenAI 兼容 API），客户端**异步**地不断发请求、不断收 token |

本章重点聚焦 **在线推理（AsyncLLM）**，因为它涉及到的进程间通信、流式输出、队列管理才是 vLLM 真正复杂的地方。

读完这一章，你将能回答：

1. `AsyncLLM` 和真正跑模型的 `EngineCore` 是同一个进程吗？如果不是，它们怎么通信？
2. 为什么 vLLM 选择用 ZeroMQ 而不是 Python 自带的 `multiprocessing.Queue`？
3. ZeroMQ 的 `REQ/REP`、`DEALER/ROUTER`、`PUSH/PULL` 三种模式分别适合什么场景？vLLM 为什么这样组合？
4. 一个 token 从模型输出到客户端浏览器，中间经过几次序列化、几个队列？
5. `curl` 一条请求过来，最先打到哪个套接字？最后从哪个 `yield` 返回？

---

## 阅读顺序

按下面这个顺序读，是从「ZeroMQ 基础原理」一路到「能读懂 vLLM 在线推理完整源码」的过程。

| 序号 | 文档 | 主题 |
|------|------|------|
| 1 | [`01_overview.md`](./01_overview.md) | **整体架构**：`AsyncLLM` 与 `EngineCoreProc` 的进程关系，请求/响应的双工数据流全景 |
| 2 | [`02_zmq_basics.md`](./02_zmq_basics.md) | **ZeroMQ 三种通信模式**：`REQ/REP`、`DEALER/ROUTER`（含 `zmq.Poller`）、`PUSH/PULL`，以及 vLLM 为什么这样选型 |
| 3 | [`03_engine_recv.md`](./03_engine_recv.md) | **引擎接收数据**：`EngineCoreProc.process_input_sockets` 完整源码解析（建立 DEALER 连接 → 注册 Poller → 解码请求 → 入队） |
| 4 | [`04_engine_send.md`](./04_engine_send.md) | **引擎发送数据**：`EngineCoreProc.process_output_sockets` 完整源码解析（PUSH 推送、零拷贝缓冲复用） |
| 5 | [`05_asyncllm_send.md`](./05_asyncllm_send.md) | **AsyncLLM 发送请求**：从 `add_request()` 到 `AsyncMPClient.add_request_async()` 的完整调用链 |
| 6 | [`06_asyncllm_recv.md`](./06_asyncllm_recv.md) | **AsyncLLM 接收结果**：`process_outputs_socket` → `OutputProcessor.process_outputs` 如何把公共结果队列拆分到每个请求的私有队列 |
| 7 | [`07_streaming.md`](./07_streaming.md) | **流式返回**：`AsyncLLM.generate` 异步生成器如何「来一个 token，yield 一个 token」 |
| 8 | [`08_summary.md`](./08_summary.md) | **总结与调试**：一页纸总览、attach 调试方法、常见问答 |

> 阅读建议：第 1、2 章是理论基础，**必须读完再往下**；第 3 ~ 6 章按「请求路径 → 响应路径」配对阅读效果最好（先 5 再 3 看请求怎么走，先 4 再 6 看响应怎么走）；第 7 章是把流式输出的最后一公里串起来；第 8 章用于复习和调试参考。

---

## 配套示例代码

为了帮你**先用最小可运行的例子**理解 ZeroMQ 三种模式，本章提供了一组独立的 Python 示例（在 `code/course1/` 目录下）。建议你**边读第 2 章边运行这些例子**，对照着输出理解每种模式的特点。

```text
code/course1/
├── req/                       # REQ/REP 同步请求-应答
│   ├── server.py              #   服务端（zmq.REP）
│   ├── client.py              #   正常客户端（zmq.REQ）
│   └── client_bad.py          #   故意连发两次请求，演示 REQ 状态机出错
├── deal/                      # DEALER/ROUTER 异步多客户端
│   ├── server.py              #   单进程内启动 1 个 engine + 3 个 client（阻塞接收版）
│   └── server_poller.py       #   在 server 上加了 zmq.Poller 的非阻塞版
└── push/                      # PUSH/PULL 单向流式推送
    ├── server.py              #   逐个 token 推送（PUSH 端）
    └── client.py              #   持续接收（PULL 端）
```

启动方式（每个文件开头都有注释说明）：

```bash
# REQ/REP
python code/course1/req/server.py    # 终端 1
python code/course1/req/client.py    # 终端 2

# DEALER/ROUTER（单文件内含 1 engine + 3 clients）
python code/course1/deal/server.py
python code/course1/deal/server_poller.py

# PUSH/PULL
python code/course1/push/server.py    # 终端 1（PULL 端，等待数据）
python code/course1/push/client.py    # 终端 2（PUSH 端，开始推送）
```

> ⚠️ 运行前请先 `pip install pyzmq`。

---

## 一句话总结整张图

下面这张图把 vLLM 在线推理的「请求—响应」双工数据流画在了一张图上。**它是后续所有章节的导航地图**，每一个套接字、每一个队列在后面都会被单独拆开讲。

```
┌─────────────────────────────────── 进程 A：API Server / AsyncLLM ───────────────────────────────┐
│                                                                                                  │
│  HTTP 请求                          ┌────────────────┐         ┌─────────────────────────────┐  │
│  (curl/OpenAI client)  ─────────►   │  AsyncLLM      │◄───────►│ OutputProcessor             │  │
│                                     │  .generate()   │  注册   │  request_states[req_id]     │  │
│                                     └───────┬────────┘  per-   │  ──► 每个请求一条私有队列   │  │
│                                             │           req    │      RequestOutputCollector │  │
│                                             ▼           queue  └─────────────▲───────────────┘  │
│                                     ┌────────────────┐                       │                  │
│                                     │ AsyncMPClient  │                       │ 把 token 塞进     │
│                                     │ ─ input_socket │                       │ 对应私有队列      │
│                                     │   (ROUTER)     │                       │                  │
│                                     │ ─ output_socket│                       │                  │
│                                     │   (PULL)       │   ◄──── outputs_queue (公共队列) ◄────┐ │
│                                     └───┬────────────┘                                       │ │
│                                         │ ▲                                                  │ │
│                                  send_  │ │recv_multipart                                    │ │
│                                multipart│ │（异步协程 process_outputs_socket）               │ │
└─────────────────────────────────────────┼─┼──────────────────────────────────────────────────┼─┘
                                          │ │                                                  │
                ZeroMQ：DEALER ◄────────► ROUTER          ZeroMQ：PUSH ──────────────────► PULL
                                          │ │                                                  │
┌─────────────────────────────────────────▼─┼──────────────────────────────────────────────────┼─┐
│ 进程 B：EngineCoreProc                    │                                                  │ │
│                                           │                                                  │ │
│  ┌─────────────────────────┐              │              ┌──────────────────────────┐        │ │
│  │ 线程 1                   │              │              │ 线程 3                    │        │ │
│  │ process_input_sockets   │◄────────────┘              │ process_output_sockets   │────────┘ │
│  │ DEALER + zmq.Poller     │                            │ PUSH                      │          │
│  │ 解码 → input_queue.put  │                            │ 编码 → socket.send_multi  │          │
│  └────────────┬────────────┘                            └────────────▲──────────────┘          │
│               │                                                      │                          │
│        input_queue (Python queue.Queue)                       output_queue (Python queue.Queue) │
│               │                                                      │                          │
│               ▼                                                      │                          │
│  ┌─────────────────────────────────────────────────────────────────────────────┐                │
│  │ 线程 2（busy loop）                                                          │                │
│  │   while True:                                                                │                │
│  │     _process_input_queue()  ──► 从 input_queue 取请求 → Scheduler.add_request│                │
│  │     _process_engine_step()  ──► Scheduler 调度 → Executor 跑模型一步         │                │
│  │                              ──► 把 EngineCoreOutputs 塞进 output_queue ────┘                │
│  └─────────────────────────────────────────────────────────────────────────────┘                │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
```

整张图记住几个要点：

- **进程 A（前端）和 进程 B（引擎）是两个独立的操作系统进程**，靠 ZeroMQ 跨进程通信。
- **进程 B 内部有 3 个线程**：1) 收请求线程，2) 模型循环线程（busy loop），3) 发结果线程。三者通过 Python 的 `queue.Queue` 解耦。
- **请求方向用 DEALER/ROUTER**（双工、异步、可以来回发），**响应方向用 PUSH/PULL**（单向、流式、不需要回应）。
- AsyncLLM 一侧每个请求都有 **一条私有队列**，由 `OutputProcessor` 按 `request_id` 维护——这是流式输出能做到「来一个 token 立刻 yield 一个」的关键。

---

## 涉及的 vLLM 源码地图

下面这些文件就是后续章节会反复出现的「主角」，先收藏：

```
vllm-main/vllm/v1/engine/
├── core.py                 ← EngineCore / EngineCoreProc
│                             包含：process_input_sockets、process_output_sockets、
│                                    run_busy_loop、_process_input_queue、
│                                    _handle_client_request
├── core_client.py          ← EngineCoreClient（抽象基类）
│                             MPClient（多进程基类，建立 ROUTER/PULL 套接字）
│                             AsyncMPClient（异步版，被 AsyncLLM 使用）
│                             含：add_request_async、_send_input、_send_input_message、
│                                  process_outputs_socket（异步协程）、get_output_async
├── async_llm.py            ← AsyncLLM
│                             含：__init__、add_request、_add_request、generate、
│                                  _run_output_handler
└── output_processor.py     ← OutputProcessor、RequestState、RequestOutputCollector
                              含：add_request、process_outputs
```

> vLLM 中 `v1/` 是新一代调度器与引擎代码，是当前的主路径。

---

## 阅读完后你应该能回答这些问题

- [ ] `AsyncLLM` 和真正跑模型的 `EngineCore` 是同一个 Python 进程吗？为什么？
- [ ] ZeroMQ 的 `REP` 和 `REQ` 必须严格一问一答，那 vLLM 同时收 100 条请求怎么办？为什么换成了 `DEALER/ROUTER`？
- [ ] `zmq.Poller` 和直接用 `socket.recv()` 的本质区别是什么？为什么 vLLM 必须用 Poller？
- [ ] vLLM 的「双工」通信为什么要拆成两套套接字（DEALER/ROUTER 走请求，PUSH/PULL 走结果）？合成一套不行吗？
- [ ] `EngineCoreProc` 内部的 3 个线程通过什么数据结构解耦？为什么不直接调用？
- [ ] 一条 `add_request()` 调用之后，请求数据要经过几次序列化/反序列化才能进到 `Scheduler`？
- [ ] 一个 token 从模型 forward 输出到 `yield out`，中途经过几个队列？
- [ ] `OutputProcessor.request_states` 这个字典扮演什么角色？没有它流式输出还能工作吗？
- [ ] 如果某个请求的客户端突然断连，vLLM 是怎么把这个请求清掉的？

如果都能答上来，恭喜你已经把 vLLM 的引擎模块与流式执行机制吃透了。
