# 第 8 章：总结、调试方法与常见问题

## 这一章要讲什么？

到第 7 章为止，本章的主线内容已经全部讲完。这一章是**复习页 + 工程手册**：

- 一张完整全景图把 1 ~ 7 章串起来；
- 一份"按角色查表"的源码地图，方便随时回查；
- 一份调试手册，告诉你怎么 attach 进程、放断点、跟踪一条请求；
- 一份常见问题解答，帮你识别并避开线上服务的典型坑。

---

## 8.1 一页纸全景图（必看）

```
┌─── 进程 A：API Server / AsyncLLM ─────────────────────────────────────────────────┐
│                                                                                    │
│  HTTP 请求                                                                          │
│   POST /v1/chat/completions                                                         │
│         │                                                                           │
│         ▼                                                                           │
│  AsyncLLM.generate(prompt, params, request_id)                                      │
│   q = await self.add_request(...)                                                   │
│      ├─ InputProcessor.process_inputs(...) 把 prompt 变成 EngineCoreRequest          │
│      ├─ queue = RequestOutputCollector(...)        ← 私有信箱                       │
│      ├─ output_processor.add_request(req, queue)   ← 注册 req_id → queue            │
│      └─ engine_core.add_request_async(req)                                          │
│              ├─ request.client_index = self.client_index                            │
│              └─ input_socket.send_multipart([engine_id, ADD, *encode(req)])         │
│                  ├─ 第 1 帧：engine identity（ROUTER 路由用）                        │
│                  ├─ 第 2 帧：RequestType.ADD = b'\x00'                              │
│                  └─ 第 3 帧+：msgpack 编码的 EngineCoreRequest                      │
│   while not finished:                                                               │
│      out = q.get_nowait() or await q.get()        ◄── 由协程 B 塞 token             │
│      yield out                                                                      │
│                                                                                     │
│  协程 A：AsyncMPClient.process_outputs_socket                                       │
│   while True:                                                                       │
│     frames = await output_socket.recv_multipart(copy=False)                         │
│     outputs = decoder.decode(frames)                                                │
│     outputs_queue.put_nowait(outputs)                ──┐                           │
│                                                        │                           │
│  协程 B：AsyncLLM._run_output_handler.output_handler   │                           │
│   while True:                                          ▼                           │
│     outputs = await engine_core.get_output_async()                                  │
│     for chunk in outputs.outputs.chunked(N):                                        │
│       output_processor.process_outputs(chunk)                                       │
│         for o in chunk:                                                             │
│           req_state = request_states[o.request_id]                                  │
│           text_delta = req_state.detokenizer.update(o.new_token_ids)                │
│           ro = req_state.make_request_output(...)                                   │
│           req_state.queue.put(ro)            ◄──── 私有信箱 q（被 generate 等待）   │
│                                                                                     │
└─────────────────────────────────────────────────────────────────────────────────────┘
                          │                                          ▲
                          │ ROUTER ────────► DEALER                  │
                          │                                          │
                          │           ZeroMQ                         │
                          │                                          │
                          │           PULL ◄────────── PUSH          │
                          │                                          │
                          ▼                                          │
┌─── 进程 B：EngineCoreProc ───────────────────────────────────────────────────────────┐
│                                                                                      │
│  Thread 1：process_input_sockets （DEALER × N + Poller）                              │
│    for input_addr in input_addresses:                                                │
│       sock = make_zmq_socket(ctx, input_addr, zmq.DEALER, identity=engine_id)        │
│       sock.send(ready_payload)              ← 让 ROUTER 记住路由                     │
│       poller.register(sock, zmq.POLLIN)                                              │
│    while True:                                                                       │
│      for sock, _ in poller.poll():                                                   │
│        type_frame, *data_frames = sock.recv_multipart(copy=False)                    │
│        request_type = EngineCoreRequestType(bytes(type_frame.buffer))                │
│        if request_type == ADD:                                                       │
│          req = add_request_decoder.decode(data_frames)                               │
│        else:                                                                         │
│          req = generic_decoder.decode(data_frames)                                   │
│        input_queue.put_nowait((request_type, req))  ──┐                              │
│                                                        ▼                             │
│  Thread 2：主线程 run_busy_loop                                                       │
│    while not shutdown:                                                               │
│      _process_input_queue():                                                         │
│        req = input_queue.get(block=True)                                             │
│        _handle_client_request(*req):                                                 │
│          if ADD:    self.add_request(req, wave)        ── 加进 Scheduler             │
│          if ABORT:  self.abort_requests(req)                                         │
│          if UTIL:   _invoke_utility_method(...)                                      │
│      _process_engine_step():                                                         │
│        outputs, exec = self.step_fn()    ── Scheduler.schedule + Executor.execute    │
│        for o in outputs.items():                                                     │
│          output_queue.put_nowait((client_index, o))  ──┐                             │
│                                                         ▼                            │
│  Thread 3：process_output_sockets（PUSH × N）                                          │
│    sockets = [make_zmq_socket(ctx, p, zmq.PUSH, linger=4000) for p in output_paths]   │
│    while True:                                                                       │
│      output = output_queue.get()                                                     │
│      if output == ENGINE_CORE_DEAD:                                                  │
│        for s in sockets: s.send(output); break                                       │
│      client_index, outputs = output                                                  │
│      回收 pending 中已 done 的 buffer                                                │
│      buffer = reuse_buffers.pop() or bytearray()                                     │
│      buffers = encoder.encode_into(outputs, buffer)                                  │
│      tracker = sockets[client_index].send_multipart(                                 │
│                buffers, copy=False, track=True)                                      │
│      if not tracker.done:                                                            │
│        pending.appendleft((tracker, ref, buffer))                                    │
│      else:                                                                           │
│        reuse_buffers.append(buffer)                                                  │
│                                                                                      │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

把这张图打印出来贴在墙上，看代码时随时对照。

---

## 8.2 源码地图（按角色速查）

| 角色 | 文件 | 关键方法 / 字段 | 章节 |
|---|---|---|---|
| **ZMQ 工厂** | `vllm/utils/network_utils.py` | `make_zmq_socket(ctx, addr, type, ...)` | 各章 |
| **AsyncLLM 主类** | `vllm/v1/engine/async_llm.py` | `__init__` / `add_request` / `_add_request` / `generate` / `_run_output_handler` / `abort` | 5、6、7 |
| **Engine 客户端** | `vllm/v1/engine/core_client.py` | `EngineCoreClient`（基类）、`MPClient.__init__`（建 ROUTER + PULL）、`AsyncMPClient.add_request_async` / `_send_input` / `_send_input_message` / `process_outputs_socket` / `get_output_async` | 5、6 |
| **Engine 进程** | `vllm/v1/engine/core.py` | `EngineCore`（业务逻辑）、`EngineCoreProc.__init__`（启动 3 线程）、`process_input_sockets` / `process_output_sockets` / `run_busy_loop` / `_process_input_queue` / `_handle_client_request` | 1、3、4 |
| **输出处理器** | `vllm/v1/engine/output_processor.py` | `OutputProcessor.add_request` / `process_outputs`、`RequestState`、`RequestOutputCollector` | 5、6 |
| **请求/响应类型** | `vllm/v1/engine/__init__.py` | `EngineCoreRequest` / `EngineCoreOutput(s)` / `EngineCoreRequestType` / `FinishReason` | 全章 |
| **序列化** | `vllm/v1/serial_utils.py` | `MsgpackEncoder` / `MsgpackDecoder` | 3、4、5、6 |
| **HTTP 入口** | `vllm/entrypoints/openai/api_server.py`, `vllm/entrypoints/openai/serving_chat.py` 等 | OpenAI 兼容路由实现，调 `async_llm.generate(...)` | 7 |

---

## 8.3 调试方法手册

### 8.3.1 启动一个调试用服务

参考 `code/course1/server.sh`：

```bash
bash code/course1/server.sh
# 默认监听 127.0.0.1:13311，使用 GPU 0 跑 Qwen/Qwen3-1.7B
```

或者你可以这样手工启动：

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-1.7B \
    --port 13311 --tensor-parallel-size 1 \
    --max-model-len 4096 --dtype bfloat16
```

### 8.3.2 找对要 attach 的进程

vLLM 启动后会有**至少两个 Python 进程**：

| 进程类型 | 怎么找到 | 你想跟哪段代码就 attach 它 |
|---|---|---|
| **API Server / AsyncLLM 进程** | 监听 HTTP 端口的进程，**不**占显存。`ps -ef \| grep "vllm.*api_server"` | 第 5、6、7 章的代码（`async_llm.py` / `core_client.py` / `output_processor.py`） |
| **EngineCoreProc 进程** | **占显存**的那个。`nvidia-smi` 输出里看 `GPU Memory Usage` 列对应的 PID | 第 3、4 章的代码（`core.py`） |

**注意**：vLLM 在启动时会写一个 `vllm.pid` 文件，里面是**主进程**（API Server）的 PID，**不是引擎进程**。要调试引擎进程必须看 `nvidia-smi`。

`nvidia-smi` 输出示例：

```
+----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A         1857996      C   ...test_fss/anaconda3/bin/python3      23830MiB |
+-----------------------------------------------------------------------------------------+
```

这里要 attach 的进程就是 **`1857996`**。

### 8.3.3 VS Code attach 配置

把下面内容放到 `.vscode/launch.json`：

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Python: Attach by PID",
            "type": "debugpy",
            "request": "attach",
            "processId": "${command:pickProcess}",
            "justMyCode": false,
            "subProcess": true
        }
    ]
}
```

字段说明：
- **`processId: "${command:pickProcess}"`**：让 VS Code 弹出进程选择列表，你手动选；也可以写死 `"processId": 1857996`；
- **`justMyCode: false`**：允许跳进 vLLM / PyTorch / msgspec 等第三方库，否则你只能在自己的代码里下断点；
- **`subProcess: true`**：如果目标进程会 fork 子进程（Worker 进程组），也会一起 attach。

### 8.3.4 请求触发：用 curl 打一个

attach 完成后，在另一个终端发请求：

```bash
curl -s --noproxy '*' http://127.0.0.1:13311/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-1.7B",
    "messages": [{"role": "user", "content": "用20字介绍vLLM"}],
    "max_tokens": 30,
    "temperature": 0.6
  }' | jq -r '.choices[0].message.content'
```

如果想测试**流式输出**（第 7 章重点），加上 `"stream": true`：

```bash
curl -N --noproxy '*' http://127.0.0.1:13311/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-1.7B",
    "messages": [{"role": "user", "content": "用50字介绍vLLM"}],
    "max_tokens": 80,
    "stream": true
  }'
```

`-N` 是 `--no-buffer`，让 curl 立即把每行 SSE 推到终端，肉眼能看到打字机效果。

### 8.3.5 推荐断点位置

#### 跟一条请求"进引擎"的过程：

attach **API Server 进程**：

| # | 文件 : 行号附近 | 关注什么 |
|---|---|---|
| 1 | `async_llm.py` `add_request` 中 `queue = RequestOutputCollector(...)` | 看 queue 创建，记下 `request_id` |
| 2 | `output_processor.py` `add_request` 中 `self.request_states[request_id] = req_state` | 看 queue 注册到 dict |
| 3 | `core_client.py` `_send_input_message` 中 `self.input_socket.send_multipart(msg, ...)` | 看 ZMQ 真正发出 |

attach **EngineCoreProc 进程**：

| # | 文件 : 行号附近 | 关注什么 |
|---|---|---|
| 4 | `core.py` `process_input_sockets` 中 `self.input_queue.put_nowait((request_type, request))` | 看 ZMQ 收到 + 反序列化完毕 |
| 5 | `core.py` `_handle_client_request` 中 `self.add_request(req, request_wave)` | 看请求被加进 Scheduler |

#### 跟一条 token 出来"流回客户端"的过程：

attach **EngineCoreProc 进程**：

| # | 文件 : 行号附近 | 关注什么 |
|---|---|---|
| 6 | `core.py` `process_output_sockets` 中 `tracker = sockets[client_index].send_multipart(buffers, ...)` | 看 PUSH 推出一批 outputs |

attach **API Server 进程**：

| # | 文件 : 行号附近 | 关注什么 |
|---|---|---|
| 7 | `core_client.py` `process_outputs_socket` 中 `outputs_queue.put_nowait(outputs)` | 看 PULL 收到一批 |
| 8 | `async_llm.py` `_run_output_handler` 中 `outputs = await engine_core.get_output_async()` | 看协程 B 取出 |
| 9 | `output_processor.py` `process_outputs` 中 `req_state.queue.put(request_output)` | 看一条 RequestOutput 塞进私有队列 |
| 10 | `async_llm.py` `generate` 中 `yield out` | 看每条 output 被 yield 给 SSE |

按这个顺序看一遍，整个流程就在你脑子里活起来了。

### 8.3.6 一个常见的"看不到断点"故障

很多人 attach 完 EngineCoreProc 后，往 `process_input_sockets` 里下断点，发了 curl，结果**断点不触发**。这通常是因为：

1. **Attach 错了进程**——你 attach 的是 API Server，不是 GPU 进程；
2. **Attach 慢了**——curl 已经发完、请求已经处理完，你才 attach 上；
3. **`justMyCode: true`** 没关，调试器跳过了第三方 vLLM 包；
4. **Worker 子进程**也要被 attach（开了 TP > 1 时），需要 `subProcess: true`。

逐项排查即可。

---

## 8.4 常见问题解答

### Q1：为什么 vLLM 不直接用 `multiprocessing.Queue` 跨进程通信？

A：见第 1 章 1.3 节，简言之有 4 个原因——跨机不可用、点对点扩展性差、性能差、不天然支持事件就绪通知。

### Q2：DEALER/ROUTER 哪边是"客户端"？

A：取决于你怎么定义"客户端"：
- **业务上**：AsyncLLM 是客户端（提交任务），Engine 是服务端（执行任务）；
- **ZMQ 物理上**：Engine（DEALER）主动 connect，AsyncLLM（ROUTER）bind。

记住「**业务 ≠ 物理**」就不会混了。设计成 ROUTER 在 AsyncLLM 一侧、DEALER 在 Engine 一侧的好处是**引擎进程可以独立启停而前端不需要重连**。

### Q3：为什么响应方向不复用 DEALER/ROUTER，而要再起一对 PUSH/PULL？

A：见第 4 章 4.7 节——响应**单向、高频、消息小**，PUSH/PULL 没有 identity 帧开销，吞吐更高也更简单。

### Q4：`process_output_sockets` 里那一堆 `pending`、`reuse_buffers`、`tracker` 是干嘛的？

A：见第 4 章 4.3 / 4.5 节——为了**零拷贝 + buffer 池化**，避免反复内存分配。是工程性能优化，不影响功能正确性。读源码时可以暂时忽略，知道它在做"buffer 复用"就行。

### Q5：流式输出能不能保证客户端收到的 token 顺序和模型生成的顺序一致？

A：能。两个保证：
1. **ZMQ PUSH/PULL 在同一对套接字内是保序的**——先 send 的先到 recv；
2. **`process_outputs` 是单协程串行处理**——同一个 request_id 的 token 一定是按顺序 put 进队列的。

所以最终 yield 出去的顺序和引擎生成顺序一致。

### Q6：客户端断了，引擎是怎么知道的？

A：见第 7 章 7.5 节——客户端断 → FastAPI cancel → `generate()` 接到 `CancelledError` → `await self.abort(request_id)` → 沿 ROUTER 套接字反向给引擎发 `EngineCoreRequestType.ABORT` → 引擎 `process_input_sockets` 收到放 `aborts_queue`+`input_queue` → 主线程 `_handle_client_request` → `abort_requests` → Scheduler 释放 KV cache。

**没有这条路**就会出现"客户端走了引擎还在白白生成 token、KV cache 占着不放"的资源泄漏。

### Q7：多个 API Server 进程能共用一个引擎吗？

A：可以。这就是为什么源码里到处都有 `client_index`：

- 每个 API Server 进程用不同的 `client_index` 初始化自己的 `AsyncMPClient`；
- AsyncMPClient 把 `client_index` 写进每个 `EngineCoreRequest`；
- 引擎处理完后把 `client_index` 带在 outputs 上回流；
- 第 4 章 `process_output_sockets` 用 `sockets[client_index].send_multipart(...)` 精准路由回对应的 API Server。

这样一个引擎可以服务多个前端副本，前端用 nginx 负载均衡，扩展灵活。

### Q8：为什么有时候我 yield 一个 RequestOutput，里面包含的 token 数量不止一个？

A：见第 5 章 5.2.3 节 `RequestOutputCollector.put` 的合并逻辑，以及第 7 章 7.7 节的"背压自动"段。当客户端消费速度跟不上生产速度时，多条 output 会被合并成一条 `RequestOutput`，这是正常的弹性行为。

### Q9：vLLM 的 `LLMEngine`（同步离线版）和 `AsyncLLM` 共享多少代码？

A：很多。
- 模型加载、调度器、Executor、Worker 这些**完全共享**；
- ZMQ + 三线程那套架构是 `AsyncLLM` 独有的（因为 `LLMEngine` 跑在同一进程内，不需要跨进程通信）；
- `OutputProcessor` **共享**——但 LLMEngine 不传 queue，结果以 list 返回（见第 6 章 6.6.2 节）。

读源码时碰到 `if req_state.queue is not None` 这种分支就知道是兼容两种模式的代码。

### Q10：调度器是怎么决定下一步跑哪个请求的？

A：本章不讲，**留给后续课程**。本章只把"引擎收到请求、跑完一步、推回结果"这一层串通。

---

## 8.5 总结

vLLM 引擎模块和流式执行的精髓可以浓缩成 4 个工程决策：

1. **进程拆分**：API Server 和 GPU 引擎分两个进程，HTTP 高并发不影响 GPU 吞吐；
2. **双工套接字**：请求方向用 DEALER/ROUTER（异步、双工、可识别身份），响应方向用 PUSH/PULL（单向、高频、轻量）；
3. **三线程协作**：引擎进程内部 input thread / busy loop / output thread 三线程通过 `queue.Queue` 解耦，主线程专心跑 GPU、I/O 线程独立异步；
4. **私有队列 + 异步生成器**：每请求一条 `RequestOutputCollector`，`generate()` 协程用 `q.get_nowait() or await q.get()` 即时 `yield`，实现真正的流式打字机效果。

这 4 个决策环环相扣，删掉任何一个，要么吞吐崩盘、要么延迟暴涨、要么扩展性丢失。这就是"工业级推理框架"和"教学级 demo"的本质区别。

---

## 8.6 后续学习路径

读完本章你已经把"vLLM 引擎模块"这层吃透了。接下来继续：

- **第 1 章已讲过的**：`Worker.load_model` 之后的模型在 GPU 上是怎么准备好的（详见 `load_model/` 目录的 6 个章节）；
- **下一章预告**：**调度器（Scheduler）是怎么决定每一步的 batch 的**——`continuous batching`、prefill / decode 分离、prefix cache 命中率优化等都是它的工作；
- **再下一章**：`Executor` + `Worker` 跨进程怎么协作，`MultiprocExecutor` / `RayExecutor` 实现差异；
- **更深入**：vLLM 的 KV cache 管理（PagedAttention）、采样策略（top_p/top_k/min_p）、推测解码（Speculative Decoding）等。

每一章都会延续本章的风格——**只看主路径，不放过细节，每一行代码都要让本科生能看懂**。
