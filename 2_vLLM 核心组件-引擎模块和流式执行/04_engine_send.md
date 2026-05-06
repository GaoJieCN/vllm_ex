# 第 4 章：引擎进程发送数据 —— `process_output_sockets`

## 这一章要讲什么？

上一章我们学习了引擎进程**接收**用户请求的全过程。这一章我们看反方向：

引擎进程内部跑完一次模型 step 后，会把这一步生成的 token 包成 `EngineCoreOutputs` 放到 `output_queue`。本章就要回答：

- 这些结果是**谁、怎么、从哪里**把它们推送回 AsyncLLM 的？
- 引擎为什么用 `PUSH` 而不是 `DEALER`？
- 多个 AsyncLLM 客户端共用同一个引擎时，引擎怎么知道某个结果该发给谁？
- 为什么源码里要搞「buffer 复用」「零拷贝发送」「pending tracker」？这些工程优化解决了什么问题？

> **专有名词速查**：
>
> - **`process_output_sockets`**：`EngineCoreProc` 的方法，作为「输出线程」的入口函数运行。**本章主角**。
> - **`output_queue`**：`EngineCoreProc` 内部的另一个 Python `queue.Queue`，主线程跑完一步把结果塞进去，输出线程把它们 PUSH 出去。
> - **`EngineCoreOutputs`**：表示一次推理 step 输出的 `msgspec.Struct` 对象，里面有一个 `outputs: list[EngineCoreOutput]`，每个元素对应一个请求的本步输出（含新生成的 token、是否结束、log probs、KV transfer 信息等）。
> - **`MsgpackEncoder`**：vLLM 自己封装的基于 `msgspec.msgpack` 的编码器，对应第 3 章的 `MsgpackDecoder`。
> - **零拷贝（zero-copy）发送**：让 ZeroMQ 直接持有 Python 的 buffer 内存（`memoryview` / `bytes`），不做额外拷贝。配合 `track=True` 可以查询消息何时真正被网卡发出，从而安全地复用 buffer。
> - **`MessageTracker`**：ZeroMQ 提供的对象。`socket.send_multipart(..., copy=False, track=True)` 返回一个 tracker，它的 `.done` 属性表示「ZMQ 是否已经把数据真正写出去了」。

---

## 4.1 切入点：在哪里能找到这段代码？

第 1 章和第 3 章我们都看过 `EngineCoreProc.__init__` 启动两个 daemon 线程的代码，输出线程跑的就是 `process_output_sockets`：

```902:911:vllm-main/vllm/v1/engine/core.py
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

参数说明：

| 参数 | 含义 |
|---|---|
| `addresses.outputs` | 一个**字符串列表**，每个元素是一个 ZMQ 地址。**长度 = 当前引擎需要服务的 AsyncLLM 客户端数量**（多副本时 > 1）。 |
| `addresses.coordinator_output` | 数据并行（DP）协调器的输出地址，单实例服务为 `None`，本章先忽略。 |
| `engine_index` | 当前引擎的编号，会被写进每条 outputs 里，告诉前端「这是 N 号引擎产出的」。 |

> **如何快速定位到这段代码？**  
> 上一节中说到 Engine 会用 ZMQ 的方式从客户端中获取输入，那么当 Engine 将请求发送给调度器完成调度以及执行器 Executor 完成执行之后，我们就要将对应的推理结果返回给用户。返回的方式就是我们之前说过的 `PUSH/PULL` 模式，所以为了定位这一模块我们直接在 `vllm/v1/engine/core.py` 中**全局搜索 `PUSH`** 就行——因为我们知道作为推理结果的产生者需要把模型输出推回到客户端。经过搜索，非常轻易地定位到了输出回推的函数 `process_output_sockets`。
>
> 同样可以把断点停在推回输出的函数上。

---

## 4.2 `process_output_sockets` 完整源码

源码位置：`vllm-main/vllm/v1/engine/core.py`，从 1466 行开始。

```1466:1531:vllm-main/vllm/v1/engine/core.py
    def process_output_sockets(
        self, output_paths: list[str], coord_output_path: str | None, engine_index: int
    ):
        """Output socket IO thread."""

        # Msgpack serialization encoding.
        encoder = MsgpackEncoder()
        # Send buffers to reuse.
        reuse_buffers: list[bytearray] = []
        # Keep references to outputs and buffers until zmq is finished
        # with them (outputs may contain tensors/np arrays whose
        # backing buffers were extracted for zero-copy send).
        pending = deque[tuple[zmq.MessageTracker, Any, bytearray]]()

        # We must set linger to ensure the ENGINE_CORE_DEAD
        # message is sent prior to closing the socket.
        with ExitStack() as stack, zmq.Context() as ctx:
            sockets = [
                stack.enter_context(
                    make_zmq_socket(ctx, output_path, zmq.PUSH, linger=4000)
                )
                for output_path in output_paths
            ]
            coord_socket = (
                stack.enter_context(
                    make_zmq_socket(
                        ctx, coord_output_path, zmq.PUSH, bind=False, linger=4000
                    )
                )
                if coord_output_path is not None
                else None
            )
            max_reuse_bufs = len(sockets) + 1

            while True:
                output = self.output_queue.get()
                if output == EngineCoreProc.ENGINE_CORE_DEAD:
                    for socket in sockets:
                        socket.send(output)
                    break
                assert not isinstance(output, bytes)
                client_index, outputs = output
                outputs.engine_index = engine_index

                if client_index == -1:
                    # Don't reuse buffer for coordinator message
                    # which will be very small.
                    assert coord_socket is not None
                    coord_socket.send_multipart(encoder.encode(outputs))
                    continue

                # Reclaim buffers that zmq is finished with.
                while pending and pending[-1][0].done:
                    reuse_buffers.append(pending.pop()[2])

                buffer = reuse_buffers.pop() if reuse_buffers else bytearray()
                buffers = encoder.encode_into(outputs, buffer)
                tracker = sockets[client_index].send_multipart(
                    buffers, copy=False, track=True
                )
                if not tracker.done:
                    ref = outputs if len(buffers) > 1 else None
                    pending.appendleft((tracker, ref, buffer))
                elif len(reuse_buffers) < max_reuse_bufs:
                    # Limit the number of buffers to reuse.
                    reuse_buffers.append(buffer)
```

整体可以拆成 3 个步骤：

```
[Step 1] 创建编码器、buffer 复用池、pending 队列
   ↓
[Step 2] 用 ExitStack 管理一组 PUSH 套接字（每个 output_path 一个）
   ↓
[Step 3] 进入 while 主循环：从 output_queue 取结果 → 编码 → 推送
```

我们逐步详解。

---

## 4.3 Step 1：编码器与 buffer 复用池

```python
encoder = MsgpackEncoder()
reuse_buffers: list[bytearray] = []
pending = deque[tuple[zmq.MessageTracker, Any, bytearray]]()
```

三个对象的作用：

| 对象 | 作用 |
|---|---|
| `encoder` | `MsgpackEncoder` 实例，把 `EngineCoreOutputs` 编码成多帧 bytes。 |
| `reuse_buffers` | 「闲置 buffer 池」。一个 `list[bytearray]`，每次发完消息后 buffer 还给它，下次复用，避免反复申请释放内存。 |
| `pending` | 「在飞 buffer 队列」。一个 `deque`，存放 `(tracker, output_ref, buffer)`：tracker 还没 `.done` 的 buffer 必须留在这里，**不能立即归还也不能被覆盖**。 |

为什么要搞这么复杂的 buffer 管理？因为后面要做**零拷贝发送**：

- 如果你把 `bytearray` 直接交给 `socket.send_multipart(..., copy=False, ...)`，ZeroMQ 不会立即拷贝你的数据，它会先把 `memoryview` 加进发送队列，等网卡空了再真正写出去。这中间的窗口期，**你不能修改这个 buffer**，否则发出去的数据就乱了。
- 所以 vLLM 要用 `pending` 队列追踪「哪些 buffer 还在飞」，等 `tracker.done` 之后才把它放回 `reuse_buffers` 池子里复用。

> **如果不做零拷贝怎么样？**  
> 流式推理一秒钟可能产生几百批次输出，每批 outputs 序列化后可能有几十 KB 到几 MB（含 logprobs、KV transfer 信息等）。如果每次都新建 `bytearray`、发送时再让 ZMQ 拷贝一遍，光这两步内存操作就能吃掉几个百分点的吞吐。零拷贝 + buffer 池能把这部分开销降到几乎为零。

---

## 4.4 Step 2：创建 PUSH 套接字

在前文所述中，ZeroMQ 提供的 `PUSH` 与 `PULL` 模式构成了一种**单向数据流通信机制**，形成一条无响应、单向的消息管道：消息由 `PUSH` 端发出，由 `PULL` 端接收。该模式天然适用于流式数据传输场景，是构建高效异步通信链路的理想底层机制之一。

```python
with ExitStack() as stack, zmq.Context() as ctx:
    sockets = [
        stack.enter_context(
            make_zmq_socket(ctx, output_path, zmq.PUSH, linger=4000)
        )
        for output_path in output_paths
    ]
```

在流式推理场景中，**推理引擎（Engine）作为生产者**，需在模型每生成一个或多个 token 时，立即将其通过 ZMQ 的 `PUSH` 套接字发送出去；而**客户端 `AsyncLLMEngine` 作为消费者**，持续监听对应的 `PULL` 端，实时接收并处理逐步到达的输出分块。

因此，如上代码所示，推理引擎一侧需创建**一条以 `PUSH` 套接字为出口的单向通信管道**，确保生成的 token 流可以高效、有序地推送至下游消费端，实现低延迟、高吞吐的流式输出能力。

可以看到，这里的 `output_path` 是**由外部传入的**——即在 AsyncLLM 初始化引擎进程时通过 `EngineZmqAddresses` 传递（详见后续课程），目的是在 AsyncLLM 与引擎之间建立一条 ZMQ 连接，以便在后续生成输出时，能够成功将数据推送到 AsyncLLM 所在的客户端进程中。

注意几个细节：

1. **每个 `output_path` 对应一个 PUSH 套接字**——一个引擎可以服务多个客户端，所以是个列表。每个列表索引就是「客户端编号」`client_index`。
2. **`linger=4000`**：套接字关闭时最多再等 4000ms 把缓冲区里的消息送出去。这是为了在引擎正常退出时，能把 `ENGINE_CORE_DEAD` 这条「告别消息」送达前端，让前端知道引擎挂了而不是网络卡了。
3. **bind 还是 connect？**  
   `make_zmq_socket` 的 `bind` 参数默认是 `True`——即引擎一侧的 PUSH 套接字**绑定端口**。AsyncLLM 那边的 PULL 套接字也是 bind（见第 6 章），等等？两个都 bind？
   
   不是的，仔细看代码：**业务套接字 `output_paths` 默认 bind=True（在引擎一侧 bind）**，而 **`coord_output_path` 显式 `bind=False`**。这其实是因为 `addresses.outputs` 在不同部署模式下设计不同：单实例时引擎 bind、AsyncLLM connect；多实例时 AsyncLLM bind、引擎 connect。我们用第 1 章那张图（AsyncLLM 一侧 PULL bind）作为主要心智模型即可。这里不展开。

4. **`coord_socket`**：数据并行（DP）协调器的可选输出套接字。本章不展开。

---

## 4.5 Step 3：等待结果产生 + 推送

当用于推送推理结果的套接字创建并打开后，系统进入循环，等待引擎输出就绪。具体而言，当 Engine 完成一个或多个请求的推理后，会将结果写入其内部的 `output_queue`。`process_output_sockets` 函数中的循环正是用于等待该队列中有数据可读。

一旦有输出就绪，`output = self.output_queue.get()` 调用立即返回，随后通过 ZMQ 的 `PUSH` 套接字将结果（通常为新生成的 token）PUSH 出去。该过程分为以下步骤：

```python
while True:
    # 1. 从 Engine 的输出队列中获取结果 output
    output = self.output_queue.get()
    if output == EngineCoreProc.ENGINE_CORE_DEAD:
        for socket in sockets:
            socket.send(output)
        break
    assert not isinstance(output, bytes)
    # 2. 根据 output 中携带的元信息，确定该结果对应的是哪个客户端
    client_index, outputs = output
    outputs.engine_index = engine_index

    if client_index == -1:
        assert coord_socket is not None
        coord_socket.send_multipart(encoder.encode(outputs))
        continue

    # 回收 zmq 已经发完的 buffer
    while pending and pending[-1][0].done:
        reuse_buffers.append(pending.pop()[2])

    buffer = reuse_buffers.pop() if reuse_buffers else bytearray()
    # 3. 对结果进行压缩（编码到给定 buffer）
    buffers = encoder.encode_into(outputs, buffer)
    # 4. 根据 client_index 找到对应套接字，PUSH 推送
    tracker = sockets[client_index].send_multipart(
        buffers, copy=False, track=True
    )
    if not tracker.done:
        ref = outputs if len(buffers) > 1 else None
        pending.appendleft((tracker, ref, buffer))
    elif len(reuse_buffers) < max_reuse_bufs:
        reuse_buffers.append(buffer)
```

我们逐句拆开。

### 4.5.1 取出结果

```python
output = self.output_queue.get()
```

`output_queue.get()` 是**阻塞**调用，没结果时输出线程会睡着，有结果就被唤醒。这点和第 3 章 `poller.poll()` 阻塞等套接字事件是同样的设计哲学——**永远不要忙等**。

`output` 的两种格式：

- **正常情况**：`(client_index, EngineCoreOutputs)`，一个 tuple；
- **特殊情况**：`b"ENGINE_CORE_DEAD"`，告别消息（引擎要关了），这是个 bytes 字面量。

```python
if output == EngineCoreProc.ENGINE_CORE_DEAD:
    for socket in sockets:
        socket.send(output)
    break
```

如果是告别消息，给所有客户端 PUSH 一份让它们感知到，然后退出循环。前端 `AsyncMPClient.process_outputs_socket` 协程收到这条特殊 bytes 会调用 `validate_alive(frames)` 报 `EngineDeadError`（见第 6 章）。

### 4.5.2 拆包

```python
client_index, outputs = output
outputs.engine_index = engine_index
```

- `client_index`：这条结果该发给第几个客户端。如果是 `-1`，是给协调器（DP coordinator）的统计信息，走 `coord_socket`。
- `outputs.engine_index = engine_index`：把当前引擎的编号写进 `outputs`，前端解析时知道是哪个引擎产生的。

> **`client_index` 是哪儿来的？** 当 AsyncLLM 调用 `AsyncMPClient.add_request_async(request)` 时，它会把自己的 `client_index` 设置到 `request.client_index` 上（见第 5 章），然后引擎在 `add_request` 里把 `client_index` 顺延记到对应的 `Request` 对象，最后 step 完成时把它带在 `EngineCoreOutputs.client_index` 上回流。这样**多 AsyncLLM 客户端共用一个引擎**时，结果不会送错。

### 4.5.3 回收 pending 队列里已完成的 buffer

```python
while pending and pending[-1][0].done:
    reuse_buffers.append(pending.pop()[2])
```

`pending` 是个 `deque`：新发出去的 tracker `appendleft` 进队首，最老的在队尾。

每次发新消息前先扫一遍队尾——如果队尾的 tracker 已经 `.done`（ZMQ 真的写完了），就把它对应的 buffer 还给 `reuse_buffers` 池。

> **细节：为什么只扫队尾、不扫整个队列？**  
> 因为 ZeroMQ 是**保序**的——先送进 send 队列的消息一定先被网卡发出去。所以 tracker 的 `.done` 顺序必然是「先发的先 done」，从队尾往前扫一定不会漏。

### 4.5.4 拿一个 buffer，编码

```python
buffer = reuse_buffers.pop() if reuse_buffers else bytearray()
buffers = encoder.encode_into(outputs, buffer)
```

- 优先从 `reuse_buffers` 池子里拿一个旧的 `bytearray`，没有就新建一个。
- `encoder.encode_into(outputs, buffer)`：**就地编码**——把 outputs 序列化结果**写进给定的 buffer**，省掉每次新分配内存。返回 `buffers` 是个 list，正常情况只有 1 个元素（就是 buffer 本身）；如果 outputs 里包含 OOB 张量，会**额外**返回这些张量的 `memoryview`（每个张量一帧）。
- 所以 `buffers` 的形态可能是 `[buffer]`（普通文本生成），也可能是 `[buffer, mv1, mv2, ...]`（多模态/KV transfer）。

### 4.5.5 零拷贝 PUSH

```python
tracker = sockets[client_index].send_multipart(
    buffers, copy=False, track=True
)
```

- `sockets[client_index]`：按 client_index 找到对应的 PUSH 套接字（**这一步实现了"按客户端路由"的能力**）。
- `send_multipart(buffers, ...)`：把 `buffers` 里的所有帧依次 PUSH 出去。前端 PULL 端 `recv_multipart()` 会一次性收到所有这些帧（见第 6 章）。
- `copy=False`：**零拷贝**——ZeroMQ 直接持有 buffer 的 memoryview，不复制。
- `track=True`：返回一个 `MessageTracker`，可以查询 `.done` 知道发完没。

### 4.5.6 处理 tracker

```python
if not tracker.done:
    ref = outputs if len(buffers) > 1 else None
    pending.appendleft((tracker, ref, buffer))
elif len(reuse_buffers) < max_reuse_bufs:
    reuse_buffers.append(buffer)
```

两种情况：

1. **`tracker.done == False`**：消息还没真正发出去，buffer 不能动。把 `(tracker, ref, buffer)` 放进 `pending` 队首，等下次循环开头再回收。
   - 注意 `ref`：如果 `len(buffers) > 1` 说明带了 OOB 张量帧，这些帧的内存是从 outputs 对象的张量里"借"来的 `memoryview`。我们需要把 `outputs` 这个 Python 对象**也保留引用**直到发完，否则 GC 把张量回收了 ZMQ 还在用，会段错误。所以 `ref = outputs`。
   - 没有 OOB 张量时只需保留 buffer 本身，`ref = None`。
2. **`tracker.done == True`**：罕见但可能（小消息、网卡空闲），ZMQ 已经发完。此时直接把 buffer 还回池子（注意有上限 `max_reuse_bufs = len(sockets) + 1`，避免池子无限膨胀）。

---

## 4.6 端到端示意图

把上面所有内容连起来：

```
┌─────────────────────────── EngineCoreProc 进程 ────────────────────────────────┐
│                                                                                 │
│  主线程 (Thread 2)                       输出线程 (Thread 3)                    │
│  ─────────────────                       ──────────────────                    │
│                                                                                 │
│   _process_engine_step()                 process_output_sockets():              │
│     scheduler.schedule()                                                        │
│     executor.execute()        ┌────►  output = output_queue.get()  ◄──┐         │
│     for o in outputs:         │                                       │         │
│       output_queue.put(       │       client_index, outputs = output  │         │
│         (client_index, o))────┘                                       │         │
│                                       回收 pending 中已 done 的 buffer│         │
│                                                                       │         │
│                                       buffer = reuse_buffers.pop() or │         │
│                                                bytearray()            │         │
│                                       buffers = encoder.encode_into(  │         │
│                                                  outputs, buffer)     │         │
│                                                                       │         │
│                                       tracker = sockets[client_index] │         │
│                                                .send_multipart(       │         │
│                                                  buffers,             │         │
│                                                  copy=False,          │         │
│                                                  track=True)          │         │
│                                                                       │         │
│                                       if not tracker.done:            │         │
│                                         pending.appendleft(           │         │
│                                           (tracker, ref, buffer))     │         │
│                                       else:                           │         │
│                                         reuse_buffers.append(buffer)──┘         │
│                                                                                 │
└─────────────────────────────────────────┬───────────────────────────────────────┘
                                          │
                              ZeroMQ：PUSH ──► PULL
                                          │
            ┌─────────────────────────────▼──────────────────────────────┐
            │ AsyncLLM 进程：AsyncMPClient.process_outputs_socket()       │
            │   frames = await output_socket.recv_multipart(copy=False)   │
            │   outputs: EngineCoreOutputs = decoder.decode(frames)       │
            │   outputs_queue.put_nowait(outputs)                         │
            └─────────────────────────────────────────────────────────────┘
```

这条管道的特性：

- **生产端不阻塞**：`send_multipart` 返回 tracker 就完事，发送动作交给 ZMQ I/O 线程；
- **零拷贝**：buffer 直接被 ZMQ 持有，不额外复制内存；
- **buffer 复用**：发完的 buffer 还回池子，避免反复内存分配；
- **按 client 路由**：通过 `sockets[client_index]` 实现「这条结果发给哪个前端」。

---

## 4.7 一个常被问到的问题：为什么不用 DEALER/ROUTER 也走响应？

既然请求方向已经用了 DEALER/ROUTER，响应方向再叠一对来回不就完了吗？为什么要再引入 PUSH/PULL？

原因有 4 个：

1. **响应方向**只需要单向：引擎从不需要"等"前端确认；
2. **响应频率高、消息小**：每个 step 都有，最多几个 token，ROUTER 那一套 identity 帧就是额外开销；
3. **ROUTER 必须知道 identity 才能路由**：每条消息要带上目标 identity，等于把"你是谁"重复传一万次。PUSH 不需要——把 socket 选好就完事；
4. **简单**：PUSH/PULL 是 ZeroMQ 里语义最干净的模式，没有任何状态机，写错的可能性最小。

---

## 4.8 一些观察练习

如果你已经把示例代码 `code/course1/push/` 跑过，再回头看本章源码，应该有这些恍然大悟：

| 示例（第 2 章 push） | 引擎源码（本章） |
|---|---|
| `sender = context.socket(zmq.PUSH)` | `sockets[i] = make_zmq_socket(ctx, ..., zmq.PUSH, linger=4000)` |
| `sender.connect("tcp://localhost:7777")` | `make_zmq_socket(ctx, output_path, ...)` 会按部署模式自动选 bind 或 connect |
| `for token in generate_tokens(): sender.send_string(token)` | `output = self.output_queue.get(); sockets[i].send_multipart(buffers)` |
| 字符串 `"END"` 表示流结束 | `EngineCoreProc.ENGINE_CORE_DEAD` 表示引擎下线 |

工业代码比教学示例多出来的复杂度，全是**性能优化**和**多客户端路由**：

| 示例没有但工业代码有 | 解决了什么问题 |
|---|---|
| `MsgpackEncoder` | 任意复杂对象的高效序列化，比 JSON 快 5 ~ 10 倍 |
| `encode_into(outputs, buffer)` | 就地编码，避免每次新分配 |
| `copy=False, track=True` | 零拷贝发送 + 完成追踪 |
| `pending` + `reuse_buffers` | buffer 池化，进一步降内存分配 |
| `sockets[client_index]` | 多客户端按 ID 精准路由 |
| `linger=4000` | 优雅关机时不丢失最后一批告别消息 |

---

## 4.9 小结 & 给下一章的引子

到这里你应该已经能回答：

> Q：vLLM 的引擎进程是怎么把推理结果推回前端的？
>
> A：分 3 步：
>
> 1. 在 `EngineCoreProc.__init__` 启动一个 daemon 线程跑 `process_output_sockets`；
> 2. 该线程对每个 `output_path` 创建一个 `PUSH` 套接字（按 `client_index` 寻址）；
> 3. 主循环 `output_queue.get` → `encoder.encode_into` → `send_multipart(copy=False, track=True)` → 维护 `pending`/`reuse_buffers` 池子做零拷贝 + buffer 复用。
>
> 用 PUSH 不用 DEALER 是因为响应方向**单向、高频、不需要 identity 路由**。

下一章我们要回答的问题：

> 现在我们知道引擎进程**怎么收**请求、**怎么发**结果了，但反过来——AsyncLLM 那一头是怎么**发出**请求的？API Server 收到一条 HTTP 请求，到 ZeroMQ 套接字 `send_multipart` 出去，中间经过几次包装？

答案见 [`05_asyncllm_send.md`](./05_asyncllm_send.md) ——下一站是 `AsyncLLM.add_request → AsyncMPClient.add_request_async`。
