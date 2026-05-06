# 第 3 章：引擎进程接收数据 —— `process_input_sockets`

## 这一章要讲什么？

第 1 章我们建立了世界观：vLLM 在线推理由两个进程组成，靠 ZeroMQ 通信。第 2 章我们了解了 ZeroMQ 的三种通信模式，知道 vLLM **请求方向用 DEALER/ROUTER + Poller**。

这一章我们就直接钻进引擎进程（`EngineCoreProc`）的源码，看它**接收来自 AsyncLLM 的请求**这件事到底是怎么干的。具体地，我们要回答：

- 引擎进程内部的「输入线程」是怎么启动的？
- 它创建了什么样的套接字？为什么是 DEALER 而不是 ROUTER？
- 怎么用 `zmq.Poller` 同时监听多个套接字？
- 一条 ZeroMQ 消息是怎么从 bytes 一步步反序列化成 `EngineCoreRequest` 对象的？
- 反序列化后的请求又是怎么交给主线程执行的？

> **专有名词速查**：
>
> - **`EngineCoreProc`**：vLLM 在线服务中跑模型的「引擎进程」类。继承自 `EngineCore`，加了一层 ZeroMQ 通信外壳。本章主角。
> - **`process_input_sockets`**：`EngineCoreProc` 的方法，作为「输入线程」的入口函数运行。**就是本章的主角函数**。
> - **`input_queue`**：`EngineCoreProc` 内部的一个 Python `queue.Queue`，「输入线程」把反序列化后的请求放进去，「主线程」从里面取出来交给调度器。是输入线程和主线程之间的解耦缓冲。
> - **`MsgpackDecoder`**：vLLM 自己封装的基于 `msgspec.msgpack` 的解码器。把 ZeroMQ 收到的 bytes 帧反序列化成 Python 对象（如 `EngineCoreRequest`）。
> - **`EngineCoreRequest`**：表示一次推理请求的 `msgspec.Struct` 对象，包含 `request_id`、`prompt_token_ids`、`sampling_params` 等字段。
> - **`EngineCoreRequestType`**：一个枚举，表示请求类型（`ADD` 新增请求、`ABORT` 中止请求、`UTILITY` 工具调用、`WAKEUP`、`EXECUTOR_FAILED` 等）。客户端会在消息第一帧中带上这个类型，让引擎知道该如何处理后续帧。

---

## 3.1 入口：在 `EngineCoreProc.__init__` 里被启动的输入线程

让我们先回顾一下第 1 章 1.5 节看过的那段代码——`EngineCoreProc.__init__` 在初始化时启动了两个 daemon 线程：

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

我们这一章关注 `input_thread`。它接收 4 个参数：

| 参数 | 含义 |
|---|---|
| `addresses.inputs` | 一个**字符串列表**，每个元素是一个 ZMQ 地址（如 `"tcp://127.0.0.1:5701"`）。**长度等于此引擎要服务的 AsyncLLM 实例数量**。一般在线服务只有 1 个 API Server，所以列表长度为 1；多副本部署时会更多。 |
| `addresses.coordinator_input` | 数据并行（DP）协调器的输入地址，单实例服务为 `None`，本章为简化起见**先忽略**。 |
| `identity` | 当前引擎进程的身份标识，是 `engine_index` 的 2 字节小端编码。例如 `engine_index=0` 时 `identity = b'\x00\x00'`。 |
| `ready_event` | 一个 `threading.Event`，输入线程完成所有套接字的握手与注册之后会调用 `ready_event.set()` 通知主线程「我准备好了」。 |

输入线程的入口函数是 `EngineCoreProc.process_input_sockets`，下面我们直接精读它的源码。

---

## 3.2 `process_input_sockets` 完整源码

源码位置：`vllm-main/vllm/v1/engine/core.py`，从 1372 行开始。

```1372:1464:vllm-main/vllm/v1/engine/core.py
    def process_input_sockets(
        self,
        input_addresses: list[str],
        coord_input_address: str | None,
        identity: bytes,
        ready_event: threading.Event,
    ):
        """Input socket IO thread."""

        # Msgpack serialization decoding with optional tensor IPC receiver.
        add_request_decoder = MsgpackDecoder(
            EngineCoreRequest, oob_tensor_provider=self.tensor_ipc_receiver
        )
        generic_decoder = MsgpackDecoder(oob_tensor_provider=self.tensor_ipc_receiver)

        with ExitStack() as stack, zmq.Context() as ctx:
            input_sockets = [
                stack.enter_context(
                    make_zmq_socket(
                        ctx, input_address, zmq.DEALER, identity=identity, bind=False
                    )
                )
                for input_address in input_addresses
            ]
            if coord_input_address is None:
                coord_socket = None
            else:
                coord_socket = stack.enter_context(
                    make_zmq_socket(
                        ctx,
                        coord_input_address,
                        zmq.XSUB,
                        identity=identity,
                        bind=False,
                    )
                )
                # Send subscription message to coordinator.
                coord_socket.send(b"\x01")

            # Register sockets with poller.
            poller = zmq.Poller()
            ready_response = EngineCoreReadyResponse(
                max_model_len=self.vllm_config.model_config.max_model_len,
                num_gpu_blocks=self.vllm_config.cache_config.num_gpu_blocks or 0,
                dp_stats_address=self.frontend_stats_publish_address,
            )
            ready_payload = msgspec.msgpack.encode(ready_response)
            for input_socket in input_sockets:
                # Send initial message to each input socket - this is required
                # before the front-end ROUTER socket can send input messages
                # back to us.
                input_socket.send(ready_payload)
                poller.register(input_socket, zmq.POLLIN)

            if coord_socket is not None:
                # Wait for ready message from coordinator.
                assert coord_socket.recv() == b"READY"
                poller.register(coord_socket, zmq.POLLIN)

            ready_event.set()
            del ready_event
            while True:
                for input_socket, _ in poller.poll():
                    # (RequestType, RequestData)
                    type_frame, *data_frames = input_socket.recv_multipart(copy=False)
                    # NOTE(yongji): ignore READY message sent by DP coordinator
                    # that is used to notify newly started engines
                    if type_frame.buffer == b"READY":
                        assert input_socket == coord_socket
                        continue
                    request_type = EngineCoreRequestType(bytes(type_frame.buffer))

                    # Deserialize the request data.
                    request: Any
                    if request_type == EngineCoreRequestType.ADD:
                        req: EngineCoreRequest = add_request_decoder.decode(data_frames)
                        try:
                            request = self.preprocess_add_request(req)
                        except Exception:
                            self._handle_request_preproc_error(req)
                            continue
                    else:
                        request = generic_decoder.decode(data_frames)

                        if request_type == EngineCoreRequestType.ABORT:
                            # Aborts are added to *both* queues, allows us to eagerly
                            # process aborts while also ensuring ordering in the input
                            # queue to avoid leaking requests. This is ok because
                            # aborting in the scheduler is idempotent.
                            self.aborts_queue.put_nowait(request)

                    # Push to input queue for core busy loop.
                    self.input_queue.put_nowait((request_type, request))
```

代码很长，但我们可以把它拆成 5 个清晰的步骤：

```
[Step 1] 准备 msgpack 解码器
   ↓
[Step 2] 用 ExitStack + zmq.Context 创建若干 DEALER 套接字（每个 input_address 一个）
   ↓
[Step 3] 给每个 DEALER 发一个初始 ready 消息（建立路由），并注册到 zmq.Poller
   ↓
[Step 4] 通知主线程「我准备好了」（ready_event.set）
   ↓
[Step 5] 进入 while 主循环：poll → recv_multipart → 解码 → 入队
```

我们逐步详解。

---

## 3.3 Step 1：准备 msgpack 解码器

```python
add_request_decoder = MsgpackDecoder(
    EngineCoreRequest, oob_tensor_provider=self.tensor_ipc_receiver
)
generic_decoder = MsgpackDecoder(oob_tensor_provider=self.tensor_ipc_receiver)
```

vLLM 自己封装的 `MsgpackDecoder` 基于 `msgspec.msgpack`，干两件事：

1. 把 ZeroMQ 收到的 bytes 帧解码回 Python 对象。
2. 如果原始消息里有「带外（out-of-band, OOB）张量」（多模态场景下常见，比如 PIL 图片或 GPU 张量），通过 `tensor_ipc_receiver` 从共享内存里把张量数据取回来重新组装。

为什么要分两个 decoder？

- `add_request_decoder` 知道目标类型是 `EngineCoreRequest`，可以做**类型化解码**——读到的字典字段会被严格校验并填进 `EngineCoreRequest` 的属性里。
- `generic_decoder` 不知道目标类型（因为像 `ABORT` 是一个字符串列表，`UTILITY` 是一个 `(client_idx, call_id, method_name, args)` 元组，不能用同一个 schema），所以解码出原生 Python 对象（dict / list / tuple），让后续代码自己解析。

> **专有名词速查**：
>
> - **`msgspec`**：一个非常快的 Python 序列化库，类似 `msgpack` 但带类型校验。`msgspec.Struct` 类似 `pydantic.BaseModel`，但序列化吞吐高 5 ~ 10 倍。
> - **OOB（out-of-band）张量**：把大张量数据放到共享内存（torch shared memory）里，只在 msgpack 消息里传一个引用 ID。这样可以避免几 MB 的图片张量在 ZeroMQ 上来回拷贝。

---

## 3.4 Step 2：创建 DEALER 套接字

```python
with ExitStack() as stack, zmq.Context() as ctx:
    input_sockets = [
        stack.enter_context(
            make_zmq_socket(
                ctx, input_address, zmq.DEALER, identity=identity, bind=False
            )
        )
        for input_address in input_addresses
    ]
```

正如前文所述，**vLLM 把引擎端作为 DEALER（"客户端"角色），把 AsyncLLM 前端作为 ROUTER（"服务端"角色）**。

| 角色概念 | DEALER | ROUTER |
|---|---|---|
| 业务上是？ | 引擎进程 | AsyncLLM 前端 |
| ZMQ bind/connect？ | `bind=False`（connect 过去） | `bind=True`（绑定端口） |
| 启动顺序 | 后启动（先有 ROUTER 等着） | 先启动 |

`DEALER` 和 `ROUTER` 是成对使用的，**哪一方为客户端或服务端取决于逻辑角色，而非物理连接方向**。

`make_zmq_socket` 是 vLLM 自己封装的工厂函数（在 `vllm/utils/network_utils.py` 中），会处理一些额外配置（缓冲区大小、超时、TCP keepalive 等）。

注意几个细节：

1. **每个 `input_address` 对应一个 DEALER 套接字**。一个引擎可能要服务多个 AsyncLLM 实例，所以是一个列表。
2. **所有 DEALER 共享同一个 identity**——就是这个引擎的 `engine_index` 编码。这样 ROUTER 那边就知道：「哦，是 0 号引擎过来连接了。」后续给这个引擎发消息时，ROUTER 会自动用这个 identity 寻址。
3. **用 `ExitStack` 管理所有套接字的生命周期**——线程退出时（无论正常还是异常）所有套接字都会被自动 `close()`。

> **小技巧**：`ExitStack` 是 Python 标准库 `contextlib` 提供的「上下文管理器栈」。当你需要在循环里创建多个 `with` 资源、又不想嵌套很深时，它能优雅地把所有资源都登记到栈上，退出时自动反向释放。

---

## 3.5 Step 3：发送初始消息 + 注册到 Poller

```python
poller = zmq.Poller()
ready_response = EngineCoreReadyResponse(
    max_model_len=self.vllm_config.model_config.max_model_len,
    num_gpu_blocks=self.vllm_config.cache_config.num_gpu_blocks or 0,
    dp_stats_address=self.frontend_stats_publish_address,
)
ready_payload = msgspec.msgpack.encode(ready_response)
for input_socket in input_sockets:
    # Send initial message to each input socket - this is required
    # before the front-end ROUTER socket can send input messages
    # back to us.
    input_socket.send(ready_payload)
    poller.register(input_socket, zmq.POLLIN)
```

这里有两件关键事情：

### 3.5.1 为什么要先 `send` 一条消息？

随后的这个 `input_socket.send(ready_payload)` 很关键，向 ROUTER 发送一条**初始消息**，让 ROUTER **记住这个 DEALER 的 Identity**，从而建立路由路径。这样，ROUTER 就知道了：

> 「哦，有一个叫 identity（即 `b'\x00\x00'`）的 worker 上线了。」

之后，AsyncLLM 就可以**随时**通过写入 `[identity, '', msg]` 的格式把消息「推」回来。

> **底层细节**：ZeroMQ 的 `ROUTER` 套接字内部维护一张 `identity → connection` 的映射表。这张表只有在 DEALER **主动发过至少一次消息**之后才会被填充。所以 vLLM 必须让引擎一启动就先「报到」一次。
>
> 早期版本的 vLLM 这里发的是空字节 `b''`，作用纯粹是建立路由；现在版本里顺手把 `EngineCoreReadyResponse`（包含 `max_model_len`、`num_gpu_blocks` 等关键信息）一起发回去，让前端 AsyncLLM 在握手阶段就知道这个引擎的能力。这个信息在 `core_client.py` 中的 `_apply_ready_response` 被解码使用——前端会把 `max_model_len` 同步到自己的配置里、把 `num_gpu_blocks` 累加到 `cache_config.num_gpu_blocks`，所以 AsyncLLM 一开始**并不知道** GPU 上有多少 KV cache 块，是引擎启动后通过这条消息告诉它的。

### 3.5.2 注册到 zmq.Poller

正如前文所述，我们通过引入 `zmq.Poller` 实现一个**非阻塞、事件驱动**的多套接字监听机制。它是 ZeroMQ 提供的核心 I/O 多路复用机制，用于高效地监控多个套接字的状态变化（如是否有消息到达可读，或是否可以发送数据可写），使应用程序能够在单个线程中同时管理多个 socket，**而无需为每个连接创建独立线程**。

```python
poller.register(input_socket, zmq.POLLIN)
```

`zmq.POLLIN` 表示我们关心「**可读**」事件——也就是「有消息到达」。

注册完所有套接字后，引擎就可以在主循环里调用 `poller.poll()`，让内核帮它"盯着"这些套接字，**有事再叫醒它**。

---

## 3.6 Step 4：通知主线程"我准备好了"

```python
ready_event.set()
del ready_event
```

主线程（`EngineCoreProc.__init__`）在启动输入线程后会等这个 event 被 set：

```913:919:vllm-main/vllm/v1/engine/core.py
            # Don't complete handshake until DP coordinator ready message is
            # received.
            while not ready_event.wait(timeout=10):
                if not input_thread.is_alive():
                    raise RuntimeError("Input socket thread died during startup")
                assert addresses.coordinator_input is not None
                logger.info("Waiting for READY message from DP Coordinator...")
```

所以输入线程的 Step 1 ~ Step 3 必须**全部成功完成**（ZMQ 连接成功 + ready 消息发出 + Poller 注册完成），主线程才会继续往下走（继续完成模型加载、KV cache 分配等）。

`del ready_event` 是个小细节——把局部变量删掉，让 `threading.Event` 对象只剩主线程的引用，便于 GC。

---

## 3.7 Step 5：主循环 —— poll → recv → 解码 → 入队

这是 `process_input_sockets` 真正干活的部分：

```python
while True:
    for input_socket, _ in poller.poll():
        # (RequestType, RequestData)
        type_frame, *data_frames = input_socket.recv_multipart(copy=False)
        ...
        request_type = EngineCoreRequestType(bytes(type_frame.buffer))

        # Deserialize the request data.
        request: Any
        if request_type == EngineCoreRequestType.ADD:
            req: EngineCoreRequest = add_request_decoder.decode(data_frames)
            try:
                request = self.preprocess_add_request(req)
            except Exception:
                self._handle_request_preproc_error(req)
                continue
        else:
            request = generic_decoder.decode(data_frames)
            if request_type == EngineCoreRequestType.ABORT:
                self.aborts_queue.put_nowait(request)

        # Push to input queue for core busy loop.
        self.input_queue.put_nowait((request_type, request))
```

随后，如果 AsyncLLM 把消息推送过来，当 poller（即这里的 EngineCore）返回时，说明系统检测到了某个套接字有可读事件。此时，应打开对应的输入套接字，即 `input_socket`，并开始接收数据。接收到的数据被存储在 `data_frames` 中；由于传输前对请求数据进行了**编码压缩**以降低带宽占用，因此需要调用 `decoder.decode` 对其进行解码。解码完成后，将完整的请求放入输入队列 `input_queue` 中。

我们逐句拆开。

### 3.7.1 `poller.poll()` 阻塞等待事件

```python
for input_socket, _ in poller.poll():
```

`poller.poll()` 不带参数时**默认无限阻塞**，直到至少一个注册过的套接字有事件（这里就是 `POLLIN`，即有消息可读）。

返回值是一个 `(socket, events)` 列表。例如：

```python
[
    (input_sockets[0], zmq.POLLIN),
    (input_sockets[1], zmq.POLLIN),
]
```

如果同一时刻多个套接字都就绪，`for` 循环会逐个处理。

> **为什么不传 timeout？**  
> 因为这是个**专门做 I/O 的 daemon 线程**，没事就该睡着，有事再醒。不像第 2 章 `server_poller.py` 那样要做后台轮询，所以无限阻塞没问题。

### 3.7.2 `recv_multipart(copy=False)` 收取多段消息

```python
type_frame, *data_frames = input_socket.recv_multipart(copy=False)
```

回顾一下第 2 章 2.2.3 节学到的：DEALER 发出去的多段消息会被 ROUTER 自动添加 identity 帧；反过来，**ROUTER 发给 DEALER 的消息**会**自动剥掉 identity 帧**（DEALER 不需要知道是从哪个 ROUTER 发来的，因为 DEALER 只连一个 ROUTER）。

所以 DEALER 这边收到的消息结构很干净：

```
[ type_frame, data_frame_1, data_frame_2, ... data_frame_n ]
       ↑           ↑
       │           │
       │           └── 实际的消息体（msgpack 编码，可能多帧）
       └── 1 字节的请求类型标识（如 b'\x00' = ADD, b'\x01' = ABORT）
```

`copy=False` 是性能优化：默认 `copy=True` 会把每帧 bytes **复制**一份返回（`bytes` 对象）；`copy=False` 则返回 `zmq.Frame` 对象，可以直接读取它的 `.buffer`（一个 `memoryview`），**避免内存拷贝**。这对大消息（比如包含多模态张量）很重要。

### 3.7.3 解析请求类型

```python
request_type = EngineCoreRequestType(bytes(type_frame.buffer))
```

`EngineCoreRequestType` 是一个继承自 `bytes` 的枚举。把第一帧的 buffer 转成 bytes 然后构造枚举对象，就得到了请求类型：

```python
class EngineCoreRequestType(enum.Enum):
    ADD = b'\x00'
    ABORT = b'\x01'
    UTILITY = b'\x03'
    EXECUTOR_FAILED = b'\x04'
    WAKEUP = b'\x05'
    ...
```

### 3.7.4 反序列化请求体

```python
if request_type == EngineCoreRequestType.ADD:
    req: EngineCoreRequest = add_request_decoder.decode(data_frames)
    try:
        request = self.preprocess_add_request(req)
    except Exception:
        self._handle_request_preproc_error(req)
        continue
else:
    request = generic_decoder.decode(data_frames)
```

- **`ADD`**：用类型化的 `add_request_decoder` 解码出 `EngineCoreRequest` 对象。然后调用 `preprocess_add_request` 做一些预处理（比如把请求注册到 hash table、初始化 block hasher 等）。如果预处理失败（比如非法的 prompt），调用 `_handle_request_preproc_error` 给客户端回错，**不入队**。
- **`ABORT`**：generic decoder 解码成 `list[str]`（要中止的 request_id 列表）。
- **`UTILITY`**：generic decoder 解码成 `(client_idx, call_id, method_name, args)` 元组。
- **`WAKEUP`/`EXECUTOR_FAILED`**：通常是空消息，generic decoder 返回 `None`。

特别注意 `ABORT` 的处理：

```python
if request_type == EngineCoreRequestType.ABORT:
    self.aborts_queue.put_nowait(request)
```

中止请求会**同时放入两个队列**——`aborts_queue` 和 `input_queue`。`aborts_queue` 让主线程能在 idle 等待时**第一时间感知到中止**；`input_queue` 则保证中止操作和其他请求的**严格顺序**。这是个微妙但重要的工程细节。

### 3.7.5 入队

```python
self.input_queue.put_nowait((request_type, request))
```

最后一行简单粗暴：把 `(请求类型, 请求对象)` 放进 `input_queue`，输入线程的责任就完成了。

`input_queue` 是 Python 标准库的 `queue.Queue`（**线程安全**），主线程会在 `_process_input_queue` 里 `get` 出来。这样就完成了**输入线程 → 主线程**的解耦。

---

## 3.8 主线程那一头：`_process_input_queue`

为了完整看清整个链路，我们顺便看看主线程是怎么处理 `input_queue` 的：

```1174:1203:vllm-main/vllm/v1/engine/core.py
    def _process_input_queue(self):
        """Exits when an engine step needs to be performed."""

        waited = False
        while not self.has_work() and self.is_running():
            # Notify callbacks waiting for engine to become idle.
            self._notify_idle_state_callbacks()
            if self.input_queue.empty():
                # Drain aborts queue; all aborts are also processed via input_queue.
                with self.aborts_queue.mutex:
                    self.aborts_queue.queue.clear()
                if logger.isEnabledFor(DEBUG):
                    logger.debug("EngineCore waiting for work.")
                    waited = True
            block = self.process_input_queue_block
            try:
                req = self.input_queue.get(block=block)
                self._handle_client_request(*req)
            except queue.Empty:
                break
            if not block:
                break

        if waited:
            logger.debug("EngineCore loop active.")

        # Handle any more client requests.
        while not self.input_queue.empty():
            req = self.input_queue.get_nowait()
            self._handle_client_request(*req)
```

主线程以同步的方式从 Engine 的输入队列 `input_queue` 中获取新的请求，并随后用 `_handle_client_request` 进一步把该请求做进一步的调度。`_handle_client_request` 函数里就是按 `request_type` 分发到 `add_request` / `abort_requests` / 调用 utility 等具体动作上：

```1266:1299:vllm-main/vllm/v1/engine/core.py
    def _handle_client_request(
        self, request_type: EngineCoreRequestType, request: Any
    ) -> None:
        """Dispatch request from client."""

        if request_type == EngineCoreRequestType.WAKEUP:
            return
        elif request_type == EngineCoreRequestType.ADD:
            req, request_wave = request
            if self._reject_add_in_shutdown(req):
                return
            self.add_request(req, request_wave)
        elif request_type == EngineCoreRequestType.ABORT:
            self.abort_requests(request)
        elif request_type == EngineCoreRequestType.UTILITY:
            client_idx, call_id, method_name, args = request
            if self._reject_utility_in_shutdown(client_idx, call_id, method_name):
                return
            output = UtilityOutput(call_id)
            # Lazily look-up utility method so that failure will be handled/returned.
            get_result = lambda: (
                (method := getattr(self, method_name))
                and method(*self._convert_msgspec_args(method, args))
            )
            enqueue_output = lambda out: self.output_queue.put_nowait(
                (client_idx, EngineCoreOutputs(utility_output=out))
            )
            self._invoke_utility_method(method_name, get_result, output, enqueue_output)
        elif request_type == EngineCoreRequestType.EXECUTOR_FAILED:
            raise RuntimeError("Executor failed.")
```

注意 `add_request` 一行——这就是真正把请求挂到 `Scheduler` 上、让它进入下次 step 调度的地方。后续课程会专门讲调度器的内部逻辑。

---

## 3.9 一张图回顾输入路径

把上面所有内容画成一张图：

```
        AsyncLLM 进程                                EngineCoreProc 进程
        ───────────────                              ────────────────────

  ┌─────────────────────┐                       ┌─────────────────────────────┐
  │ AsyncMPClient       │                       │ Thread 1: process_input_sockets│
  │  input_socket       │                       │                              │
  │  (ROUTER, bind)     │  ◄────────────────►   │   DEALER × N (connect)       │
  │                     │                       │   ↓                          │
  │                     │  send_multipart(      │  poller.poll()               │
  │                     │    [engine_id,        │   ↓ 有事件                   │
  │                     │     RequestType,      │  recv_multipart(copy=False)  │
  │                     │     msgpack frames])  │   ↓                          │
  │                     │                       │  decoder.decode(data_frames) │
  │                     │                       │   ↓                          │
  │                     │                       │  input_queue.put_nowait(     │
  │                     │                       │    (request_type, request))  │
  └─────────────────────┘                       └────────────┬─────────────────┘
                                                              │
                                                              ▼
                                                 ┌─────────────────────────────┐
                                                 │ Thread 2 (主线程): busy_loop │
                                                 │   _process_input_queue():   │
                                                 │     while ...:              │
                                                 │       req = input_queue.get │
                                                 │       _handle_client_       │
                                                 │         request(req_type, r)│
                                                 │           ↓                 │
                                                 │       add_request /         │
                                                 │       abort_requests /      │
                                                 │       utility_call          │
                                                 │   _process_engine_step():   │
                                                 │     scheduler.schedule()    │
                                                 │     executor.execute()      │
                                                 │     output_queue.put(...)   │
                                                 └─────────────────────────────┘
```

---

## 3.10 调试小贴士：在 process_input_sockets 上打断点

我们仍采用第一节课的方法将 Python 进程 attach，然后点击 VS Code 中的 `Debug → Run with Debug` 按钮启动执行。当成功 attach 后，在终端使用 `curl` 向 vLLM 服务发起请求，断点便会停在相应的位置。

但是调试的时候要 **attach 到 EngineCoreProc 进程**，最简单的方法就是查看 `nvidia-smi` 中占用显存的进程（一般就是引擎进程），而不是 `vllm.pid` 中输出的 PID。或者直接 attach 到 EngineCoreProc 进程进行调试。

随后在终端上发送一个请求，vLLM 调试就会落在断点上，**注意下方标红的地方要改成你本地服务的 IP 和端口**：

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

`nvidia-smi` 输出示例（找占用显存的 PID）：

```
+----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A         1857996      C   ...test_fss/anaconda3/bin/python3      23830MiB |
+-----------------------------------------------------------------------------------------+
```

在这里我们要抓取的进程就是 `1857996`。VS Code 的 `launch.json` 配置示例：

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
- `processId`: 让 VS Code 弹出进程列表，你手动选 PID（也可以写死 PID，例如 `"processId": 12345`）
- `justMyCode`: 想跳进第三方库就关掉
- `subProcess`: 如果目标会 fork 子进程也一起调试

我们主要关注两个线程的断点：

- **线程 1**：以异步非阻塞的方式从客户端 `AsyncLLM` 中获取新的请求（即本章主角 `process_input_sockets`，断点放在 `input_queue.put_nowait` 这一行）。
- **线程 2**：以同步的方式从 Engine 的输入队列 `input_queue` 中获取新的请求，并在随后用 `_handle_client_request` 进一步放入该请求并做进一步的调度（断点放在 `_process_input_queue` 中 `req = self.input_queue.get(block=block)` 这一行）。

线程 1 和线程 2 两者的工作协作都**围绕着 `input_queue` 展开**——一个写、一个读，靠队列解耦。

---

## 3.11 小结 & 给下一章的引子

到这里你应该已经能回答：

> Q：vLLM 的引擎进程是怎么接收来自 AsyncLLM 的请求的？
>
> A：分 5 步：
>
> 1. 在 `EngineCoreProc.__init__` 中启动一个 daemon 线程，跑 `process_input_sockets`；
> 2. 该线程对每个 `input_address` 创建一个 `DEALER` 套接字（connect 到 AsyncLLM 的 ROUTER），并设置 `identity` 为 engine 编号；
> 3. 给每个 DEALER 发一个初始 ready 消息，注册到 `zmq.Poller`，让 ROUTER 那边记住路由；
> 4. 通知主线程「准备就绪」，然后进入主循环；
> 5. 循环里 `poller.poll()` → `recv_multipart` → `decoder.decode` → 把 `(类型, 请求)` 入 `input_queue`。
>
> 主线程那一头在 `_process_input_queue` / `_handle_client_request` 里把这些请求分发到调度器。

下一章我们要回答的问题：

> 既然请求方向已经看完了，那**响应方向**呢？引擎进程跑完一步 GPU 推理产生了一批新的 token，它是怎么把这些 token 通过 ZeroMQ 推回前端的？

答案见 [`04_engine_send.md`](./04_engine_send.md) ——下一站是 `process_output_sockets`，这次我们看 **PUSH** 套接字怎么实现高效的零拷贝流式推送。
