# 第 2 章：ZeroMQ 通信模式入门

## 这一章要讲什么？

第 1 章我们建立了世界观：vLLM 在线推理由两个进程组成，靠 **ZeroMQ（ZMQ）** 跨进程通信。但 ZeroMQ 不是只有一种用法，它提供了**多种通信模式**（pattern），每种模式适合不同的场景。

这一章我们会用**最小可运行的示例**逐个跑一遍 vLLM 用到的三种模式：

1. **`REQ/REP`（请求-应答）**：一问一答，最简单也最受限。
2. **`DEALER/ROUTER`（异步路由）**：双向、异步、可识别身份，**vLLM 用它走请求方向**。
3. **`PUSH/PULL`（单向推送）**：单向、流式、不需要回应，**vLLM 用它走响应方向**。

> **专有名词速查**：
>
> - **ZeroMQ（ZMQ，Zero Message Queue）**：一个轻量级网络通信库（C 写的，有各种语言的绑定）。它**不需要中间消息代理**（区别于 Kafka、RabbitMQ），而是直接在两个进程之间建立连接传消息，所以叫"Zero"——零代理。
> - **套接字（socket）**：操作系统提供的网络通信端点抽象。ZeroMQ 在普通 TCP/IPC 套接字上加了一层「消息边界」「连接管理」「自动重连」「身份识别」等高级特性，所以 ZMQ 套接字 ≠ 普通 socket，但用法接近。
> - **绑定（bind）/连接（connect）**：ZeroMQ 套接字两端，一端调 `bind()` 监听端口，另一端调 `connect()` 主动连过去。**和谁是逻辑上的"客户端/服务端"无关**——这一点很重要，第 1 章已经提过 vLLM 中 AsyncLLM 是 ROUTER（绑定方），EngineCoreProc 是 DEALER（连接方）。
> - **Identity（身份标识）**：ZeroMQ 中给套接字打的一个字节串标签，用于在多对多场景下区分消息来源/目的地。后面 DEALER/ROUTER 会重点用到。

> ⚠️ 本章所有示例代码已经放在 `code/course1/` 目录下，**强烈建议你边读边把每个例子跑一遍**，对照终端输出来理解每种模式的特点。

---

## 2.1 REQ/REP：最简单的请求-应答

### 2.1.1 一个最小例子

为了让大家更直观地理解 ZeroMQ 的多种通信模式，我们启动一个 server 和一个 client：client 端负责向 server 端发送 `"hello"` 字符串，server 端回复同样的字符串作为响应。

第一个例子采用**请求-响应（REQ/REP）模式**，client 端将以**同步阻塞**的方式等待 server 端的响应回复。

```
┌──────────┐   1) send "Hello"    ┌──────────┐
│  Client  │ ───────────────────► │  Server  │
│  (REQ)   │                      │  (REP)   │
│          │ ◄─────────────────── │          │
└──────────┘   2) recv "Hello"    └──────────┘
```

启动命令（在两个终端中分别启动）：

```bash
python code/course1/req/server.py    # 终端 1
python code/course1/req/client.py    # 终端 2
```

### 2.1.2 服务端代码

```7:35:code/course1/req/server.py
import zmq


def echo_server() -> None:
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind("tcp://*:5555")

    print("回显服务端已启动，等待客户端连接……")

    while True:
        message = socket.recv()
        print(f"收到消息: {message.decode()}")

        socket.send(message)


if __name__ == "__main__":
    try:
        echo_server()
    except KeyboardInterrupt:
        print("\n服务端关闭。")
```

server 将绑定到 5555 端口，监听客户端的连接请求。在接收到客户端连接后，服务端会以**阻塞方式**接收其发送的数据，即当前线程将暂停执行，直至数据到达。

> **`tcp://*:5555` 是什么意思？**  
> 协议是 TCP，`*` 表示监听本机所有网卡的 IP，`5555` 是端口号。如果你只想监听本地（不允许跨机连接），可以写 `tcp://127.0.0.1:5555`。

### 2.1.3 客户端代码

如同以下 client 代码所示，客户端主动连接到本机的 5555 端口，并在连接成功之后发送字符串消息到 server 端。

```7:25:code/course1/req/client.py
import zmq


def echo_client() -> None:
    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.connect("tcp://localhost:5555")

    msg = "Hello, ZeroMQ!"
    print(f"发送消息: {msg}")

    socket.send(msg.encode())
    reply = socket.recv()
    print(f"收到回显: {reply.decode()}")


if __name__ == "__main__":
    echo_client()
```

server 端的输出：

```text
$ python code/course1/req/server.py
回显服务端已启动，等待客户端连接……
收到消息: Hello, ZeroMQ!
```

client 端的输出：

```text
$ python code/course1/req/client.py
发送消息: Hello, ZeroMQ!
收到回显: Hello, ZeroMQ!
```

### 2.1.4 REQ/REP 的"严格一问一答"陷阱

在本例中，`zmq.REP` 与 `zmq.REQ` 是成对使用的典型请求-应答模式：客户端发送请求（REQ），服务端接收请求并返回响应（REP）。

这种模式要求通信双方**严格遵循一问一答的交互流程**——客户端必须先发送请求并等待回复，**不能连续发送两次请求**，否则会引发异常。

我们故意写一个错误版本来演示（`code/course1/req/client_bad.py`）：

```12:30:code/course1/req/client_bad.py
import zmq


def echo_client_bad() -> None:
    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.connect("tcp://localhost:5555")

    msg = "Hello, ZeroMQ!"
    print(f"发送消息: {msg}")

    socket.send(msg.encode())
    socket.send(msg.encode())

    reply = socket.recv()
    print(f"收到回显: {reply.decode()}")


if __name__ == "__main__":
    echo_client_bad()
```

在没有接收服务端响应的时候又发送了一条新消息，导致整个客户端进程的错误崩溃：

```text
$ python code/course1/req/client_bad.py
发送消息: Hello, ZeroMQ!
Traceback (most recent call last):
  File "client_bad.py", line 21, in <module>
    echo_client_bad()
  File "client_bad.py", line 15, in echo_client_bad
    socket.send(msg.encode())
  File "/.../zmq/sugar/socket.py", line 696, in send
    return super().send(data, flags=flags, copy=copy, track=track)
  ...
zmq.error.ZMQError: Operation cannot be accomplished in current state
```

### 2.1.5 为什么 REQ/REP 不适合 vLLM

同样，在服务端 `socket.recv()` 是一个**阻塞调用**，它会使当前线程暂停执行，直到有来自客户端的消息到达。这意味着，在单线程环境下，REP 套接字**只能顺序处理一个请求-响应周期**，必须完整完成一次 `recv → send` 操作后，才能开始处理下一个请求。

尽管多个客户端可以同时连接到该服务端，ZeroMQ 会在传输层缓存它们的请求，但服务端仍以**串行方式**逐个处理这些请求。另外，服务端无法主动向客户端发起连接，因此这种模式不符合我们在 vLLM 中的通信需求。

**Engine 和 AsyncLLM 的通信需要是双工的**：

- Engine 既要向 AsyncLLM 发送推理输出，也要从 AsyncLLM 中获取用户的请求；
- 而且**不能是一问一答的同步模式**——多个请求和响应的出现顺序并不严格要求前后对应（一个 prompt 可能要生成 100 个 token 才结束，期间不能阻塞其他请求）。

REQ/REP 显然做不到。我们需要更强大的模式：DEALER/ROUTER。

---

## 2.2 DEALER/ROUTER：异步双工 + 身份识别

### 2.2.1 为什么需要 DEALER/ROUTER

`REQ/REP` 是 ZeroMQ 提供的一种同步请求-响应通信模式，其核心特征是**严格的交替会话机制**：每个 REQ 客户端发送一个请求后，必须等待对应的 REP 响应，之后才能发起下一次请求；服务端必须处理完一个请求并返回响应后，才能接收下一个请求。

这种**锁步行为**本质上限制了并发能力，无法支持异步通信或多路复用。在大规模分布式系统（如 AI 推理服务）中，客户端数量众多、请求频繁且具有高度并发性。若采用 REQ/REP 模式，将导致以下问题：

1. **吞吐量受限**：单个客户端无法连续发送多个请求，必须等待响应，形成串行瓶颈；
2. **服务端阻塞**：服务端被绑定在同步处理流程中，难以并行处理多个客户端请求；
3. **缺乏路由信息**：REP 套接字自动封装了路由路径，但**不暴露原始客户端身份**，不利于会话追踪与状态管理；
4. **无法双向通信**：服务端不能主动向客户端推送消息。

为解决上述问题，ZeroMQ 提供了更灵活的 **`DEALER/ROUTER` 模式**：

- **`ROUTER` 套接字**能够接收来自多个客户端的消息，并**自动在消息前附加唯一标识符（Identity）**，从而识别消息来源；
- **`DEALER` 套接字**支持**异步双向通信**，允许客户端连续发送请求，无需等待响应。

```
┌──────────┐ ───── send（异步） ────►┌────────────┐
│Client A  │                         │            │
│(DEALER)  │ ◄──── recv（异步） ─────│            │
│identity= │                         │  Server    │
│"A"       │                         │  (ROUTER)  │
└──────────┘                         │            │
                                     │  按 identity│
┌──────────┐ ───── send（异步） ────►│  路由响应  │
│Client B  │                         │            │
│(DEALER)  │ ◄──── recv（异步） ─────│            │
│identity= │                         │            │
│"B"       │                         │            │
└──────────┘                         └────────────┘
```

### 2.2.2 客户端代码

`DEALER` 与 `ROUTER` 模式的结合，能够构建一个**完全异步、高并发、可扩展的通信架构**，特别适用于像 `AsyncLLM` 这类需要客户端批量提交请求、服务端并行处理并按需响应的场景。

为了更好地展示该模式的实际应用，我们实现了一个示例系统：服务端在 `localhost:6666` 端口上通过 `ROUTER` 套接字绑定并监听来自多个客户端的连接请求（完整代码见 `code/course1/deal/server.py`）。

在客户端侧，我们首先为每个客户端设置一个唯一的**身份标识（Identity）**：

```python
socket.setsockopt(zmq.IDENTITY, b"Client-1001")
```

这一标识由 ZeroMQ 内部机制自动附加到所有消息中，使得服务端能够准确识别消息来源，并在后续将响应精确路由回对应的客户端。

随后，客户端通过 `DEALER` 套接字向服务端发送请求。每条请求消息包含三个关键字段：

1. **`msg_id`**：请求的唯一标识符（UUID 或递增 ID），用于追踪请求生命周期。在后续课程中我们将看到，**在 `AsyncLLM` 架构中，当客户端向 `EngineCore` 提交生成任务时，也会携带类似的请求编号 `request_id`，以支持异步回调和状态管理**；
2. **`query`**：实际的输入内容，例如用户提问或提示词（prompt）；
3. **`timestamp`**：时间戳。

构造完请求后，客户端调用 `socket.send_json()` 将消息发送至服务端。由于 `DEALER` 的异步特性，**客户端无需等待响应即可继续发送下一条请求**，从而实现高吞吐、非阻塞的消息提交。

```20:51:code/course1/deal/server.py
def client(client_id: int) -> None:
    context = zmq.Context.instance()
    socket = context.socket(zmq.DEALER)

    identity = f"Client-{client_id}".encode("utf-8")
    socket.setsockopt(zmq.IDENTITY, identity)

    socket.connect("tcp://localhost:6666")
    print(f"[Client {client_id}] 启动，连接到引擎……")

    for i in range(5):
        request = {
            "msg_id": str(uuid.uuid4()),
            "query": f"请求 {i} 来自 {client_id}",
            "timestamp": time.time(),
        }
        socket.send_json(request)
        print(f"[Client {client_id}] 发送请求: {request['msg_id']}")

        time.sleep(0.1)

    for _ in range(5):
        try:
            response = socket.recv_json(flags=zmq.NOBLOCK)
            print(f"[Client {client_id}] 收到响应: {response}")
        except zmq.Again:
            time.sleep(0.1)
            continue

    socket.close()
```

### 2.2.3 服务端代码

服务端的 `ROUTER` 套接字在接收到消息时，会**自动在消息前附加发送方的标识**，形成**多段式（multipart）消息结构**：

```
原始消息（DEALER 发出）：[ payload ]

ROUTER 收到后形态：     [ identity, payload ]
                          │         │
                          │         └── 消息体
                          └── 谁发的（DEALER 端的 IDENTITY）
```

以下的 `engine` 程序即为服务端实现。它在 `localhost:6666` 端口上创建并绑定一个监听套接字，使用 ZeroMQ 的 `ROUTER` 模式接收来自多个客户端的连接与请求。当套接字成功绑定后，服务端进入主事件循环，持续监听并接收客户端消息。由于 `ROUTER` 套接字的特性，所有收到的消息均为多段式（multipart）消息，其结构通常包含两个主要部分：

1. **客户端标识（Identity）**：由客户端在初始化时设置，用于唯一标识其身份；
2. **实际消息内容（Message payload）**：即客户端发送的 JSON 数据或其他格式的有效载荷。

服务端从接收到的 multipart 消息中提取出核心数据部分（即 `message`），然后将其交由模拟推理函数 `process_inference` 进行处理——该函数模拟了实际的模型推理任务。当输入的请求数据处理完成后，服务端再构造响应消息体，并通过 `frontend.send_multipart()` 将结果回传给原始客户端。

```54:96:code/course1/deal/server.py
def engine() -> None:
    context = zmq.Context.instance()
    frontend = context.socket(zmq.ROUTER)
    frontend.bind("tcp://*:6666")

    print("推理引擎启动，监听端口 6666……")

    def process_inference(data: dict) -> dict:
        """模拟一次同步推理任务，加上人为延迟。"""
        time.sleep(0.5)
        return {
            "status": "success",
            "result": f"推理完成: {data['query']}",
            "processed_at": time.time(),
        }

    try:
        while True:
            multipart = frontend.recv_multipart()
            if not multipart:
                continue

            identity = multipart[0]
            message = multipart[-1]
            request = zmq.utils.jsonapi.loads(message)

            print(f"引擎收到来自 {identity.decode()} 的请求: {request['msg_id']}")

            result = process_inference(request)

            response = {
                "msg_id": request["msg_id"],
                "reply": result,
                "from_engine": "Engine-0",
            }
            frontend.send_multipart([identity, zmq.utils.jsonapi.dumps(response)])

    except KeyboardInterrupt:
        print("\n引擎关闭。")
    finally:
        frontend.close()
```

> **关键点**：发送响应时，**第一帧必须是 `identity`**！否则 ROUTER 不知道把响应发回给哪个客户端。这是 DEALER/ROUTER 的"路由"语义。

### 2.2.4 C/S 通信演示（多线程内启动）

我们将客户端与服务端分别运行在独立的进程中，以模拟真实分布式环境下的通信场景。在客户端进程中，我们创建了三个独立线程，每个线程代表一个并发客户端，分别调用 `client(client_id)` 函数向服务端发送请求并区分彼此。这三个线程并行运行，模拟多个用户同时发起请求的高并发场景。

与此同时，在服务端进程中，我们启动一个独立的服务线程，其目标函数为 `engine()`，负责监听 6666 端口，接收来自各客户端的消息，并进行处理与响应。

```99:117:code/course1/deal/server.py
if __name__ == "__main__":
    engine_thread = threading.Thread(target=engine, daemon=True)
    engine_thread.start()

    time.sleep(1)

    client_threads = []
    for i in range(3):
        t = threading.Thread(target=client, args=(i,), daemon=True)
        t.start()
        client_threads.append(t)

    try:
        for t in client_threads:
            t.join()
        time.sleep(2)
    except KeyboardInterrupt:
        print("\n主程序退出。")
```

以下为执行的结果（节选）：

```text
$ python code/course1/deal/server.py
推理引擎启动，监听端口 6666……
[Client 0] 启动，连接到引擎……
[Client 1] 启动，连接到引擎……
[Client 0] 发送请求: ef882aee-a43c-4f65-a9ad-d6335ec5f77c
引擎收到来自 Client-0 的请求: ef882aee-a43c-4f65-a9ad-d6335ec5f77c
[Client 1] 发送请求: c4d4ef36-7374-4a89-b7db-afd5ccef0283
[Client 2] 启动，连接到引擎……
[Client 2] 发送请求: ae2af078-5712-46f8-928d-4dc8f46647d2
[Client 0] 发送请求: dc173735-b76b-47e1-a35c-da938bef951f
...
[Client 0] 收到响应: {'msg_id': 'ef882aee-...', 'reply': {...}, 'from_engine': 'Engine-0'}
[Client 0] 收到响应: {'msg_id': 'dc173735-...', 'reply': {...}, 'from_engine': 'Engine-0'}
[Client 1] 收到响应: {'msg_id': 'c4d4ef36-...', 'reply': {...}, 'from_engine': 'Engine-0'}
```

观察输出有几个关键现象：

- **客户端连发请求时不等响应**：3 个客户端在 1 秒内把 15 条请求都扔给了 server，没有任何阻塞；
- **响应按完成顺序回流**：服务端处理完一个发一个，**顺序不一定与发送顺序一致**；
- **响应被精确路由回对应客户端**：Client 0 只收到自己发的请求的响应，不会收到 Client 1 的——这就是 ROUTER 按 identity 路由的能力。

### 2.2.5 增加 zmq.Poller 实现非阻塞等待（vLLM 当中也是重点使用的）

现在我们有一个基于 `DEALER/ROUTER` 的基本通信架构，但当前的 `engine()` 函数虽然能够处理来自不同客户端的请求，但其**单线程阻塞式接收**（`recv_multipart()` 会一直等待）仍存在性能瓶颈：服务端线程除了等待消息之外什么都做不了。

我们通过引入 **`zmq.Poller`** 来实现一个**非阻塞、事件驱动**的多套接字监听机制。它是 ZeroMQ 提供的核心 I/O 多路复用机制，用于实现高效、非阻塞的事件驱动通信。它允许应用程序**在一个线程中同时监控多个套接字（socket）的状态变化**，例如是否有消息到达（可读）或是否可以发送数据（可写），而无需为每个连接创建独立的线程。

简单理解，就是**将套接字是否就绪的监控从用户态转移到了内核态**；当内核发现其监控的某个套接字上有事件发生时，再将控制权转移回用户态的代码。

> **示意图**：
>
> ```
> 用户态                    内核态
>   │                          │
>   │ poller.poll(timeout=1s)  │
>   │ ───────────────────────► │
>   │                          │  挂起线程，调用 epoll/kqueue/poll
>   │                          │  监控多个 socket 的可读/可写事件
>   │                          │  ……
>   │                          │  ◄── 套接字 A 来数据啦！
>   │ ◄────────────────────────│
>   │ socks = {sockA: POLLIN}  │
>   │ 处理 sockA.recv_multipart│
>   ▼                          ▼
> ```

完整代码见 `code/course1/deal/server_poller.py`，关键改动只有 3 行：

```python
poller = zmq.Poller()
poller.register(frontend, zmq.POLLIN)  # 监听是否有消息可读
...
socks = dict(poller.poll(timeout=1000))   # 阻塞最多 1000ms

# 检查 frontend 是否有来自客户端的消息
if frontend in socks and socks[frontend] == zmq.POLLIN:
    multipart = frontend.recv_multipart()
    identity = multipart[0]
    message = multipart[-1]
    request = zmq.utils.jsonapi.loads(message)
```

`poller.poll` 返回时一般是存在以下两种情况：

1. 在指定的超时时间（1000ms）内，**没有任何被监听的套接字就绪**，此时返回空结果，程序可继续轮询或执行其他任务；
2. **有一个或多个套接字变为就绪状态**（例如可读），表明有来自客户端的消息到达，此时应对其执行非阻塞读取。

与传统的阻塞式 `recv()` 不同，`zmq.Poller` 通过封装操作系统底层的高性能事件通知机制（如 Linux 的 `epoll`、macOS 的 `kqueue` 或跨平台的 `poll`），在指定超时时间内监听多个套接字的就绪状态。当任意一个套接字准备好进行 I/O 操作时，`zmq.Poller` 会立即返回该套接字及其事件类型，使程序能够及时处理消息，**避免不必要的等待**。

> **为什么 vLLM 必须用 Poller？**  
> 我们在第 1 章看到，引擎进程内的 `process_input_sockets` 线程要同时监听**多个**输入套接字（`addresses.inputs`，可能存在多个 API Server 客户端，还可能加上一个数据并行协调器套接字）。如果不用 Poller，要么开多个线程各自阻塞 `recv`，要么在主线程死循环里轮询每个套接字——前者浪费资源，后者占满 CPU。用 Poller 一行代码就解决了。

---

## 2.3 PUSH/PULL：单向流式管道

### 2.3.1 模式语义

**`PUSH/PULL` 模式**是 ZeroMQ 所提供的**单向数据流通信模式**，构成一个**无回复、单向的消息管道**。

```
┌────────┐  msg1   ┌────────┐
│  PUSH  │────────►│  PULL  │
│  端    │  msg2   │  端    │
│        │────────►│        │
│        │  msg3   │        │
│        │────────►│        │
└────────┘         └────────┘
```

**消息从 PUSH 端发送，由 PULL 端接收**。该模式是实现流式数据传输的理想底层通信机制之一。

特点：
- **单向**：PULL 端永远不能主动给 PUSH 端发消息。
- **无应答**：PUSH 端发出消息后立即返回，**不需要等接收方确认**。
- **多端负载均衡（公平派发）**：如果一个 PUSH 端连了多个 PULL 端，消息会**轮流**发给它们；如果多个 PUSH 端发给一个 PULL 端，PULL 端会**公平接收**。
- **可靠传输**：消息的传递可靠性与到达顺序由 ZeroMQ 保障。

在**流式推理场景**中，生产端 Engine 需要连续生成输出，模型每推理出一个 token 就可以通过 PUSH 端发送一次，消费端 AsyncLLM 则持续监听并接收新的数据分块。由于生产端无需等待或获取消费端的响应，且消息的传递可靠性与到达顺序由 ZeroMQ 保障，因此该模式非常适合在模型推理过程中，将逐个生成的 token 实时推送给消费端。

### 2.3.2 PUSH 端代码

详见 `code/course1/push/client.py`：

```16:35:code/course1/push/client.py
def generate_tokens():
    """模拟模型逐 token 生成。"""
    for token in ["Hello", " world", ",", " how", " are", " you", "?"]:
        yield token
        time.sleep(0.1)


def main() -> None:
    context = zmq.Context()
    sender = context.socket(zmq.PUSH)
    sender.connect("tcp://localhost:7777")

    print("PUSH: 开始推送 token……")

    for token in generate_tokens():
        sender.send_string(token)
        print(f"PUSH: 已推送 token = {token!r}")

    sender.send_string("END")
    print("PUSH: 全部 token 已推送，发送结束标志。")
```

我们使用上述代码模拟了 `PUSH/PULL` 的通信过程：生产者端将获取到的 token **逐个推送**，在整段推理结果输出完成后**发送结束标志**。

### 2.3.3 PULL 端代码

详见 `code/course1/push/server.py`：

```15:32:code/course1/push/server.py
def main() -> None:
    context = zmq.Context()
    receiver = context.socket(zmq.PULL)
    receiver.bind("tcp://*:7777")

    print("PULL: 等待 token 到达……")

    while True:
        token = receiver.recv_string()
        if token == "END":
            print("PULL: 收到结束标志，退出。")
            break
        print(f"PULL: 收到 token = {token!r}")

    receiver.close()
    context.term()
```

启动顺序：

```bash
# 终端 1（先启动 PULL 端等着）
python code/course1/push/server.py
# PULL: 等待 token 到达……

# 终端 2（再启动 PUSH 端开始推）
python code/course1/push/client.py
# PUSH: 开始推送 token……
# PUSH: 已推送 token = 'Hello'
# PUSH: 已推送 token = ' world'
# ...
```

PULL 端的输出：

```text
PULL: 收到 token = 'Hello'
PULL: 收到 token = ' world'
PULL: 收到 token = ','
PULL: 收到 token = ' how'
PULL: 收到 token = ' are'
PULL: 收到 token = ' you'
PULL: 收到 token = '?'
PULL: 收到结束标志，退出。
```

这一流程**与 vLLM 中的流式输出机制基本一致**——`EngineCoreProc` 跑一步模型生成一批 token 就 PUSH 出去，`AsyncLLM` 那边的 PULL 端立刻收到、立刻解码、立刻 yield 给客户端。我们将在第 4 章和第 6 章中进一步分析。

---

## 2.4 三种模式横向对比

| 维度 | REQ/REP | DEALER/ROUTER | PUSH/PULL |
|---|---|---|---|
| **方向** | 双向 | 双向 | 单向 |
| **同步/异步** | 同步（必须一问一答） | 异步（可以连发不等响应） | 异步（推送后立即返回） |
| **消息序号** | 严格交替 | 任意顺序 | 任意顺序 |
| **是否带身份** | 否 | 是（ROUTER 自动附加 identity） | 否 |
| **多对一可识别来源** | 否 | 是 | 否 |
| **典型用途** | 简单 RPC | 异步消息总线、负载均衡的请求转发 | 流式数据推送、生产者-消费者管道 |
| **vLLM 是否使用** | ❌ | ✅ 请求方向 | ✅ 响应方向 |

---

## 2.5 vLLM 的选型逻辑（先剧透一下）

下面用一张图把 vLLM 的双工通信选型完整画出来，第 3 ~ 6 章我们会展开讲每一条线：

```
                    AsyncLLM 进程               EngineCoreProc 进程
                    ─────────────                ──────────────────

                  ┌───────────┐                ┌───────────────┐
   请求方向       │  ROUTER   │ ◄──────────── │    DEALER     │
   （转发用户的    │   (bind)  │                │  (connect)    │
    add_request） │           │                │ identity=     │
                  │           │                │  engine_idx   │
                  └───────────┘                └───────────────┘

                  ┌───────────┐                ┌───────────────┐
   响应方向       │   PULL    │ ◄──────────── │     PUSH      │
   （流式推送      │   (bind)  │                │   (connect)   │
    每步 token）  │           │                │               │
                  └───────────┘                └───────────────┘
```

注意几个细节：

1. **请求方向用 DEALER/ROUTER**：因为要**双向通信**（引擎要在初始连接时给 AsyncLLM 发一个握手消息）、**异步并发**（同一时刻可能有几十个请求），还要**身份识别**（一个 AsyncLLM 可能管多个引擎进程，要按 `engine_idx` 路由）。
2. **响应方向用 PUSH/PULL**：因为只**单向**推 token，频率高、消息小、不需要确认。如果用 DEALER/ROUTER 也可以，但会带额外的 identity 帧开销。
3. **AsyncLLM 是 ROUTER（绑定方），EngineCoreProc 是 DEALER（连接方）**：跟我们直觉相反。这样设计的好处是：**引擎进程可以独立启动、退出、重启**，AsyncLLM 不需要重新建连接，ROUTER 会自动接受新进来的 DEALER 连接。这跟工业界"工人主动连工头"的模式（Worker pull pattern）一致。
4. **PUSH 在引擎侧、PULL 在 AsyncLLM 侧**：同样的，PUSH 是 connect，PULL 是 bind，AsyncLLM 一直监听等数据。

---

## 2.6 小结

到这里你应该已经能回答：

> Q：ZeroMQ 的三种通信模式各自的核心特征是什么？vLLM 为什么这样选？
>
> A：
> - **REQ/REP**：同步一问一答，简单但锁步。**vLLM 不用**，因为需要并发和双工。
> - **DEALER/ROUTER**：异步、双工、可识别身份。**vLLM 用它走请求方向**，承载所有 `add_request / abort / utility_call` 等业务消息。
> - **PUSH/PULL**：单向、流式、轻量。**vLLM 用它走响应方向**，把生成的 token 流式推回前端。
> - **`zmq.Poller`** 是把所有套接字「就绪与否」的监控交给内核，单线程就能高效服务多个套接字，vLLM 的 `process_input_sockets` 必用。

下一章我们要回答的问题：

> 既然我们已经知道 vLLM 用 `DEALER/ROUTER + Poller` 走请求方向，那这套机制具体是在哪段代码里实现的？引擎进程是怎么把一条 ZeroMQ 收到的 bytes 一步步变成 `Scheduler.add_request(req)` 的入参的？

答案见 [`03_engine_recv.md`](./03_engine_recv.md) ——我们直接进 `vllm/v1/engine/core.py` 看 `process_input_sockets` 的源码。
