# 01 四层架构全景：Engine → Executor → Worker → Runner

> **本文目标**：读完后你能画出 vLLM 从接收请求到 GPU 执行前向推理的完整组件层次图，能说清每一层的核心职责、关键源码位置，以及 vLLM 为什么要这样分层设计。

---

## 目录

1. [先看全貌：一张图理解四层架构](#1-先看全貌一张图理解四层架构)
2. [第一层：Engine（引擎）——系统的大脑](#2-第一层engine引擎系统的大脑)
3. [第二层：Executor（执行器）——大脑的双手](#3-第二层executor执行器大脑的双手)
4. [第三层：Worker（工作者）——每张 GPU 的管家](#4-第三层worker工作者每张-gpu-的管家)
5. [第四层：Runner（运行器）——真正跑模型的操作台](#5-第四层runner运行器真正跑模型的操作台)
6. [一条请求的完整流转路径](#6-一条请求的完整流转路径)
7. [为什么要分这么多层？](#7-为什么要分这么多层)
8. [如果想扩展 vLLM，该改哪一层？](#8-如果想扩展-vllm该改哪一层)
9. [练习：给 Worker 添加一个自定义监控接口](#9-练习给-worker-添加一个自定义监控接口)
10. [本章 Q&A 自测](#10-本章-qa-自测)

---

## 1. 先看全貌：一张图理解四层架构

在深入每一层之前，我们先用一张图建立整体印象。当你执行 `vllm serve Qwen/Qwen3-1.7B` 启动推理服务时，vLLM 内部的组件是这样组织的：

```
用户请求（HTTP / Python API）
              │
              ▼
  ┌─────────────────────────┐
  │      Engine（引擎）       │ ← 系统的"大脑"
  │                          │    接收请求、分词、调度、返回结果
  │  ┌────────────────────┐  │
  │  │ AsyncLLM / LLMEngine│  │    用户入口（在线/离线）
  │  └────────┬───────────┘  │
  │           │               │
  │  ┌────────▼───────────┐  │
  │  │ EngineCoreClient    │  │    跨进程通信客户端
  │  └────────┬───────────┘  │
  │           │               │
  │  ┌────────▼───────────┐  │
  │  │    EngineCore       │  │    引擎核心：调度主循环
  │  │  (Scheduler 在这里)  │  │
  │  └────────┬───────────┘  │
  └───────────┼──────────────┘
              │ collective_rpc（集体远程过程调用）
              ▼
  ┌─────────────────────────┐
  │   Executor（执行器）      │ ← 大脑的"双手"
  │                          │    管理 Worker 进程的创建与通信
  │  UniProcExecutor（单GPU） │
  │  MultiprocExecutor（多GPU）│
  │  RayDistributedExecutor  │
  │  （Ray 分布式）           │
  └───────────┬──────────────┘
              │ 函数调用 / 共享内存消息队列
              ▼
  ┌─────────────────────────┐
  │     Worker（工作者）       │ ← 每张 GPU 的"管家"
  │                          │    设备初始化、分布式通信、模型加载
  │    Worker（GPU Worker）   │
  └───────────┬──────────────┘
              │ 直接函数调用
              ▼
  ┌─────────────────────────┐
  │     Runner（运行器）       │ ← "操作台"
  │                          │    准备输入、管理 KV Cache、执行 model.forward()
  │   GPUModelRunner         │
  └───────────┬──────────────┘
              │
              ▼
          ┌───────┐
          │  GPU   │  实际的矩阵乘法、注意力计算、采样
          └───────┘
```

**一句话总结设计思想**：每一层只关心**一件事**，把其他事委托给下一层。这种分层让 vLLM 既能在单 GPU 同进程内跑，也能在多机多卡分布式环境跑，上层代码完全不变。

---

## 2. 第一层：Engine（引擎）——系统的大脑

### 2.1 Engine 是什么？

Engine 是 vLLM 最顶层的组件，它是整个推理系统的"大脑"。Engine 的职责可以概括为：

1. **接收请求**：从用户（HTTP 接口或 Python API）接收推理请求
2. **预处理**：对请求做分词（Tokenization）、多模态输入处理等
3. **调度**：决定这一轮（iteration）哪些请求上 GPU 跑，每个请求分配多少 token
4. **驱动执行**：把调度结果下发给 Executor，让 GPU 执行前向推理
5. **后处理**：收集 GPU 的输出结果，做反分词（Detokenization）、停止检测等
6. **返回结果**：把最终结果流式返回给用户

Engine 层**不直接接触 GPU**，它通过 Executor 来间接控制 GPU。

### 2.2 Engine 层有哪些关键类？

Engine 层由多个类协作完成，它们的关系如下：

```
用户代码
  │
  ├── LLM（离线推理入口）──────► LLMEngine ──┐
  │                                           │
  └── HTTP Server（在线服务）──► AsyncLLM ────┤
                                              │
                                              ▼
                                     EngineCoreClient
                                       ├── InprocClient（进程内直连）
                                       ├── SyncMPClient（同步多进程）
                                       └── AsyncMPClient（异步多进程）
                                              │
                                              ▼
                                         EngineCore（引擎核心）
                                           └── Scheduler（调度器）
```

下面逐一介绍。

#### 2.2.1 LLM 类——离线推理入口

**源码位置**：`vllm/entrypoints/llm.py`

当你在 Python 中写 `llm = LLM("Qwen/Qwen3-1.7B")` 时，创建的就是这个类。它是离线推理（一次性给一批 prompt，跑完拿结果）的用户入口。

```python
# 用户侧示例代码（不是 vLLM 源码）
from vllm import LLM

llm = LLM("Qwen/Qwen3-1.7B")
outputs = llm.generate(["你好", "Hello"])
```

`LLM` 类的内部结构很简单：它持有一个 `LLMEngine`，所有的 `generate()` / `chat()` 调用最终都走到 `LLMEngine.step()`。核心驱动循环如下（源码简化版）：

```python
# 源码位置：vllm/entrypoints/llm.py → _run_engine()
# 这里展示的是简化后的核心逻辑
def _run_engine(self):
    while self.llm_engine.has_unfinished_requests():
        step_outputs = self.llm_engine.step()  # 每调一次 = 一次调度+执行
        # 收集已完成的请求结果 ...
    return outputs
```

**要点**：`LLM` 类自身不做任何复杂逻辑，它只是一个"循环调用 `step()` 直到所有请求跑完"的壳。

#### 2.2.2 AsyncLLM 类——在线服务入口

**源码位置**：`vllm/v1/engine/async_llm.py`

当你用 `vllm serve` 启动在线服务时，HTTP Server 使用的是 `AsyncLLM`。它和 `LLMEngine` 的区别在于：

- 使用 Python `asyncio` 异步框架，可以同时处理大量并发请求
- 支持流式输出（Server-Sent Events），边生成边返回
- 请求的添加和结果的收取都是异步非阻塞的

`AsyncLLM` 并不直接持有 `EngineCore`，而是通过 `EngineCoreClient`（异步多进程版）与一个独立的 EngineCore 进程通信。

#### 2.2.3 EngineCoreClient——跨进程通信客户端

**源码位置**：`vllm/v1/engine/core_client.py`

`EngineCoreClient` 是 Engine 的"通信适配器"。它有三种实现，适应不同的运行模式：

| 实现类 | 适用场景 | 通信方式 |
|--------|----------|----------|
| `InprocClient` | 单进程调试、离线推理 | 直接在进程内调用 `EngineCore.step()` |
| `SyncMPClient` | 多进程同步模式 | ZeroMQ 消息队列，同步收发 |
| `AsyncMPClient` | 多进程异步模式（在线服务） | ZeroMQ 消息队列，asyncio 异步收发 |

**为什么需要这层抽象？** 因为 EngineCore 可能运行在另一个进程中（为了避免 GIL 锁竞争、提高吞吐），也可能在同一个进程中（调试方便）。EngineCoreClient 屏蔽了这个差异，上层代码无需关心 EngineCore 是本地的还是远程的。

#### 2.2.4 EngineCore——引擎核心

**源码位置**：`vllm/v1/engine/core.py`

`EngineCore` 是 Engine 层最核心的类，也是唯一直接持有 `Executor` 的地方。它的文档注释这样描述自己：

> "Inner loop of vLLM's Engine."（vLLM 引擎的内循环）

`EngineCore` 的核心成员：

```python
# 源码位置：vllm/v1/engine/core.py → EngineCore.__init__()（关键字段）
self.model_executor = executor_class(vllm_config)   # Executor 实例
self.scheduler = Scheduler(...)                      # 调度器
self.step_fn = self.step                             # 每一步的执行函数
```

**EngineCore.step() 方法**是整个系统最核心的循环体，每调用一次就完成"调度→执行→更新"的一轮迭代。下面是简化后的源码解析：

```python
# 源码位置：vllm/v1/engine/core.py → EngineCore.step()
# 为了便于理解，这里做了简化
def step(self):
    # 第 1 步：检查是否有待处理的请求
    if not self.scheduler.has_requests():
        return {}, False  # 没有请求，直接返回

    # 第 2 步：调度——决定本轮执行哪些请求、每个请求处理多少 token
    scheduler_output = self.scheduler.schedule()

    # 第 3 步：执行——把调度结果发给 Executor（非阻塞）
    future = self.model_executor.execute_model(scheduler_output, non_block=True)

    # 第 4 步：（可选）准备结构化输出的语法掩码
    grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)

    # 第 5 步：等待 GPU 前向推理完成，获取输出
    model_output = future.result()
    if model_output is None:
        # 结构化输出场景：先拿 logits，再用语法掩码采样
        model_output = self.model_executor.sample_tokens(grammar_output)

    # 第 6 步：更新调度器状态（标记完成的请求、释放 KV Cache 等）
    engine_core_outputs = self.scheduler.update_from_output(
        scheduler_output, model_output
    )

    return engine_core_outputs, True
```

**Scheduler（调度器）** 也在 EngineCore 中，它负责的核心决策是：

- 这一轮哪些请求可以上 GPU？（考虑 KV Cache 内存、最大批次大小等限制）
- 每个请求分配多少 token？（prefill 阶段可能一次处理很多 token，decode 阶段每次只处理 1 个 token）
- 哪些请求已经完成？（达到最大长度、遇到停止词等）

> **源码位置**：`vllm/v1/core/sched/scheduler.py`，`Scheduler` 类继承自 `SchedulerInterface`。

### 2.3 Engine 层总结

| 类名 | 职责 | 源码位置 |
|------|------|----------|
| `LLM` | 离线推理的用户入口，循环调用 `step()` | `vllm/entrypoints/llm.py` |
| `AsyncLLM` | 在线服务的异步引擎客户端 | `vllm/v1/engine/async_llm.py` |
| `LLMEngine` | 离线推理的引擎门面 | `vllm/v1/engine/llm_engine.py` |
| `EngineCoreClient` | 跨进程通信适配器（有三种实现） | `vllm/v1/engine/core_client.py` |
| `EngineCore` | 引擎核心——调度主循环，持有 Executor 和 Scheduler | `vllm/v1/engine/core.py` |
| `Scheduler` | 请求调度算法 | `vllm/v1/core/sched/scheduler.py` |

---

## 3. 第二层：Executor（执行器）——大脑的双手

### 3.1 Executor 是什么？

如果说 Engine 是"大脑"（负责决策），那 Executor 就是"双手"（负责执行）。Executor 的核心职责是：

1. **管理 Worker 进程**：创建 Worker、分配 GPU、建立通信通道
2. **下发指令**：把 EngineCore 的调度结果广播给所有 Worker
3. **收集结果**：从 Worker 收回执行结果，返回给 EngineCore

Executor 层的设计目标是**屏蔽分布式细节**。无论你用 1 张 GPU 还是 8 张 GPU，甚至跨多台机器，EngineCore 看到的 Executor 接口都是一样的——只需要调用 `execute_model()` 就行。

### 3.2 核心抽象：`collective_rpc`

**源码位置**：`vllm/v1/executor/abstract.py`

Executor 基类定义了最重要的抽象方法 `collective_rpc`（collective 意为"集体的"，Remote Procedure Call 即远程过程调用）：

```python
# 源码位置：vllm/v1/executor/abstract.py → Executor 类
class Executor(ABC):
    @abstractmethod
    def collective_rpc(
        self,
        method: str | Callable,    # 要在所有 Worker 上执行的方法名
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,   # 是否非阻塞
    ) -> Any:
        """在所有 Worker 上同时执行同一个方法"""
        raise NotImplementedError
```

几乎所有高层操作都通过 `collective_rpc` 实现。举个例子，`execute_model()` 的实现就是：

```python
# 源码位置：vllm/v1/executor/abstract.py → Executor.execute_model()
def execute_model(self, scheduler_output, non_block=False):
    output = self.collective_rpc(
        "execute_model",              # 方法名：在每个 Worker 上调用 execute_model
        args=(scheduler_output,),     # 参数：调度结果
        non_block=non_block           # 是否非阻塞执行
    )
    return output[0]  # 只取 driver Worker（rank 0）的返回值
```

### 3.3 三种 Executor 实现

Executor 有三种子类实现，适配不同的部署场景：

```
                    Executor（抽象基类）
                    /       |       \
                   /        |        \
     UniProcExecutor  MultiprocExecutor  RayDistributedExecutor
     （单 GPU）        （多 GPU，多进程）   （Ray 分布式集群）
```

#### 3.3.1 UniProcExecutor——单 GPU 执行器

**源码位置**：`vllm/v1/executor/uniproc_executor.py`

这是最简单的实现。当你只用 1 张 GPU 时（`tensor_parallel_size=1` 且 `pipeline_parallel_size=1`），使用的就是它。

**特点**：

- 没有独立的 Worker 进程，Worker 就在主进程内
- `collective_rpc` 直接调用 Worker 的方法（普通函数调用），没有任何跨进程开销
- 适合开发调试

```python
# 源码位置：vllm/v1/executor/uniproc_executor.py（关键逻辑简化）
class UniProcExecutor(Executor):
    def _init_executor(self):
        # 创建一个 WorkerWrapper，在当前进程内
        self.driver_worker = WorkerWrapperBase(rpc_rank=0)
        # 初始化 Worker、加载模型
        self.driver_worker.init_worker(...)
        self.driver_worker.init_device()
        self.driver_worker.load_model()

    def collective_rpc(self, method, args=(), ...):
        # 直接在本地 Worker 上调用方法
        result = run_method(self.driver_worker, method, args, kwargs)
        return [result]  # 包成列表，与多 GPU 接口一致
```

#### 3.3.2 MultiprocExecutor——多 GPU 执行器

**源码位置**：`vllm/v1/executor/multiproc_executor.py`

当你使用多张 GPU（例如 `tensor_parallel_size=4`）时，使用的是这个实现。

**特点**：

- 每张 GPU 对应一个独立的子进程（`multiprocessing.Process`）
- 使用**共享内存消息队列（MessageQueue）**进行高效的跨进程通信，底层结合了共享内存和 ZeroMQ
- 支持流水线并行（Pipeline Parallelism）

通信机制如下图所示：

```
  MultiprocExecutor（主进程）
       │
       │ rpc_broadcast_mq（共享内存广播队列）
       │ ← 把调度指令一次性广播给所有 Worker
       │
       ├──────────────────┬──────────────────┐
       ▼                  ▼                  ▼
   WorkerProc 0       WorkerProc 1       WorkerProc 2
   (GPU 0)            (GPU 1)            (GPU 2)
       │                  │                  │
       │ worker_response_mq（响应队列，每个 Worker 一个）
       │ ← 各 Worker 把结果发回主进程
       └──────────────────┴──────────────────┘
                          │
                          ▼
                  MultiprocExecutor
                  收集结果，返回给 EngineCore
```

Worker 子进程内部跑着一个"忙循环"（busy loop），不断从队列中取任务：

```python
# 源码位置：vllm/v1/executor/multiproc_executor.py → WorkerProc
# 简化后的 Worker 忙循环
def worker_busy_loop(self):
    while True:
        # 从广播队列中取一个任务
        method, args, kwargs, output_rank = self.rpc_broadcast_mq.dequeue()

        # 执行任务
        if isinstance(method, str):
            func = getattr(self.worker, method)  # 按方法名查找
        elif isinstance(method, bytes):
            func = cloudpickle.loads(method)      # 反序列化可调用对象

        output = func(*args, **kwargs)

        # 把结果发回主进程
        if output_rank is None or self.rank == output_rank:
            self.handle_output(output)
```

#### 3.3.3 RayDistributedExecutor——Ray 分布式执行器

**源码位置**：`vllm/v1/executor/ray_executor.py`

当你在多机多卡环境（跨物理服务器）部署 vLLM 时，使用的是 Ray 执行器。

**特点**：

- 使用 Ray（一个分布式计算框架）管理跨机器的 Worker
- `collective_rpc` 通过 Ray 的 `worker.execute_method.remote()` 发起远程调用
- 使用 Ray Compiled DAG（有向无环图）优化前向推理的分布式通信

```python
# 源码位置：vllm/v1/executor/ray_executor.py → RayDistributedExecutor（简化）
def collective_rpc(self, method, args=(), ...):
    # 对每个 Ray Worker Actor 发起远程调用
    ray_worker_outputs = [
        worker.execute_method.remote(method, *args, **kwargs)
        for worker in self.workers
    ]
    # 等待所有 Worker 完成并收集结果
    return ray.get(ray_worker_outputs, timeout=timeout)
```

### 3.4 Executor 如何选择？

vLLM 通过工厂方法自动选择合适的 Executor：

```python
# 源码位置：vllm/v1/executor/abstract.py → Executor.get_class()（简化逻辑）
@staticmethod
def get_class(vllm_config):
    backend = vllm_config.parallel_config.distributed_executor_backend
    if backend == "ray":
        return RayDistributedExecutor
    elif backend == "mp":
        return MultiprocExecutor
    elif backend == "uni":
        return UniProcExecutor
    else:
        # 自动决定：单 GPU 用 UniProc，多 GPU 用 Multiproc
        world_size = vllm_config.parallel_config.world_size
        if world_size == 1:
            return UniProcExecutor
        else:
            return MultiprocExecutor
```

### 3.5 Executor 层总结

| 类名 | 适用场景 | 通信方式 | 源码位置 |
|------|----------|----------|----------|
| `Executor` | 抽象基类 | — | `vllm/v1/executor/abstract.py` |
| `UniProcExecutor` | 单 GPU | 直接函数调用 | `vllm/v1/executor/uniproc_executor.py` |
| `MultiprocExecutor` | 多 GPU 单机 | 共享内存 + ZeroMQ | `vllm/v1/executor/multiproc_executor.py` |
| `RayDistributedExecutor` | 多机多卡 | Ray Remote Call | `vllm/v1/executor/ray_executor.py` |

---

## 4. 第三层：Worker（工作者）——每张 GPU 的管家

### 4.1 Worker 是什么？

Worker 是每张 GPU 上的"管家"，它负责管理 GPU 设备和模型的生命周期。Worker 的职责包括：

1. **设备初始化**：设置 CUDA 设备、初始化分布式通信环境（NCCL）
2. **模型加载**：把模型权重加载到 GPU 上
3. **内存管理**：profiling GPU 内存、分配 KV Cache
4. **执行入口**：接收 Executor 下发的调度结果，委托给 Runner 执行前向推理
5. **流水线并行通信**：如果使用了流水线并行（Pipeline Parallelism），Worker 负责在 GPU 之间传递中间张量

**关键区分**：Worker 管理"设备和基础设施"，Runner 负责"跑模型"。Worker 知道"我在哪张 GPU 上，我的邻居是谁"，但不关心"模型的输入怎么拼接、注意力怎么计算"这些细节。

### 4.2 WorkerBase 和 WorkerWrapperBase

Worker 层有两个基础类：

#### WorkerBase——Worker 的接口定义

**源码位置**：`vllm/v1/worker/worker_base.py`

```python
# 源码位置：vllm/v1/worker/worker_base.py → WorkerBase 类
class WorkerBase:
    """Worker 接口，让 vLLM 可以为不同硬件提供不同实现。
    同时抽象了控制面通信，例如把请求元数据传给其他 Worker。"""

    def __init__(self, vllm_config, local_rank, rank,
                 distributed_init_method, is_driver_worker=False):
        self.vllm_config = vllm_config
        self.local_rank = local_rank        # 本地 GPU 编号（0, 1, 2, ...）
        self.rank = rank                    # 全局排名
        self.is_driver_worker = is_driver_worker  # 是否是 driver（rank 0）

        # 设备和模型状态
        self.device = None                  # torch.device，init_device 后设置
        self.model_runner = None            # Runner 实例，init_device 后创建

    # 以下是子类必须实现的接口
    def init_device(self): ...              # 初始化设备
    def load_model(self): ...               # 加载模型
    def execute_model(self, scheduler_output): ...  # 执行前向推理
    def sample_tokens(self, grammar_output): ...    # 采样 token
    def get_kv_cache_spec(self): ...        # 获取 KV Cache 规格
```

#### WorkerWrapperBase——Worker 的生命周期管理器

**源码位置**：`vllm/v1/worker/worker_base.py`

`WorkerWrapperBase` 是 `WorkerBase` 的"包装器"，它负责 Worker 的延迟初始化。为什么需要这个包装？因为在分布式场景中，Worker 可能在子进程中创建，而 `WorkerWrapperBase` 需要先在主进程中创建出来，再在子进程中执行真正的初始化。

```python
# 源码位置：vllm/v1/worker/worker_base.py → WorkerWrapperBase 类（简化）
class WorkerWrapperBase:
    """代表执行器/引擎中的一个进程。
    负责延迟初始化 Worker 并管理其生命周期。"""

    def init_worker(self, all_kwargs):
        # 根据配置中指定的 Worker 类名，动态创建真正的 Worker 实例
        worker_class = resolve_obj_by_qualname(parallel_config.worker_cls)
        self.worker = worker_class(**kwargs)

    def execute_model(self, scheduler_output):
        # 应用多模态缓存后，委托给真正的 Worker
        self._apply_mm_cache(scheduler_output)
        return self.worker.execute_model(scheduler_output)

    def __getattr__(self, attr):
        # 其它方法都透传给内部的 Worker
        return getattr(self.worker, attr)
```

### 4.3 GPU Worker——实际的 GPU 管家

**源码位置**：`vllm/v1/worker/gpu_worker.py`

`Worker`（GPU Worker）继承 `WorkerBase`，是 vLLM 默认的 GPU Worker 实现。它的三个核心生命周期方法如下：

#### 4.3.1 `init_device()`——初始化设备

这个方法在 Worker 启动时调用一次，完成所有设备相关的初始化：

```python
# 源码位置：vllm/v1/worker/gpu_worker.py → Worker.init_device()（简化）
def init_device(self):
    # 1. 设置 CUDA 设备
    self.device = torch.device(f"cuda:{self.local_rank}")
    torch.accelerator.set_device_index(self.device)

    # 2. 初始化分布式环境（NCCL 通信组）
    init_worker_distributed_environment(
        self.vllm_config, self.rank,
        self.distributed_init_method, self.local_rank
    )

    # 3. 设置随机种子（保证可复现性）
    set_random_seed(self.model_config.seed)

    # 4. 拍摄初始显存快照（用于后续计算可用 KV Cache 大小）
    self.init_snapshot = MemorySnapshot(device=self.device)

    # 5. 创建 GPUModelRunner（Runner 实例）
    self.model_runner = GPUModelRunner(self.vllm_config, self.device)
```

注意：**Runner 是在 Worker 的 `init_device()` 中创建的**。Worker 创建 Runner、Runner 负责跑模型，这就是它们的关系。

#### 4.3.2 `load_model()`——加载模型权重

```python
# 源码位置：vllm/v1/worker/gpu_worker.py → Worker.load_model()（简化）
def load_model(self):
    # 使用内存池管理器（支持 sleep mode 时权重卸载）
    with self._maybe_get_memory_pool_context(tag="weights"):
        self.model_runner.load_model()  # 委托给 Runner
```

#### 4.3.3 `execute_model()`——执行前向推理

这是 Worker 在每轮推理时被调用的方法。它主要负责**流水线并行的通信**，然后把实际的前向推理委托给 Runner：

```python
# 源码位置：vllm/v1/worker/gpu_worker.py → Worker.execute_model()（简化）
@torch.inference_mode()
def execute_model(self, scheduler_output):
    intermediate_tensors = None

    # 如果使用了流水线并行（Pipeline Parallelism），且不是第一个 stage
    if not get_pp_group().is_first_rank:
        # 从上一个 stage 接收中间结果
        tensor_dict, handles, postprocess = get_pp_group().irecv_tensor_dict(...)
        intermediate_tensors = AsyncIntermediateTensors(
            tensor_dict, comm_handles=handles
        )

    # 委托给 Runner 执行前向推理
    output = self.model_runner.execute_model(
        scheduler_output, intermediate_tensors
    )

    # 如果是最后一个 stage，返回 ModelRunnerOutput
    if isinstance(output, ModelRunnerOutput):
        return output

    # 否则，把中间结果发送给下一个 stage（非阻塞）
    self._pp_send_work = get_pp_group().isend_tensor_dict(output.tensors, ...)
    return None
```

**流水线并行（Pipeline Parallelism）** 的示意图：

```
请求到达
    │
    ▼
┌─────────┐     ┌─────────┐     ┌─────────┐     ┌─────────┐
│ Worker 0 │ ──► │ Worker 1 │ ──► │ Worker 2 │ ──► │ Worker 3 │
│ 第 0-7 层│     │ 第 8-15层│     │第 16-23层│     │第 24-31层│
│ (GPU 0)  │     │ (GPU 1)  │     │ (GPU 2)  │     │ (GPU 3)  │
└─────────┘     └─────────┘     └─────────┘     └─────────┘
                                                      │
                                                      ▼
                                                   输出结果
```

每个 Worker 负责模型的一部分层。前一个 Worker 跑完后，把中间张量传给下一个 Worker 继续跑。

### 4.4 Worker 层总结

| 类名 | 职责 | 源码位置 |
|------|------|----------|
| `WorkerBase` | Worker 接口定义 | `vllm/v1/worker/worker_base.py` |
| `WorkerWrapperBase` | Worker 的延迟初始化和生命周期管理 | `vllm/v1/worker/worker_base.py` |
| `Worker`（GPU） | GPU 设备初始化、分布式通信、流水线并行 | `vllm/v1/worker/gpu_worker.py` |

---

## 5. 第四层：Runner（运行器）——真正跑模型的操作台

### 5.1 Runner 是什么？

Runner 是四层架构中最底层的组件，也是直接与 GPU 计算打交道的地方。如果说 Worker 是"管家"，那 Runner 就是"操作台"——所有精密的模型推理操作都在这里完成。

Runner 的核心职责包括：

1. **管理 KV Cache**：初始化和管理 GPU 上的 KV Cache 显存
2. **准备输入**：把调度器的输出转换成模型能接受的张量格式（token ids、位置编码、注意力掩码等）
3. **执行 `model.forward()`**：调用 PyTorch 模型的前向推理
4. **采样**：根据 logits 和采样参数（temperature、top_p 等）生成下一个 token
5. **CUDA Graph 管理**：捕获和回放 CUDA Graph 以加速固定形状的推理

### 5.2 GPUModelRunner 的核心结构

**源码位置**：`vllm/v1/worker/gpu_model_runner.py`

`GPUModelRunner` 是 vLLM 最大、最复杂的单个类（源码超过 7000 行）。它混入（Mixin）了多个功能模块：

```python
# 源码位置：vllm/v1/worker/gpu_model_runner.py
class GPUModelRunner(
    LoRAModelRunnerMixin,           # LoRA 适配器管理
    KVConnectorModelRunnerMixin,    # KV Cache 传输连接器
    ECConnectorModelRunnerMixin     # 编码器-解码器连接器
):
    def __init__(self, vllm_config, device):
        self.device = device
        self.dtype = self.model_config.dtype

        # 模型相关参数
        self.max_num_tokens = scheduler_config.max_num_batched_tokens  # 每批最大 token 数
        self.max_num_reqs = scheduler_config.max_num_seqs              # 每批最大请求数

        # 这些在后续方法中初始化
        self.model = None           # PyTorch 模型实例
        self.kv_caches = None       # KV Cache 张量
        self.input_batch = None     # 输入批次缓存
```

### 5.3 Runner 的关键方法

#### 5.3.1 `load_model()`——加载模型

Runner 通过模型加载器（Model Loader）把模型权重加载到 GPU 显存中：

```python
# 简化的逻辑流程
def load_model(self):
    loader = get_model_loader(self.load_config)
    self.model = loader.load_model(vllm_config=self.vllm_config, ...)
```

#### 5.3.2 `initialize_kv_cache()`——初始化 KV Cache

KV Cache 是大语言模型推理的核心优化。在 decode 阶段，每生成一个新 token，之前所有 token 的 Key 和 Value 都不需要重新计算，而是从缓存中读取。Runner 负责在 GPU 显存上分配这块缓存。

#### 5.3.3 `execute_model()`——执行前向推理

这是 Runner 最核心的方法。它接收调度结果，准备输入张量，执行 `model.forward()`，最后采样出下一个 token。

整个过程可以分为以下步骤：

```
execute_model(scheduler_output)
    │
    ├── 1. 更新输入批次（新请求的 token ids、位置等）
    │
    ├── 2. 准备注意力元数据（AttentionMetadata）
    │       └── 告诉注意力算子：哪些是 prefill、哪些是 decode、
    │           KV Cache 的 block table 等
    │
    ├── 3. 构建模型输入张量
    │       ├── input_ids: [batch_size] 的 token id 张量
    │       ├── positions: [batch_size] 的位置编码
    │       └── ...
    │
    ├── 4. 设置前向上下文（set_forward_context）
    │       └── 把注意力元数据、KV Cache 等注入全局上下文
    │
    ├── 5. 调用 model.forward()
    │       └── hidden_states = self.model(input_ids, positions, ...)
    │
    ├── 6. 计算 logits
    │       └── logits = model.compute_logits(hidden_states, ...)
    │
    └── 7. 采样
            └── sampled_token_ids = self.sampler(logits, sampling_metadata)
```

### 5.4 Worker 和 Runner 的边界在哪？

这是一个常见的困惑点。下面用一张表格做清晰的区分：

| 维度 | Worker（管家） | Runner（操作台） |
|------|----------------|-----------------|
| **设备初始化** | ✅ 设置 CUDA 设备、初始化 NCCL | ❌ 不关心 |
| **分布式通信** | ✅ 流水线并行的 send/recv | ❌ 不关心 |
| **内存 profiling** | ✅ 测量可用显存 | ❌ 不关心 |
| **创建 Runner** | ✅ 在 init_device() 中创建 | — |
| **模型加载** | 调用 Runner 的 load_model() | ✅ 实际执行加载 |
| **KV Cache 初始化** | 调用 Runner 的 initialize_kv_cache() | ✅ 实际分配显存 |
| **准备模型输入** | ❌ 不关心 | ✅ 拼接 token、位置、注意力掩码 |
| **执行 model.forward()** | ❌ 不关心 | ✅ 实际调用 |
| **采样 token** | ❌ 不关心 | ✅ logits → sampled token |
| **CUDA Graph** | ❌ 不关心 | ✅ 捕获和回放 |

**一句话总结**：Worker 管"基础设施"（设备、通信、内存），Runner 管"计算"（输入准备、前向推理、采样）。

---

## 6. 一条请求的完整流转路径

下面我们追踪一条请求从用户发出到收到回复的完整路径。假设场景是：用户通过 Python API 调用离线推理，使用单 GPU。

```
用户代码                                        vLLM 内部
─────────                                      ──────────

llm = LLM("Qwen/Qwen3-1.7B")
outputs = llm.generate(["你好"])
    │
    │  llm.generate() 内部调用
    ▼
┌─ LLM._run_engine() ─────────────────────────────────────┐
│                                                           │
│  while has_unfinished_requests():                         │
│      step_outputs = self.llm_engine.step()                │
│          │                                                │
│          ▼                                                │
│  ┌─ LLMEngine.step() ──────────────────────────────────┐ │
│  │                                                      │ │
│  │  outputs = engine_core.get_output()                  │ │
│  │      │                                               │ │
│  │      ▼  （InprocClient 模式下）                       │ │
│  │  ┌─ EngineCore.step() ────────────────────────────┐  │ │
│  │  │                                                │  │ │
│  │  │  1. scheduler_output = scheduler.schedule()     │  │ │
│  │  │     └─ 决定：处理"你好"请求，prefill 2 个 token  │  │ │
│  │  │                                                │  │ │
│  │  │  2. future = executor.execute_model(            │  │ │
│  │  │         scheduler_output)                       │  │ │
│  │  │     │                                          │  │ │
│  │  │     ▼  （UniProcExecutor）                      │  │ │
│  │  │  ┌─ collective_rpc("execute_model") ─────────┐ │  │ │
│  │  │  │                                           │ │  │ │
│  │  │  │  ┌─ Worker.execute_model() ─────────────┐ │ │  │ │
│  │  │  │  │                                      │ │ │  │ │
│  │  │  │  │  output = model_runner.execute_model( │ │ │  │ │
│  │  │  │  │      scheduler_output)                │ │ │  │ │
│  │  │  │  │      │                                │ │ │  │ │
│  │  │  │  │      ▼                                │ │ │  │ │
│  │  │  │  │  ┌─ GPUModelRunner ────────────────┐  │ │ │  │ │
│  │  │  │  │  │ 1. 准备输入张量                   │  │ │ │  │ │
│  │  │  │  │  │ 2. 构建注意力元数据               │  │ │ │  │ │
│  │  │  │  │  │ 3. hidden = model.forward(...)   │  │ │ │  │ │
│  │  │  │  │  │ 4. logits = compute_logits(...)  │  │ │ │  │ │
│  │  │  │  │  │ 5. tokens = sampler(logits)      │  │ │ │  │ │
│  │  │  │  │  └────────────────────┬─────────────┘  │ │ │  │ │
│  │  │  │  │                       │                │ │ │  │ │
│  │  │  │  │  return ModelRunnerOutput              │ │ │  │ │
│  │  │  │  └───────────────────────┼────────────────┘ │ │  │ │
│  │  │  │                          │                  │ │  │ │
│  │  │  └──────────────────────────┼──────────────────┘ │  │ │
│  │  │                             │                    │  │ │
│  │  │  3. model_output = future.result()               │  │ │
│  │  │  4. scheduler.update_from_output(...)             │  │ │
│  │  │     └─ 更新请求状态、释放/保留 KV Cache 块        │  │ │
│  │  │                                                  │  │ │
│  │  └──────────────────────────────────────────────────┘  │ │
│  │                                                        │ │
│  │  processed = output_processor.process_outputs(...)     │ │
│  │  └─ 反分词、检测停止条件、构造 RequestOutput            │ │
│  │                                                        │ │
│  └────────────────────────────────────────────────────────┘ │
│                                                             │
│  收集已完成的 RequestOutput，继续循环直到全部完成              │
│                                                             │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
return outputs  ← 用户拿到最终结果
```

### 对应的源码文件流转

| 步骤 | 方法 | 源码文件 |
|------|------|----------|
| 用户调用 | `LLM.generate()` → `_run_engine()` | `vllm/entrypoints/llm.py` |
| Engine 一步 | `LLMEngine.step()` | `vllm/v1/engine/llm_engine.py` |
| 核心循环 | `EngineCore.step()` | `vllm/v1/engine/core.py` |
| 调度 | `Scheduler.schedule()` | `vllm/v1/core/sched/scheduler.py` |
| 分发执行 | `Executor.execute_model()` → `collective_rpc()` | `vllm/v1/executor/abstract.py` |
| GPU 管理 | `Worker.execute_model()` | `vllm/v1/worker/gpu_worker.py` |
| 前向推理 | `GPUModelRunner.execute_model()` | `vllm/v1/worker/gpu_model_runner.py` |
| 采样 | `Sampler.__call__()` | `vllm/v1/sample/sampler.py` |

---

## 7. 为什么要分这么多层？

读到这里，你可能会问：**为什么不能把所有逻辑写到一个文件里？** 分四层不是多此一举吗？

这是一个好问题。vLLM 的分层设计有以下几个深层原因：

### 7.1 单一职责原则——每层只做一件事

| 层级 | 关心的事情 | 不关心的事情 |
|------|-----------|-------------|
| Engine | 请求管理、调度策略 | GPU 是几张、模型怎么跑 |
| Executor | 进程管理、Worker 通信 | 调度策略、模型细节 |
| Worker | 设备初始化、分布式通信 | 调度策略、输入拼接 |
| Runner | 输入准备、模型前向、采样 | 进程管理、设备初始化 |

如果把所有逻辑写在一起，改任何一个功能都可能影响其他功能。分层后，改调度算法不需要动 GPU 代码，换分布式方案不需要改模型推理逻辑。

### 7.2 部署灵活性——同一套代码适配多种场景

```
                          同一个 EngineCore
                               │
                    ┌──────────┼──────────┐
                    ▼          ▼          ▼
              UniProcExec  MultiprocExec  RayExec
              （1 GPU）    （4 GPU 单机）  （16 GPU 跨机）
                    │          │          │
                    ▼          ▼          ▼
              同一个 Worker 实现 + 同一个 Runner 实现
```

因为 Executor 屏蔽了分布式差异，EngineCore 的代码在单 GPU 和 16 GPU 场景下完全一样。这就是分层带来的最大好处。

### 7.3 可测试性——每层可以独立测试

- 测试调度算法？只需要 mock 一个 Executor，不需要真的启动 GPU
- 测试 GPU 通信？只需要创建 Worker，不需要完整的 Engine
- 测试模型前向？直接调 Runner，不需要走完整的请求流程

### 7.4 可扩展性——支持新硬件只需改一两层

vLLM 支持 NVIDIA GPU、AMD GPU、TPU 等多种硬件。不同硬件的差异主要体现在 Worker 和 Runner 层。比如要支持一种新的 AI 加速器，只需要：

1. 写一个新的 Worker 子类（处理设备初始化）
2. 写一个新的 Runner 子类（处理内存管理和模型执行）
3. Engine 和 Executor 的代码完全不用改

### 7.5 如果不分层会怎样？

假设把所有代码写成一个大类 `VLLMMonolith`：

```python
# 反面示例：不分层的设计（不要这样写！）
class VLLMMonolith:
    def serve(self, prompt):
        # 分词
        tokens = self.tokenizer.encode(prompt)
        # 初始化设备（只需要做一次，但混在了请求处理中）
        torch.cuda.set_device(self.gpu_id)
        # 调度（和设备初始化混在一起）
        batch = self.schedule(tokens)
        # 如果是多 GPU，要在这里处理通信（和调度混在一起）
        if self.world_size > 1:
            dist.broadcast(batch, src=0)
        # 执行前向
        output = self.model(batch)
        # 采样
        token = self.sample(output)
        # ...
```

问题很明显：

- 想加分布式支持？要在每个函数里加 `if self.world_size > 1` 的判断
- 想支持新硬件？要把整个类复制一份
- 想改调度策略？可能不小心改坏了 GPU 通信的代码
- 想写单元测试？必须启动整个系统

**分层设计用"多写几个类"的代价，换来了灵活性、可维护性和可扩展性。**

---

## 8. 如果想扩展 vLLM，该改哪一层？

| 我想做什么 | 该改哪一层 | 具体怎么做 |
|-----------|----------|-----------|
| 改调度策略（比如优先级调度） | Engine 层 | 修改或替换 `Scheduler` 类 |
| 支持新的分布式框架（比如用 Horovod 替代 Ray） | Executor 层 | 继承 `Executor`，实现 `collective_rpc` |
| 支持新硬件（比如新的 AI 芯片） | Worker + Runner 层 | 写新的 Worker（设备初始化）和 Runner（前向推理） |
| 添加新的采样方法 | Runner 层 | 修改 `Sampler` 类 |
| 支持新的模型架构 | Runner 层 | 在 model registry 注册新模型，Runner 会自动加载 |
| 添加新的 API 端点 | Engine 层上方 | 修改 `entrypoints/`，通过 `LLMEngine` 或 `AsyncLLM` 调用 |
| 优化 KV Cache 管理策略 | Engine 层（Scheduler） + Runner 层 | Scheduler 管分配策略，Runner 管具体实现 |

---

## 9. 练习：给 Worker 添加一个自定义监控接口

> **目标**：通过这个练习，你将学会如何利用 `collective_rpc` 机制给 vLLM 添加自定义功能，理解 Engine → Executor → Worker 的调用链。

### 练习描述

我们要给 vLLM 添加一个简单的 GPU 显存监控接口：通过 `collective_rpc` 让所有 Worker 汇报当前 GPU 的显存使用情况。

### 第一步：在 Worker 中添加方法

在 `vllm/v1/worker/gpu_worker.py` 的 `Worker` 类中添加：

```python
def get_gpu_memory_info(self) -> dict:
    """返回当前 GPU 的显存使用信息"""
    free_memory, total_memory = torch.cuda.mem_get_info(self.device)
    used_memory = total_memory - free_memory
    return {
        "rank": self.rank,
        "local_rank": self.local_rank,
        "total_memory_gib": round(total_memory / (1024**3), 2),
        "used_memory_gib": round(used_memory / (1024**3), 2),
        "free_memory_gib": round(free_memory / (1024**3), 2),
        "utilization_percent": round(used_memory / total_memory * 100, 1),
    }
```

### 第二步：通过 collective_rpc 调用

由于 `collective_rpc` 的设计，你**不需要修改 Executor 或 Engine 层的任何代码**！只要 Worker 上有这个方法，就可以直接通过 `collective_rpc` 调用。

```python
# 在任何能访问到 executor 的地方调用（例如测试脚本）
memory_info_list = executor.collective_rpc("get_gpu_memory_info")
for info in memory_info_list:
    print(f"GPU {info['local_rank']}: "
          f"已用 {info['used_memory_gib']} GiB / "
          f"总共 {info['total_memory_gib']} GiB "
          f"({info['utilization_percent']}%)")
```

如果你用的是 `LLM` 类，可以这样调用：

```python
from vllm import LLM

llm = LLM("Qwen/Qwen3-1.7B")
memory_info = llm.collective_rpc("get_gpu_memory_info")
print(memory_info)
```

### 思考题

1. 为什么你只在 Worker 里添加了方法，Executor 和 Engine 不需要改？
2. 如果你用的是 `MultiprocExecutor`（多 GPU），`collective_rpc` 返回的 `memory_info_list` 会有几个元素？
3. 如果你想只获取 rank 0 的显存信息，该怎么修改调用？

> **提示**：答案在第 3 节 Executor 的 `collective_rpc` 设计中。`collective_rpc` 是一个"在所有 Worker 上调同一个方法"的通用机制，所以 Worker 上的任何公开方法都可以通过它调用，不需要在 Executor 层做额外适配。

---

## 10. 本章 Q&A 自测

以下问题覆盖了本章的核心知识点。尝试先自己回答，再对照参考答案。

---

**Q1：vLLM 的 Engine → Executor → Worker → Runner 四层结构，每一层的核心职责是什么？**

<details>
<summary>参考答案</summary>

- **Engine（引擎）**：系统的"大脑"。负责接收用户请求、分词、调度（决定哪些请求上 GPU、分配多少 token）、驱动执行、反分词、返回结果。核心类是 `EngineCore`，内部持有 `Scheduler` 和 `Executor`。
- **Executor（执行器）**：大脑的"双手"。负责管理 Worker 进程的创建与通信，把 EngineCore 的调度指令下发给所有 Worker，收集 Worker 的执行结果。核心抽象方法是 `collective_rpc`。
- **Worker（工作者）**：每张 GPU 的"管家"。负责 GPU 设备初始化（设置 CUDA 设备、初始化 NCCL 分布式通信）、模型加载、显存管理、流水线并行通信。它创建并持有 Runner。
- **Runner（运行器）**：真正跑模型的"操作台"。负责准备模型输入张量、管理 KV Cache、执行 `model.forward()`、采样下一个 token、管理 CUDA Graph。

</details>

---

**Q2：为什么 vLLM 要分这么多层？不分行不行？**

<details>
<summary>参考答案</summary>

分层是为了实现以下设计目标：

1. **单一职责**：每层只关心一件事，修改一层不会影响其他层。
2. **部署灵活性**：同一份 Engine 代码，配合不同的 Executor（UniProc / Multiproc / Ray），就能适配单 GPU / 多 GPU / 多机多卡等不同部署场景。
3. **可扩展性**：支持新硬件只需要写新的 Worker 和 Runner，不需要改上层代码。
4. **可测试性**：每层可以独立 mock 和测试。

如果不分层（写成一个大类），添加多 GPU 支持需要在每个函数里加条件判断，支持新硬件需要复制整个代码，任何修改都可能引入 bug。

</details>

---

**Q3：单 GPU 和多 GPU 场景下，Executor 分别选择哪个实现？Worker 进程数有什么区别？**

<details>
<summary>参考答案</summary>

- **单 GPU**：使用 `UniProcExecutor`。只有 1 个 Worker，运行在主进程内，`collective_rpc` 是普通函数调用。
- **多 GPU 单机**：使用 `MultiprocExecutor`。每张 GPU 对应 1 个独立子进程，`collective_rpc` 通过共享内存消息队列（MessageQueue）广播指令。
- **多 GPU 多机**：使用 `RayDistributedExecutor`。每张 GPU 对应 1 个 Ray Actor，`collective_rpc` 通过 Ray 的 `remote()` 远程调用。

Worker 进程数 = `tensor_parallel_size × pipeline_parallel_size`（即参与计算的 GPU 总数）。

</details>

---

**Q4：`EngineCore.step()` 一次迭代干了哪几件事？**

<details>
<summary>参考答案</summary>

一次 `step()` 包含以下步骤（按执行顺序）：

1. 检查是否有待处理的请求，如果没有直接返回
2. **调度**（`scheduler.schedule()`）：决定本轮处理哪些请求，每个请求处理多少 token
3. **执行**（`executor.execute_model(scheduler_output, non_block=True)`）：把调度结果发给 Executor，异步启动 GPU 前向推理
4. **准备语法掩码**（可选，用于结构化输出）
5. **等待结果**（`future.result()`）：等待 GPU 计算完成，获取模型输出
6. **更新状态**（`scheduler.update_from_output()`）：标记已完成的请求、释放 KV Cache 块、更新 token 计数

</details>

---

**Q5：`collective_rpc` 是什么意思？它在单 GPU 和多 GPU 场景下分别怎么实现？**

<details>
<summary>参考答案</summary>

`collective_rpc`（集体远程过程调用）是 Executor 的核心抽象方法，语义是"在所有 Worker 上同时执行同一个方法"。

- **单 GPU**（`UniProcExecutor`）：直接在本进程内对 driver worker 调用 `getattr(worker, method)(*args, **kwargs)`，本质是普通函数调用。
- **多 GPU**（`MultiprocExecutor`）：通过共享内存广播队列（`rpc_broadcast_mq`）把 `(method, args, kwargs)` 广播给所有 Worker 子进程。每个子进程从队列取出任务、执行、把结果放入响应队列。
- **Ray 分布式**（`RayDistributedExecutor`）：对每个 Ray Worker Actor 调用 `worker.execute_method.remote(method, *args, **kwargs)`，然后用 `ray.get()` 等待结果。

</details>

---

**Q6：Worker 和 Runner 的边界在哪？Worker 做了什么 Runner 不做的事？**

<details>
<summary>参考答案</summary>

边界划分的原则是：**Worker 管基础设施，Runner 管计算**。

Worker 做了但 Runner 不做的事：
- **GPU 设备初始化**（`torch.cuda.set_device`、NCCL 初始化）
- **分布式通信**（流水线并行的 send/recv 中间张量）
- **显存 profiling**（测量可用显存大小，计算能分配多少 KV Cache）
- **sleep/wake_up**（显存卸载和恢复，用于 GPU 共享场景）

Runner 做了但 Worker 不做的事：
- **准备模型输入张量**（token ids、位置编码、注意力掩码）
- **执行 `model.forward()`**
- **管理 KV Cache**（初始化缓存张量、绑定到注意力层）
- **采样**（logits → token）
- **CUDA Graph 捕获和回放**

</details>

---

**Q7：如果要给 vLLM 添加一种新的分布式策略（比如支持某种新的集群调度器），应该改哪一层？**

<details>
<summary>参考答案</summary>

应该改 **Executor 层**。具体做法是：

1. 继承 `Executor` 抽象基类（`vllm/v1/executor/abstract.py`）
2. 实现 `_init_executor()`：用新的集群调度器创建和管理 Worker 进程
3. 实现 `collective_rpc()`：用新的通信机制把方法调用广播给所有 Worker
4. 实现 `shutdown()`：正确清理 Worker 资源
5. 在 `Executor.get_class()` 工厂方法中注册新的 Executor

Engine 层（EngineCore、Scheduler）和 Worker/Runner 层的代码**完全不需要修改**，因为它们只通过 `Executor` 的抽象接口交互。

</details>
