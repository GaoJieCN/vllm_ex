# 第 7 章：完整调用链路全景图（以 Qwen3 为例）

## 这一章要讲什么？

前面 6 章都是「分镜头」：第 1 章讲 `Worker.load_model` 这一刻起的总流程，第 2 章讲注册表，第 3 章讲骨架实例化，第 4 章讲权重加载，第 5 章动手实战，第 6 章总结。

这一章把镜头**拉到最远**，从用户敲下的第一行代码开始：

```python
from vllm import LLM, SamplingParams
llm = LLM(model="Qwen/Qwen3-1.7B")
```

把 `LLM(model=...)` 这一行执行后**到底依次发生了什么**——一直追到第 1 章的入口 `Worker.load_model()`、再到 `Qwen3ForCausalLM.load_weights()` 真正把权重张量 `copy_` 到 GPU 上为止——**整条调用链一个函数都不漏地串起来**。

> 入口文件就是仓库自带的示例：[`vllm-main/examples/basic/offline_inference/basic.py`](../vllm-main/examples/basic/offline_inference/basic.py)。
> 那个文件原本用的是 `facebook/opt-125m`，我们这一章假设你把它换成 `Qwen/Qwen3-1.7B`，其余完全不变。

读完本章你会得到：

1. 一张**带源码定位**的层层下钻调用栈，方便你在 IDE 里跳转复现。
2. 对 vLLM v1 引擎里 `LLM` / `LLMEngine` / `EngineCore` / `Executor` / `Worker` / `GPUModelRunner` 这一整套**进程模型**的正确心智图。
3. 一张「**用户脚本 → GPU 上权重就绪**」的端到端总图（7.13 节）。

---

## 7.0 先认识链条上的角色

我们会按顺序碰到下面这些类。先打一个「**这一连串名字到底谁是谁**」的预防针——后面就不会迷路了：

| 层 | 类名 | 进程归属 | 文件 |
|---|---|---|---|
| 用户接口 | `LLM` | 用户进程（驱动进程） | `vllm/entrypoints/llm.py` |
| 引擎门面 | `LLMEngine` | 用户进程 | `vllm/v1/engine/llm_engine.py` |
| 跨进程客户端 | `EngineCoreClient`（`InprocClient` / `SyncMPClient`）| 用户进程 | `vllm/v1/engine/core_client.py` |
| 引擎核心 | `EngineCore` | 用户进程（in-proc 模式）或独立子进程 | `vllm/v1/engine/core.py` |
| 执行器（多卡调度） | `Executor`（`UniProcExecutor` / `MultiprocExecutor` / `RayDistributedExecutor`）| 同 EngineCore | `vllm/v1/executor/*.py` |
| Worker 包装器 | `WorkerWrapperBase` | **每张 GPU 一个 Worker 进程** | `vllm/v1/worker/worker_base.py` |
| Worker 本体 | `Worker`（GPU）| Worker 进程 | `vllm/v1/worker/gpu_worker.py` |
| 模型运行器 | `GPUModelRunner` | Worker 进程 | `vllm/v1/worker/gpu/model_runner.py` |
| 模型加载器 | `DefaultModelLoader` | Worker 进程 | `vllm/model_executor/model_loader/default_loader.py`（基类在 `base_loader.py`） |
| 模型类 | `Qwen3ForCausalLM` / `Qwen3Model` | Worker 进程 | `vllm/model_executor/models/qwen3.py` |
| 注册表 | `ModelRegistry` / `_LazyRegisteredModel` | Worker 进程 | `vllm/model_executor/models/registry.py` |

> **进程边界**很关键。前 5 个角色都在你执行 `python basic.py` 的「**驱动进程**」里；从 Worker 开始（取决于执行器是单进程还是多进程）会跨到独立子进程。这一章会把这条「跨进程边界」标得很清楚。

---

## 7.1 第 0 站：用户脚本 `basic.py`

`examples/basic/offline_inference/basic.py` 整个文件就 35 行，关键是这两行：

```4:23:vllm-main/examples/basic/offline_inference/basic.py
from vllm import LLM, SamplingParams

# Sample prompts.
prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]
# Create a sampling params object.
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)


def main():
    # Create an LLM.
    llm = LLM(model="facebook/opt-125m")
    # Generate texts from the prompts.
    # The output is a list of RequestOutput objects
    # that contain the prompt, generated text, and other information.
    outputs = llm.generate(prompts, sampling_params)
```

我们关心的就是 `llm = LLM(model="Qwen/Qwen3-1.7B")` 这一行（把 opt-125m 换掉就够了）。一旦它执行：

> **vLLM 必须做完所有事**：把模型从磁盘读到 GPU、初始化 KV cache、把所有 Worker 进程拉起来，**直到 LLM 实例随时能 `generate`**。

模型加载就在这一行内部发生。我们一站站往下追。

---

## 7.2 第 1 站：`LLM.__init__`

源码：`vllm-main/vllm/entrypoints/llm.py:212`（构造函数）。我们只看跟模型加载相关的几句：

```340:383:vllm-main/vllm/entrypoints/llm.py
        engine_args = EngineArgs(
            model=model,
            runner=runner,
            convert=convert,
            tokenizer=tokenizer,
            ...
            **kwargs,
        )

        log_non_default_args(engine_args)

        self.llm_engine = LLMEngine.from_engine_args(
            engine_args=engine_args, usage_context=UsageContext.LLM_CLASS
        )
```

`LLM.__init__` 做的事简化成两步：

1. 把所有用户传入的关键字参数（`model`、`tensor_parallel_size`、`dtype` 等）打包成一个 `EngineArgs` 对象。`EngineArgs` 只是一个**纯数据容器**，承担参数校验和默认值填充。
2. 调用 `LLMEngine.from_engine_args(engine_args, ...)`——下一站。

> 这里有一个值得记住的细节：`LLM` 类自己**不持有任何模型对象**，它只是把请求转交给 `self.llm_engine`。换句话说，`LLM` 是一层"用户友好"包装，真正的引擎是 `LLMEngine`。

---

## 7.3 第 2 站：`LLMEngine.from_engine_args` & `LLMEngine.__init__`

源码：`vllm-main/vllm/v1/engine/llm_engine.py`。

### 7.3.1 `from_engine_args` —— 把 `EngineArgs` 解析成 `VllmConfig`

```151:177:vllm-main/vllm/v1/engine/llm_engine.py
    @classmethod
    def from_engine_args(
        cls,
        engine_args: EngineArgs,
        usage_context: UsageContext = UsageContext.ENGINE_CONTEXT,
        stat_loggers: list[StatLoggerFactory] | None = None,
        enable_multiprocessing: bool = False,
    ) -> "LLMEngine":
        """Creates an LLM engine from the engine arguments."""

        # Create the engine configs.
        vllm_config = engine_args.create_engine_config(usage_context)
        executor_class = Executor.get_class(vllm_config)

        if envs.VLLM_ENABLE_V1_MULTIPROCESSING:
            logger.debug("Enabling multiprocessing for LLMEngine.")
            enable_multiprocessing = True

        # Create the LLMEngine.
        return cls(
            vllm_config=vllm_config,
            executor_class=executor_class,
            log_stats=not engine_args.disable_log_stats,
            usage_context=usage_context,
            stat_loggers=stat_loggers,
            multiprocess_mode=enable_multiprocessing,
        )
```

四件事：

1. **`engine_args.create_engine_config(...)`**：把扁平的 `EngineArgs` 转成结构化的 `VllmConfig`——一个嵌套着 `ModelConfig`、`ParallelConfig`、`CacheConfig`、`LoadConfig`、`DeviceConfig` 等子配置的大对象。**后面所有阶段都靠它**：
   - `model_config.architectures = ["Qwen3ForCausalLM"]`（从 HF `config.json` 读出）
   - `model_config.model = "/...本地缓存目录..."`
   - `parallel_config.tensor_parallel_size = 1`（默认）
   - `load_config.load_format = "auto"`（默认）
2. **`Executor.get_class(vllm_config)`**：根据 `parallel_config.distributed_executor_backend` 选一个 `Executor` 子类。这里**只是选类，还没实例化**。详见下面 7.3.2 节。
3. **`enable_multiprocessing`**：环境变量 `VLLM_ENABLE_V1_MULTIPROCESSING` 控制 v1 引擎要不要把 `EngineCore` 放到独立子进程跑。**默认开启**。
4. 调 `cls(...)` 进入 `LLMEngine.__init__`。

### 7.3.2 `Executor.get_class` —— `executor_class` 到底是怎么选出来的？

这是一个非常关键的问题：`executor_class` 这个变量从 `from_engine_args` 开始，一路透传到 `LLMEngine.__init__` → `EngineCoreClient.make_client` → `EngineCore.__init__`，最终在 `EngineCore.__init__` 里被**实例化**。我们先搞清楚它是**哪个类**。

源码：`vllm-main/vllm/v1/executor/abstract.py:47`

```47:92:vllm-main/vllm/v1/executor/abstract.py
    @staticmethod
    def get_class(vllm_config: VllmConfig) -> type["Executor"]:
        executor_class: type[Executor]
        parallel_config = vllm_config.parallel_config
        distributed_executor_backend = parallel_config.distributed_executor_backend
        if isinstance(distributed_executor_backend, type):
            ...
            executor_class = distributed_executor_backend
        elif distributed_executor_backend == "ray":
            ...
            executor_class = RayDistributedExecutor
        elif distributed_executor_backend == "mp":
            from vllm.v1.executor.multiproc_executor import MultiprocExecutor
            executor_class = MultiprocExecutor
        elif distributed_executor_backend == "uni":
            from vllm.v1.executor.uniproc_executor import UniProcExecutor
            executor_class = UniProcExecutor
        elif distributed_executor_backend == "external_launcher":
            executor_class = ExecutorWithExternalLauncher
        elif isinstance(distributed_executor_backend, str):
            executor_class = resolve_obj_by_qualname(distributed_executor_backend)
        ...
        return executor_class
```

逻辑就是一张映射表：

| `distributed_executor_backend` 的值 | 返回的 `executor_class` | 什么时候走这条 |
|---|---|---|
| `"uni"` | `UniProcExecutor` | **单 GPU（`world_size == 1`）** |
| `"mp"` | `MultiprocExecutor` | **多 GPU、单机多卡（`world_size > 1`）** |
| `"ray"` | `RayDistributedExecutor` | 多机多卡 / Ray 环境 |
| `"external_launcher"` | `ExecutorWithExternalLauncher` | torchrun 启动 |
| 一个 `type` 对象 | 直接用 | 用户自定义 Executor 子类 |
| 其他字符串 | `resolve_obj_by_qualname(...)` | 用户传全限定名 |

**那 `distributed_executor_backend` 的默认值又是怎么确定的？** 答案在 `ParallelConfig.__post_init__` 里（`vllm/config/parallel.py:794~839`）：

```python
# 多 GPU 时的默认选择逻辑
if self.distributed_executor_backend is None and self.world_size_across_dp > 1:
    backend = "mp"    # 默认用多进程
    # ... 一系列特殊情况判断（TPU、多机、Ray placement group 等）
    self.distributed_executor_backend = backend

# 单 GPU 时的默认值
if self.distributed_executor_backend is None and self.world_size == 1:
    self.distributed_executor_backend = "uni"
```

所以对于我们的 `basic.py` 示例（`tensor_parallel_size=1`，单 GPU）：

> **`executor_class` = `UniProcExecutor`**

这个类对象会被原封不动地透传到 `EngineCore.__init__` 的 `self.model_executor = executor_class(vllm_config)` 那一行。

### 7.3.3 `LLMEngine.__init__` —— 构造引擎核心客户端（`executor_class` 的透传）

```50:132:vllm-main/vllm/v1/engine/llm_engine.py
    def __init__(
        self,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        log_stats: bool,
        ...
        multiprocess_mode: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        ...
        # EngineCore (gets EngineCoreRequests and gives EngineCoreOutputs)
        self.engine_core = EngineCoreClient.make_client(
            multiprocess_mode=multiprocess_mode,
            asyncio_mode=False,
            vllm_config=vllm_config,
            executor_class=executor_class,   # ← 注意：原封不动往下传
            log_stats=self.log_stats,
        )
```

注意 `executor_class` 参数的类型标注是 `type[Executor]`——它是一个**类对象**（不是实例），在 7.3.2 节已经由 `Executor.get_class(vllm_config)` 选好了（单 GPU 就是 `UniProcExecutor`）。`LLMEngine.__init__` 自己**不使用也不实例化**这个类，而是把它原封不动地传给 `EngineCoreClient.make_client()`，后者再透传给 `EngineCore.__init__()`——**真正的实例化发生在 7.5 节的 `EngineCore.__init__` 里**。

这里最关键的一行是 `EngineCoreClient.make_client(...)`。它返回的是**「能跨进程调 EngineCore」的客户端对象**。下一站要看的就是它。

---

## 7.4 第 3 站：`EngineCoreClient.make_client`

源码：`vllm-main/vllm/v1/engine/core_client.py:81`

```81:103:vllm-main/vllm/v1/engine/core_client.py
    @staticmethod
    def make_client(
        multiprocess_mode: bool,
        asyncio_mode: bool,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        log_stats: bool,
    ) -> "EngineCoreClient":
        # TODO: support this for debugging purposes.
        if asyncio_mode and not multiprocess_mode:
            raise NotImplementedError(
                "Running EngineCore in asyncio without multiprocessing "
                "is not currently supported."
            )

        if multiprocess_mode and asyncio_mode:
            return EngineCoreClient.make_async_mp_client(
                vllm_config, executor_class, log_stats
            )

        if multiprocess_mode and not asyncio_mode:
            return SyncMPClient(vllm_config, executor_class, log_stats)

        return InprocClient(vllm_config, executor_class, log_stats)
```

三种返回：

| 返回类型 | 触发条件 | 含义 |
|---|---|---|
| `InprocClient` | `multiprocess_mode=False` | `EngineCore` 在**当前进程**里同步跑。`LLM` 的 `generate` 就是简单地循环调 `engine_core.step()` |
| `SyncMPClient` | `multiprocess_mode=True`, `asyncio_mode=False` | `EngineCore` 在**独立子进程**跑，主进程通过 ZeroMQ 发请求、收输出 |
| `AsyncMPClient` 系列 | 都为 True | 给 `AsyncLLMEngine`（在线服务）用 |

`basic.py` 的离线推理路径走的是 **`SyncMPClient`**（默认开启了 v1 多进程）。

> **不管走哪一条**，最终都会构造一个 `EngineCore` 对象——只是 `EngineCore` 到底在主进程还是子进程里实例化而已。下面我们以「在某个进程里实例化 `EngineCore(...)`」为准描述，**两条路径在这一刻完全一样**。

`InprocClient` 的代码就特别清楚地说明这一点：

```274:285:vllm-main/vllm/v1/engine/core_client.py
class InprocClient(EngineCoreClient):
    """
    InprocClient: client for in-process EngineCore. Intended
    for use in LLMEngine for V0-style add_request() and step()
        EngineCore setup in this process (no busy loop).

        * pushes EngineCoreRequest directly into the EngineCore
        * pulls EngineCoreOutputs by stepping the EngineCore
    """

    def __init__(self, *args, **kwargs):
        self.engine_core = EngineCore(*args, **kwargs)
```

`SyncMPClient` 内部则会 `fork` 一个子进程并在其中实例化 `EngineCore`，这部分通信细节我们这一章不展开（参考姊妹教程 `2_vLLM 核心组件-引擎模块和流式执行/`）。

---

## 7.5 第 4 站：`EngineCore.__init__` —— 真正的引擎核心

源码：`vllm-main/vllm/v1/engine/core.py:91`

```91:128:vllm-main/vllm/v1/engine/core.py
class EngineCore:
    """Inner loop of vLLM's Engine."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        log_stats: bool,
        ...
    ):
        # plugins need to be loaded at the engine/scheduler level too
        from vllm.plugins import load_general_plugins

        load_general_plugins()

        self.vllm_config = vllm_config
        ...
        self.log_stats = log_stats

        # Setup Model.
        self.model_executor = executor_class(vllm_config)
        ...
        # Setup KV Caches and update CacheConfig after profiling.
        kv_cache_config = self._initialize_kv_caches(vllm_config)
```

这一段的「**Setup Model**」就一行：

```python
self.model_executor = executor_class(vllm_config)
```

### 这一行到底调用了什么代码？

在 7.3.2 节我们已经知道，对于单 GPU 场景，`executor_class` 就是 `UniProcExecutor`。所以这一行等价于：

```python
self.model_executor = UniProcExecutor(vllm_config)
```

但 `UniProcExecutor` 自己**没有定义 `__init__`**！它继承自 `Executor`（`vllm/v1/executor/abstract.py`），Python 的 MRO（方法解析顺序）会走到**父类** `Executor.__init__`：

```94:112:vllm-main/vllm/v1/executor/abstract.py
    @instrument(span_name="Executor init")
    def __init__(
        self,
        vllm_config: VllmConfig,
    ) -> None:
        self.vllm_config = vllm_config
        ...
        self._init_executor()       # ← 关键：调用子类重写的抽象方法
        self.is_sleeping = False
        ...
```

`Executor.__init__` 做完 config 赋值后，立即调用 `self._init_executor()`。由于 `self` 的实际类型是 `UniProcExecutor`，Python 多态机制会调用 `UniProcExecutor._init_executor()`（`vllm/v1/executor/uniproc_executor.py:27`），正是这个方法里创建 Worker 并触发模型加载。

**完整的调用展开**（以单 GPU 为例）：

```
executor_class(vllm_config)
  ↓ 即 UniProcExecutor(vllm_config)
  ↓ 走父类 Executor.__init__(vllm_config)        ← abstract.py:94
      ├── 把 vllm_config 中的各个子 config 赋值到 self
      └── self._init_executor()                    ← 多态，走子类实现
            ↓ UniProcExecutor._init_executor()     ← uniproc_executor.py:27
                ├── self.driver_worker = WorkerWrapperBase(rpc_rank=0)
                ├── self.driver_worker.init_worker(all_kwargs=[kwargs])
                │     └── self.worker = Worker(**kwargs)
                ├── self.driver_worker.init_device()
                │     └── Worker.init_device()  → 设 GPU + 构造 GPUModelRunner
                └── self.driver_worker.load_model()
                      └── Worker.load_model()   → GPUModelRunner.load_model()
                            └── DefaultModelLoader.load_model()
                                  ├── initialize_model()   ← 骨架实例化
                                  └── load_weights()       ← 权重灌入 GPU
```

> **如果是多 GPU 场景**（`executor_class = MultiprocExecutor`），同样走 `Executor.__init__` → `self._init_executor()`，只不过多态分发到的是 `MultiprocExecutor._init_executor()`（`multiproc_executor.py:109`），它会 fork N 个子进程，每个子进程内部各自走一遍 `Worker.load_model()`。

这一行**触发**了：

- `Executor.__init__()` →
- `Executor._init_executor()`（多态到子类实现） → 创建 Worker（进程） →
- 每个 Worker 内部调 `Worker.load_model()` →
- 一直到 `Qwen3ForCausalLM.load_weights()` 把权重写到 GPU。

也就是说，**「模型加载」这件事完全发生在 `executor_class(vllm_config)` 这一句调用栈里**——其余 `EngineCore.__init__` 后续的代码（KV cache 配置、Scheduler 构造、Hash 函数初始化等）都是模型加载完之后才执行的。

> 这就是为什么前面 6 章我们能从 `Worker.load_model()` 切入而不需要 `EngineCore`——因为模型加载这件事在调用栈上是 `executor_class(vllm_config)` 的一个**严格嵌套**子调用。

---

## 7.6 第 5 站：`Executor.__init__` & `_init_executor`

源码：`vllm-main/vllm/v1/executor/abstract.py:94`

```94:116:vllm-main/vllm/v1/executor/abstract.py
    @instrument(span_name="Executor init")
    def __init__(
        self,
        vllm_config: VllmConfig,
    ) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.load_config = vllm_config.load_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.device_config = vllm_config.device_config
        self.speculative_config = vllm_config.speculative_config
        self.observability_config = vllm_config.observability_config
        self._init_executor()
        self.is_sleeping = False
        self.sleeping_tags: set[str] = set()
        self.kv_output_aggregator: KVOutputAggregator | None = None

    @abstractmethod
    def _init_executor(self) -> None:
        raise NotImplementedError
```

基类的 `__init__` 只是把各种 config 摊到自身字段上，然后**立即调用** `_init_executor()`——这是子类必须实现的抽象方法。下一站要看的就是子类版本。

`Executor.get_class` 怎么选子类的，已经在 7.3.1 节看过：单 GPU 默认 `UniProcExecutor`，多 GPU 默认 `MultiprocExecutor`。我们用 **TP=1（单 GPU）** 的最简单路径串一遍——多 GPU 路径在 7.6.2 节简述。

### 7.6.1 单 GPU：`UniProcExecutor._init_executor`

源码：`vllm-main/vllm/v1/executor/uniproc_executor.py:27`

```27:53:vllm-main/vllm/v1/executor/uniproc_executor.py
class UniProcExecutor(Executor):
    def _init_executor(self) -> None:
        """Initialize the worker and load the model."""
        self.driver_worker = WorkerWrapperBase(rpc_rank=0)
        distributed_init_method, rank, local_rank = self._distributed_args()
        kwargs = dict(
            vllm_config=self.vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=True,
            shared_worker_lock=Lock(),
        )

        self.async_output_thread: ThreadPoolExecutor | None = None
        if self.max_concurrent_batches > 1:
            self.async_output_thread = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="WorkerAsyncOutput"
            )

        self.driver_worker.init_worker(all_kwargs=[kwargs])
        self.driver_worker.init_device()

        if envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
            self.driver_worker.elastic_ep_execute("load_model")
        else:
            self.driver_worker.load_model()
        current_platform.update_block_size_for_backend(self.vllm_config)
```

这段代码就是「**模型加载**」整条链路的中心枢纽：

| 行 | 作用 |
|---|---|
| `self.driver_worker = WorkerWrapperBase(rpc_rank=0)` | 创建一个**空壳** Worker 包装器（只记 `rpc_rank=0`，还没真正实例化 `Worker`） |
| `kwargs = dict(...)` | 准备好要传给 `Worker.__init__` 的关键字参数 |
| `self.driver_worker.init_worker(all_kwargs=[kwargs])` | 实例化真正的 `Worker`（**第 6 站**） |
| `self.driver_worker.init_device()` | 初始化 GPU 设备 + 构造 `GPUModelRunner`（**第 7 站**） |
| `self.driver_worker.load_model()` | **正式触发模型加载**（第 1 章入口处的那一句） |

> 注意：在 `UniProcExecutor` 里，"Worker" **就在当前进程里**——没有 fork、没有跨进程通信。所以单 GPU 推理完全不存在第 1 章 §1.1 图里的 RPC 链路，那条链路是 `MultiprocExecutor` 才有的。

### 7.6.2 多 GPU：`MultiprocExecutor._init_executor`（简述）

源码：`vllm-main/vllm/v1/executor/multiproc_executor.py:109`。

`MultiprocExecutor` 的 `_init_executor` 做的事比 `UniProcExecutor` 多得多——核心是：

1. 准备 ZeroMQ MessageQueue 用于跨进程下发 `SchedulerOutput`。
2. 用 `multiprocessing` 的 `get_mp_context()` 给每张 GPU **fork 一个子进程**（`WorkerProc`），传入 `vllm_config / local_rank / global_rank / distributed_init_method` 等参数。
3. 子进程一启动就在自己的 `__init__` 里做：

```617:619:vllm-main/vllm/v1/executor/multiproc_executor.py
        if envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH:
            self.worker.elastic_ep_execute("load_model")
        else:
            self.worker.load_model()
```

也就是**每个 Worker 子进程都自己调一遍 `load_model()`**——和 `UniProcExecutor` 调一次完全等价，只不过同时发生在 N 个进程里。

> **核心思想是一致的**：不管是 `UniProcExecutor` 一进程独跑，还是 `MultiprocExecutor` N 进程并跑，每个 Worker 都按第 1 章描述的那条链路走完模型加载，互不打扰。区别只是「调用 `Worker.load_model()` 的代码上下文」是同进程函数调用，还是子进程启动时自调。

---

## 7.7 第 6 站：`WorkerWrapperBase.init_worker` —— 构造 `Worker`

源码：`vllm-main/vllm/v1/worker/worker_base.py:222`

```222:305:vllm-main/vllm/v1/worker/worker_base.py
    @instrument(span_name="Worker init")
    def init_worker(self, all_kwargs: list[dict[str, Any]]) -> None:
        """
        Here we inject some common logic before initializing the worker.
        Arguments are passed to the worker class constructor.
        """
        kwargs = all_kwargs[self.rpc_rank]

        vllm_config: VllmConfig | None = kwargs.get("vllm_config")
        ...
        self.vllm_config = vllm_config
        ...
        parallel_config = vllm_config.parallel_config
        if isinstance(parallel_config.worker_cls, str):
            worker_class: type[WorkerBase] = resolve_obj_by_qualname(
                parallel_config.worker_cls
            )
        ...
        with set_current_vllm_config(self.vllm_config):
            # To make vLLM config available during worker initialization
            self.worker = worker_class(**kwargs)
```

关键三步：

1. **从 `all_kwargs` 里挑出本 rank 的参数**（`all_kwargs[self.rpc_rank]`）。`UniProcExecutor` 只传 1 份；`MultiprocExecutor` 在每个子进程里只看自己那一份。
2. **解析 `parallel_config.worker_cls`**：这是一个**字符串**（如 `"vllm.v1.worker.gpu_worker.Worker"`），通过 `resolve_obj_by_qualname` 动态 import 拿到 `Worker` 这个类。
3. **实例化**：`self.worker = worker_class(**kwargs)`，相当于 `Worker(vllm_config=..., local_rank=..., rank=..., ...)`，进入 `Worker.__init__`。

> 用字符串做路径懒加载是 vLLM 的一贯风格——这和第 2 章讲的 `_LazyRegisteredModel` 思路一模一样：**避免在主进程提前 import GPU 相关代码触发 CUDA 初始化**。

`Worker.__init__` 本身不复杂，源码 `vllm-main/vllm/v1/worker/gpu_worker.py:105` 主要做：

- 调用 `WorkerBase.__init__` 把所有 config 摊到 `self`
- 设 float32 matmul 精度
- 创建一些辅助对象（`ElasticEPScalingExecutor`、`WeightTransferEngine` 等）
- **此时还没创建 `GPUModelRunner`**——这要等 `init_device()` 才发生

---

## 7.8 第 7 站：`Worker.init_device` —— 进 GPU + 创建 `GPUModelRunner`

源码：`vllm-main/vllm/v1/worker/gpu_worker.py:219`

```219:310:vllm-main/vllm/v1/worker/gpu_worker.py
    @instrument(span_name="Init device")
    def init_device(self):
        if self.device_config.device_type == "cuda":
            ...
            self.device = torch.device(f"cuda:{self.local_rank}")
            torch.accelerator.set_device_index(self.device)
            ...
            # Initialize the distributed environment BEFORE taking
            # memory snapshot
            init_worker_distributed_environment(
                self.vllm_config,
                self.rank,
                self.distributed_init_method,
                self.local_rank,
                current_platform.dist_backend,
            )
            ...
            # take current memory snapshot
            self.init_snapshot = init_snapshot = MemorySnapshot(device=self.device)
            ...
        else:
            raise RuntimeError(f"Not support device type: {self.device_config.device}")
        ...
        # Construct the model runner
        if self.use_v2_model_runner:
            from vllm.v1.worker.gpu.model_runner import (
                GPUModelRunner as GPUModelRunnerV2,
            )
            ...
            self.model_runner: GPUModelRunner = GPUModelRunnerV2(  # type: ignore
                self.vllm_config, self.device
            )
        else:
            from vllm.v1.worker.gpu_model_runner import (
                GPUModelRunner as GPUModelRunnerV1,
            )

            self.model_runner = GPUModelRunnerV1(self.vllm_config, self.device)
```

主要做四件事：

1. **设当前 GPU**：`self.device = torch.device(f"cuda:{self.local_rank}")`，并把当前线程绑到这张卡。
2. **初始化分布式环境**：`init_worker_distributed_environment(...)` 内部会做 `torch.distributed.init_process_group(backend="nccl", ...)`，把 N 个 Worker 进程组成 NCCL group——TP/PP 通信走这个组。
3. **拍一张 GPU 内存基线快照**：`MemorySnapshot(device=self.device)`，后面用来精确统计「模型权重占了多少显存」。
4. **构造 `GPUModelRunner`**：**这是关键一步**。注意 `self.use_v2_model_runner` 这个分支（受环境变量 `VLLM_USE_V2_MODEL_RUNNER` 控制）——前面 6 章我们引用的是 V2 版本（`vllm/v1/worker/gpu/model_runner.py`），生产路径走 V1 时引用的是 `vllm/v1/worker/gpu_model_runner.py`。**两份文件的 `load_model` 流程完全一致**，可以视作同一个东西。

> 此时 `Worker` 已经持有 `self.model_runner: GPUModelRunner`，但 `GPUModelRunner` 内部的 `self.model` 还是 `None`——下一步 `Worker.load_model()` 才填进去。

---

## 7.9 第 8 站：`Worker.load_model` —— 第 1 章的入口

源码：`vllm-main/vllm/v1/worker/gpu_worker.py:318`

```316:323:vllm-main/vllm/v1/worker/gpu_worker.py
    # FIXME(youkaichao & ywang96): Use TorchDispatchMode instead of memory pool
    # to hijack tensor allocation.
    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        with (
            self._maybe_get_memory_pool_context(tag="weights"),
            set_current_vllm_config(self.vllm_config),
        ):
            self.model_runner.load_model(load_dummy_weights=load_dummy_weights)
```

> 这就是我们在[第 1 章 §1.2](./01_load_model_overview.md#12-第一站workerload_model) 看过的那段代码！**前面 7 站的全部工作，就是为了让代码执行到这一行**。

进入这一行后，所有事情都在第 1~6 章里详细讲过了。下面我们再用「调用栈视角」把它从这里到末端**完整列一遍**，每一步都给出文件和章节链接，方便你跳转。

---

## 7.10 第 9 站：`GPUModelRunner.load_model`

源码：`vllm-main/vllm/v1/worker/gpu/model_runner.py:261`

```261:294:vllm-main/vllm/v1/worker/gpu/model_runner.py
    def load_model(self, load_dummy_weights: bool = False, *args, **kwargs) -> None:
        time_before_load = time.perf_counter()
        if load_dummy_weights:
            self.load_config.load_format = "dummy"
        self.eplb.prepare_load()
        eplb_models_added = False
        with DeviceMemoryProfiler() as m:
            model_loader = get_model_loader(self.vllm_config.load_config)
            logger.info("Loading model from scratch...")

            self.model = model_loader.load_model(
                vllm_config=self.vllm_config, model_config=self.vllm_config.model_config
            )
```

两个动作：

1. **`get_model_loader(self.vllm_config.load_config)`** → 默认得到 `DefaultModelLoader` 实例
2. **`model_loader.load_model(vllm_config, model_config)`** → 进 `BaseModelLoader.load_model`

详见 [`01_load_model_overview.md` §1.3](./01_load_model_overview.md#13-第二站gpumodelrunnerload_model)。

---

## 7.11 第 10 站：`DefaultModelLoader.load_model`（实际在父类 `BaseModelLoader`）

源码：`vllm-main/vllm/model_executor/model_loader/base_loader.py:42`

这一站是「模型加载总剧本」：

```python
with set_default_torch_dtype(model_config.dtype):
    with target_device:
        model = initialize_model(...)         # 子站 A：构造骨架
    self.load_weights(model, model_config)    # 子站 B：灌权重
    process_weights_after_loading(...)        # 量化等后处理
return model.eval()
```

完整代码 + 逐句解释见 [`01_load_model_overview.md` §1.4](./01_load_model_overview.md#14-第三站defaultmodelloaderload_model)。

---

## 7.12 第 11 站：分两支——「骨架」与「权重」

到这里链路一分为二，分别对应前几章的两条主线。我们把每个子节点都列出对应的章节链接。

### 子站 A：`initialize_model` —— 把 `Qwen3ForCausalLM` 实例化

入口：`vllm-main/vllm/model_executor/model_loader/utils.py:40`

调用链：

```
initialize_model(vllm_config, model_config, prefix="")
  │
  ├── get_model_architecture(model_config)
  │     └── ModelRegistry.resolve_model_cls(["Qwen3ForCausalLM"], model_config)
  │           └── self._try_load_model_cls("Qwen3ForCausalLM")
  │                 └── _LazyRegisteredModel.load_model_cls()
  │                       ├── importlib.import_module("vllm.model_executor.models.qwen3")  ← 真正 import
  │                       └── return getattr(mod, "Qwen3ForCausalLM")     ← 拿到类对象
  │
  └── with set_current_vllm_config(vllm_config):
        model = Qwen3ForCausalLM(vllm_config=..., prefix="")               ← 实例化
              │
              ├── self.model = Qwen3Model(vllm_config=..., prefix="model")
              │     │
              │     ├── self.embed_tokens = VocabParallelEmbedding(...)
              │     ├── self.layers = make_layers(num_hidden_layers, lambda prefix: Qwen3DecoderLayer(...))
              │     │     for i in range(num_hidden_layers):
              │     │         layers[i] = Qwen3DecoderLayer(prefix=f"model.layers.{i}")
              │     │             ├── self_attn = Qwen3Attention(...)
              │     │             │     ├── qkv_proj = QKVParallelLinear(...)         ← 融合 q/k/v
              │     │             │     ├── o_proj  = RowParallelLinear(...)
              │     │             │     ├── rotary_emb = get_rope(...)
              │     │             │     ├── attn   = Attention(...)
              │     │             │     ├── q_norm = RMSNorm(head_dim)
              │     │             │     └── k_norm = RMSNorm(head_dim)
              │     │             ├── mlp = Qwen3MLP(...)
              │     │             │     ├── gate_up_proj = MergedColumnParallelLinear(...)  ← 融合 gate/up
              │     │             │     └── down_proj    = RowParallelLinear(...)
              │     │             ├── input_layernorm          = RMSNorm(...)
              │     │             └── post_attention_layernorm = RMSNorm(...)
              │     └── self.norm = RMSNorm(...)
              │
              └── self.lm_head = ParallelLMHead(...)
```

每一段都在以下章节里详细讲过：

- 注册表 / `_LazyRegisteredModel` / `resolve_model_cls` —— [`02_model_registry.md`](./02_model_registry.md)
- `initialize_model` 完整源码 + 新式模型类约定 —— [`03_initialize_model.md` §3.1](./03_initialize_model.md#31-initialize_model-总览)
- `Qwen3ForCausalLM` 与 `Qwen3Model` 的双层结构 —— [`03_initialize_model.md` §3.2~§3.3](./03_initialize_model.md#32-看一个真实的新式模型-qwen3forcausallm)
- TP 友好算子 (`QKVParallelLinear` / `RowParallelLinear` / `VocabParallelEmbedding`) —— [`03_initialize_model.md` §3.4](./03_initialize_model.md#34-vllm-的-tp-友好算子是怎么回事)

> **此时模型的样子**：所有 `nn.Module` 子模块都构造好了，所有 `Parameter` 张量在 GPU 上分配好了空间，张量上挂好了 `weight_loader` / `output_dim` 等属性，但**张量值是垃圾**——等待子站 B。

### 子站 B：`load_weights` —— 把磁盘权重灌进骨架

入口：`vllm-main/vllm/model_executor/model_loader/default_loader.py:367`

调用链：

```
DefaultModelLoader.load_weights(model, model_config)
  │
  ├── weights_to_load = {name for name, _ in model.named_parameters()}    ← 期望清单
  │
  ├── self.get_all_weights(model_config, model)
  │     └── self._get_weights_iterator(primary_weights)
  │           └── safetensors_weights_iterator(hf_weights_files, ...)
  │                 ⤷ yield ("model.embed_tokens.weight", <CPU tensor>)
  │                 ⤷ yield ("model.layers.0.self_attn.q_proj.weight", <CPU tensor>)
  │                 ⤷ yield ("model.layers.0.self_attn.k_proj.weight", <CPU tensor>)
  │                 ⤷ yield ("model.layers.0.self_attn.v_proj.weight", <CPU tensor>)
  │                 ⤷ ...
  │
  ├── model.load_weights(weights_iter)             ← 进 Qwen3ForCausalLM.load_weights
  │     └── AutoWeightsLoader(self).load_weights(weights_iter)
  │           └── 按 "." 分发到子模块
  │                 └── 最终落到 Qwen2Model.load_weights        （Qwen3Model 继承自 Qwen2Model）
  │                       │
  │                       │  for (name, loaded_weight) in weights:
  │                       │      ├── 跳过 inv_freq 等无用张量
  │                       │      │
  │                       │      ├── 路径 A：融合权重（命中 stacked_params_mapping）
  │                       │      │     ├── name = name.replace("q_proj", "qkv_proj")
  │                       │      │     ├── param = params_dict[name]
  │                       │      │     └── param.weight_loader(param, loaded_weight, shard_id="q")
  │                       │      │           │
  │                       │      │           └── QKVParallelLinear.weight_loader
  │                       │      │                  ├── 算 shard_offset / shard_size
  │                       │      │                  ├── param_data.narrow(...) 切出写入位置
  │                       │      │                  ├── loaded_weight.narrow(...) 切出读取位置
  │                       │      │                  └── param_data.copy_(loaded_weight)  ← CPU→GPU 拷贝
  │                       │      │
  │                       │      └── 路径 B：普通权重
  │                       │            ├── param = params_dict[name]
  │                       │            └── param.weight_loader(param, loaded_weight)
  │                       │                  └── default_weight_loader 或 row/column 切分版本
  │                       │
  │                       └── return loaded_params: set[str]
  │
  └── 校验：weights_not_loaded = weights_to_load - loaded_weights
      如果非空 → ValueError
```

每一段都在以下章节详细讲过：

- `get_all_weights` / `safetensors_weights_iterator` —— [`04_weight_loading.md` §4.2](./04_weight_loading.md#42-权重源get_all_weights--safetensors_weights_iterator)
- `Qwen3ForCausalLM.load_weights` + `AutoWeightsLoader` —— [`04_weight_loading.md` §4.3](./04_weight_loading.md#43-模型自己的-load_weights调度入口)
- `Qwen2Model.load_weights` 主循环 + `stacked_params_mapping` —— [`04_weight_loading.md` §4.4](./04_weight_loading.md#44-真正干活的-qwen2modelload_weights重点)
- `QKVParallelLinear.weight_loader` 内部融合 + TP 切分数学 —— [`04_weight_loading.md` §4.5](./04_weight_loading.md#45-融合算子的内部qkvparallellinearweight_loader)
- `default_weight_loader` 兜底 —— [`04_weight_loading.md` §4.6](./04_weight_loading.md#46-普通权重的加载default_weight_loader)

---

## 7.13 全景图：从 `basic.py` 到 GPU 上权重就绪

下面这张图把前面所有站点串成**一条完整调用栈**，左侧标注**进程归属**：

```
═══════════════════════════════════════════════════════════════════════════════════
                               用户/驱动进程
═══════════════════════════════════════════════════════════════════════════════════

[basic.py]
  llm = LLM(model="Qwen/Qwen3-1.7B")
        │
        ▼
  LLM.__init__ [vllm/entrypoints/llm.py:212]
        │
        │  engine_args = EngineArgs(...)
        │  self.llm_engine = LLMEngine.from_engine_args(engine_args, ...)
        ▼
  LLMEngine.from_engine_args [vllm/v1/engine/llm_engine.py:152]
        │
        │  vllm_config = engine_args.create_engine_config(...)
        │  executor_class = Executor.get_class(vllm_config)
        │     ↓ 读 parallel_config.distributed_executor_backend
        │     ↓ 单GPU → "uni" → UniProcExecutor
        │     ↓ 多GPU → "mp"  → MultiprocExecutor
        │  return cls(vllm_config, executor_class, ...)
        ▼
  LLMEngine.__init__ [vllm/v1/engine/llm_engine.py:50]
        │
        │  # executor_class 原封不动透传
        │  self.engine_core = EngineCoreClient.make_client(
        │      multiprocess_mode=True, asyncio_mode=False,
        │      vllm_config, executor_class, ...
        │  )
        ▼
  EngineCoreClient.make_client [vllm/v1/engine/core_client.py:81]
        │
        │  multiprocess=True → SyncMPClient(...)
        │  multiprocess=False → InprocClient(...)
        │  （以下以 InprocClient 为例，SyncMPClient 只是把 EngineCore fork 到子进程）
        ▼
  InprocClient.__init__ [vllm/v1/engine/core_client.py:284]
        │
        │  self.engine_core = EngineCore(vllm_config, executor_class, ...)
        ▼
  EngineCore.__init__ [vllm/v1/engine/core.py:91]
        │
        │  self.model_executor = executor_class(vllm_config)
        │  ↓ 即 UniProcExecutor(vllm_config)（单GPU场景）
        │  ↓ UniProcExecutor 没有 __init__，走父类
        ▼
  Executor.__init__ [vllm/v1/executor/abstract.py:94]
        │
        │  ...摊 config 到 self...
        │  self._init_executor()  ← 多态：走 UniProcExecutor 的实现
        ▼
  UniProcExecutor._init_executor [vllm/v1/executor/uniproc_executor.py:27]
        │
        │  self.driver_worker = WorkerWrapperBase(rpc_rank=0)
        │  self.driver_worker.init_worker(all_kwargs=[kwargs])
        │  self.driver_worker.init_device()
        │  self.driver_worker.load_model()           ← 引爆点

═══════════════════════════════════════════════════════════════════════════════════
                              （单 GPU 时仍在同一进程；
                                多 GPU 时这里开始每张卡一个 Worker 子进程）
═══════════════════════════════════════════════════════════════════════════════════

        ▼
  WorkerWrapperBase.init_worker                        vllm/v1/worker/worker_base.py:222
        │
        │  worker_class = resolve_obj_by_qualname(parallel_config.worker_cls)
        │  self.worker = worker_class(**kwargs)      ← 实例化 Worker
        ▼
  Worker.__init__                                      vllm/v1/worker/gpu_worker.py:105
        │
        │  super().__init__(...)
        │  ...其他辅助对象...
        ▼
  Worker.init_device                                   vllm/v1/worker/gpu_worker.py:219
        │
        │  self.device = torch.device(f"cuda:{local_rank}")
        │  init_worker_distributed_environment(...)   ← NCCL group 建好
        │  self.model_runner = GPUModelRunner(vllm_config, self.device)
        ▼
  Worker.load_model                                    vllm/v1/worker/gpu_worker.py:318
        │  ★ 第 1 章入口
        │  self.model_runner.load_model(...)
        ▼
  GPUModelRunner.load_model                            vllm/v1/worker/gpu/model_runner.py:261
        │
        │  model_loader = get_model_loader(self.vllm_config.load_config)   ← 默认 DefaultModelLoader
        │  self.model = model_loader.load_model(vllm_config, model_config)
        ▼
  DefaultModelLoader.load_model                        vllm/model_executor/model_loader/base_loader.py:42
        │  （定义在父类 BaseModelLoader 上）
        │
        ├── with set_default_torch_dtype(dtype):
        │   with target_device:
        │
        ├── ┌──────────────────────────────────────────────────────────────────────┐
        │   │ A. initialize_model(vllm_config, model_config, prefix="")            │
        │   │    ├── get_model_architecture(model_config)                          │
        │   │    │     └── ModelRegistry.resolve_model_cls(["Qwen3ForCausalLM"])    │
        │   │    │           └── _LazyRegisteredModel.load_model_cls()             │
        │   │    │                 ├── importlib.import_module(                    │
        │   │    │                 │     "vllm.model_executor.models.qwen3")       │
        │   │    │                 └── getattr(mod, "Qwen3ForCausalLM")            │
        │   │    │                                                                  │
        │   │    └── with set_current_vllm_config(vllm_config):                    │
        │   │          model = Qwen3ForCausalLM(vllm_config=..., prefix="")        │
        │   │            ├── self.model = Qwen3Model(...)                          │
        │   │            │     ├── embed_tokens = VocabParallelEmbedding(...)      │
        │   │            │     ├── layers = ModuleList[Qwen3DecoderLayer × N]      │
        │   │            │     │     ├── self_attn:                                │
        │   │            │     │     │     ├── qkv_proj = QKVParallelLinear        │
        │   │            │     │     │     └── o_proj   = RowParallelLinear        │
        │   │            │     │     ├── mlp:                                       │
        │   │            │     │     │     ├── gate_up_proj = MergedColumn..       │
        │   │            │     │     │     └── down_proj    = RowParallelLinear    │
        │   │            │     │     └── *_layernorm = RMSNorm                     │
        │   │            │     └── norm = RMSNorm                                  │
        │   │            └── lm_head = ParallelLMHead                              │
        │   │                                                                       │
        │   │    此时：参数张量都在 GPU 上分配，但值是垃圾                            │
        │   └──────────────────────────────────────────────────────────────────────┘
        │
        ├── ┌──────────────────────────────────────────────────────────────────────┐
        │   │ B. self.load_weights(model, model_config)                            │
        │   │    ├── weights_to_load = {name for name, _ in model.named_parameters()}│
        │   │    ├── weights_iter = self.get_all_weights(model_config, model)      │
        │   │    │     └── safetensors_weights_iterator(hf_weights_files, ...)     │
        │   │    │           ⤷ yield (name, CPU tensor)                            │
        │   │    │                                                                  │
        │   │    ├── loaded_weights = model.load_weights(weights_iter)             │
        │   │    │     └── Qwen3ForCausalLM.load_weights                           │
        │   │    │           └── AutoWeightsLoader(self).load_weights(...)         │
        │   │    │                 └── Qwen2Model.load_weights                     │
        │   │    │                       for (name, w) in weights:                 │
        │   │    │                           if 命中 stacked_params_mapping:       │
        │   │    │                               name = name.replace(...)          │
        │   │    │                               param.weight_loader(param, w,     │
        │   │    │                                                   shard_id)     │
        │   │    │                                 └── QKVParallelLinear           │
        │   │    │                                       .weight_loader            │
        │   │    │                                       └── param.data.copy_(...) │
        │   │    │                           else:                                 │
        │   │    │                               param.weight_loader(param, w)    │
        │   │    │                                 └── default_weight_loader       │
        │   │    │                                       └── param.data.copy_(w)   │
        │   │    │                       return loaded_params                      │
        │   │    │                                                                  │
        │   │    └── 校验：weights_to_load - loaded_weights == ∅?  否 → ValueError │
        │   └──────────────────────────────────────────────────────────────────────┘
        │
        ├── process_weights_after_loading(...)        ← 量化等后处理
        │
        ▼
  return model.eval()
        │
        ▼
  Worker 状态：模型 + 权重已就绪，等待 EngineCore 后续的 KV cache 初始化与请求调度
```

---

## 7.14 三个常见问题

### Q1：`basic.py` 一行 `LLM(...)` 真的会做完所有这些事？

**会**。`LLM.__init__` 是**同步的**——这一行返回时，Worker 已经把模型权重灌到 GPU 上、KV cache 也已分配、Scheduler 也已就绪。所以你能看到 `LLM(...)` 这一行可能要花 10~60 秒（取决于模型大小、磁盘带宽、是否首次需要从 HF 下载）。

后续 `llm.generate(...)` 才是真正的推理，速度就快了——不再有任何"加载"成本。

### Q2：图里有两条进程边界（`UniProc` vs `Multiproc`），到底以哪条为准？

取决于你怎么启动：

- 单 GPU（`tensor_parallel_size=1`），默认 `UniProcExecutor`：**所有代码在一个进程**，没有跨进程调用。`Worker` 就是同进程的一个对象。
- 多 GPU（`tensor_parallel_size>1`），默认 `MultiprocExecutor`：**主进程 fork 出 N 个 Worker 子进程**，每个 Worker 子进程都从 7.7 节那一步开始独立把整条链路跑一遍。第 1 章 §1.1 的图就是描述这种情况。
- 多机多卡：通常用 `RayDistributedExecutor`，模式类似 `MultiprocExecutor`，但跨机器走 Ray actor。

无论哪种，**模型加载的「主菜」（7.10 节往后）都完全一样**——只是发生在哪个进程里、是同步还是 fork-then-call 的区别。

### Q3：换成别的模型（比如 LLaMA、DeepSeek、自定义模型），调用栈会变吗？

**绝大部分不会变**。整条链路一直到「子站 A 调用 `Qwen3ForCausalLM(...)`」之前都是**模型无关的通用代码**。变化只发生在以下两个点：

1. **注册表查到的类**不一样：`config.json` 里的 `architectures` 字段决定了第 9 站 `_LazyRegisteredModel.load_model_cls()` 返回哪个类。例如 LLaMA 拿到 `LlamaForCausalLM`，DeepSeek 拿到 `DeepseekV2ForCausalLM`，第 5 章的 MLP 例子拿到 `MLPForCausalLM`。
2. **`__init__` / `load_weights` 内部细节**不一样：每个模型类自己定义了骨架结构和权重映射规则（`stacked_params_mapping`、`packed_modules_mapping`）。

**这就是为什么接入新模型这么简单**——你只需要写一个新的 `xxx.py` + 在注册表加一行（[第 5 章](./05_add_new_model_mlp.md)），剩下从 `basic.py` 一直到 `Qwen2Model.load_weights` 主循环之前的全部代码 vLLM 都帮你管好了。

---

## 7.15 全链路中的五处懒加载——每一处「什么时候」决定「加载哪个类」？

读完前面的调用链你会发现，vLLM 在很多地方**不是直接 `import` 一个类再用**，而是先存一个**字符串**或者在 `if-elif` 分支里做**延迟 import**。这种"懒加载"设计的核心目的只有一个：**避免在主进程（驱动进程）中过早 `import` GPU 相关代码，从而触发 CUDA 初始化**。

下面把全链路中出现的 **5 处懒加载**全部列出来，说清楚每一处：①「什么时候」决定要加载哪个类，②依据什么信息做决定，③真正 `import` 发生在哪里。

### 懒加载 ①：选 Executor 子类 —— `Executor.get_class()`

| | |
|---|---|
| **决策时刻** | 7.3.1 节 `LLMEngine.from_engine_args()` 调用 `Executor.get_class(vllm_config)` 时 |
| **决策依据** | `parallel_config.distributed_executor_backend`（字符串，在更早的 `ParallelConfig.__post_init__()` 里根据 `world_size` 等信息自动填入默认值） |
| **映射关系** | `"uni"` → `UniProcExecutor`，`"mp"` → `MultiprocExecutor`，`"ray"` → `RayDistributedExecutor` 等 |
| **真正 import** | 在 `Executor.get_class()` 的 `if-elif` 分支内，用 `from vllm.v1.executor.xxx import XxxExecutor` 延迟导入 |
| **源码位置** | `vllm/v1/executor/abstract.py:47` |

```python
# abstract.py 中的懒 import——只有命中对应分支才执行 import
elif distributed_executor_backend == "mp":
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor
    executor_class = MultiprocExecutor
elif distributed_executor_backend == "uni":
    from vllm.v1.executor.uniproc_executor import UniProcExecutor
    executor_class = UniProcExecutor
```

> 此时拿到的是**类对象**（不是实例），它会一路透传到 `EngineCore.__init__` 才被实例化（7.5 节）。

### 懒加载 ②：选 Worker 类 —— `resolve_obj_by_qualname(worker_cls)`

| | |
|---|---|
| **决策时刻** | 分两步。**字符串赋值**发生在 `engine_args.create_engine_config()` 期间，由各平台的 `check_and_update_config()` 把 `"auto"` 替换为具体全限定名；**真正 import** 发生在 7.7 节 `WorkerWrapperBase.init_worker()` 中 |
| **决策依据** | `parallel_config.worker_cls`（字符串），默认值 `"auto"` 由平台层自动替换 |
| **映射关系** | CUDA → `"vllm.v1.worker.gpu_worker.Worker"`，ROCm → 同上，CPU → `"vllm.v1.worker.cpu_worker.CPUWorker"`，XPU → `"vllm.v1.worker.xpu_worker.XPUWorker"` |
| **真正 import** | `resolve_obj_by_qualname(qualname)` 内部做 `importlib.import_module(module_name)` + `getattr(module, class_name)` |
| **源码位置** | 赋值：`vllm/platforms/cuda.py:222`；解析：`vllm/v1/worker/worker_base.py:242` → `vllm/utils/import_utils.py:104` |

```python
# platforms/cuda.py —— 把 "auto" 替换为具体字符串（在 create_engine_config 时执行）
if parallel_config.worker_cls == "auto":
    parallel_config.worker_cls = "vllm.v1.worker.gpu_worker.Worker"

# worker_base.py —— 真正 import（在 init_worker 时执行，可能已在子进程中）
worker_class = resolve_obj_by_qualname(parallel_config.worker_cls)
#  ↓ 等价于
#  module = importlib.import_module("vllm.v1.worker.gpu_worker")
#  worker_class = getattr(module, "Worker")
```

> 之所以用**字符串**而不是直接持有类对象，是因为 `worker_cls` 需要跨进程传递（`MultiprocExecutor` fork 子进程时通过序列化传参），字符串天然可序列化，而类对象不行。

### 懒加载 ③：选 GPUModelRunner 版本 —— `Worker.init_device()` 中的条件 import

| | |
|---|---|
| **决策时刻** | 7.8 节 `Worker.init_device()` 执行时 |
| **决策依据** | `self.use_v2_model_runner`（布尔值，受环境变量 `VLLM_USE_V2_MODEL_RUNNER` 控制） |
| **映射关系** | `True` → `vllm.v1.worker.gpu.model_runner.GPUModelRunner`（V2），`False` → `vllm.v1.worker.gpu_model_runner.GPUModelRunner`（V1） |
| **真正 import** | 在 `if-else` 分支内做 `from vllm.v1.worker.gpu.model_runner import GPUModelRunner` |
| **源码位置** | `vllm/v1/worker/gpu_worker.py:~293` |

```python
# gpu_worker.py —— 在 Worker 进程内部才 import
if self.use_v2_model_runner:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner as GPUModelRunnerV2
    self.model_runner = GPUModelRunnerV2(self.vllm_config, self.device)
else:
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner as GPUModelRunnerV1
    self.model_runner = GPUModelRunnerV1(self.vllm_config, self.device)
```

### 懒加载 ④：选 ModelLoader —— `get_model_loader(load_config)`

| | |
|---|---|
| **决策时刻** | 7.10 节 `GPUModelRunner.load_model()` 中调用 `get_model_loader(...)` 时 |
| **决策依据** | `load_config.load_format`（字符串，默认 `"auto"`） |
| **映射关系** | 是一个**静态字典** `_LOAD_FORMAT_TO_MODEL_LOADER`，如 `"auto"/"hf"/"safetensors"/"pt"` → `DefaultModelLoader`，`"bitsandbytes"` → `BitsAndBytesModelLoader`，`"gguf"` → `GGUFModelLoader` 等 |
| **真正 import** | 这些 Loader 类在 `vllm/model_executor/model_loader/__init__.py` **模块级**就已经 import 了（不算严格的懒加载），但该模块本身直到 Worker 进程里才被首次 import |
| **源码位置** | `vllm/model_executor/model_loader/__init__.py:48~64`（字典定义），`:120`（`get_model_loader` 函数） |

```python
# __init__.py —— 静态映射表
_LOAD_FORMAT_TO_MODEL_LOADER = {
    "auto": DefaultModelLoader,
    "hf": DefaultModelLoader,
    "bitsandbytes": BitsAndBytesModelLoader,
    "gguf": GGUFModelLoader,
    ...
}

def get_model_loader(load_config):
    return _LOAD_FORMAT_TO_MODEL_LOADER[load_config.load_format](load_config)
```

### 懒加载 ⑤：选模型类 —— `_LazyRegisteredModel.load_model_cls()`

| | |
|---|---|
| **决策时刻** | 7.12 节子站 A `initialize_model()` → `get_model_architecture()` → `ModelRegistry.resolve_model_cls()` 时 |
| **决策依据** | `model_config.architectures`（列表，来自 HF `config.json` 的 `"architectures"` 字段，如 `["Qwen3ForCausalLM"]`） |
| **映射关系** | 注册表字典 `_MODELS`，key 是架构名（如 `"Qwen3ForCausalLM"`），value 是 `_LazyRegisteredModel(module_name="vllm.model_executor.models.qwen3", class_name="Qwen3ForCausalLM")` |
| **真正 import** | `_LazyRegisteredModel.load_model_cls()` 内部做 `importlib.import_module("vllm.model_executor.models.qwen3")` + `getattr(mod, "Qwen3ForCausalLM")` |
| **源码位置** | `vllm/model_executor/models/registry.py:884`（`load_model_cls`）；注册表本身在同文件顶部的 `_MODELS` 字典 |

> 这是前面 6 章反复讲过的「[第 2 章](./02_model_registry.md)」核心机制。注册表里存的只是 `(模块路径字符串, 类名字符串)` 二元组，**直到真正需要实例化模型时才 import 那个 `.py` 文件**。

### 五处懒加载总览

把以上 5 处画成一张时间线，可以清楚地看到**决策时刻**和**真正 import 时刻**的关系：

```
时间线（从上往下执行）                     决策依据               真正 import 位置
─────────────────────────────────────────────────────────────────────────────────
engine_args.create_engine_config()
  ├── ParallelConfig.__post_init__()
  │     ├── distributed_executor_backend = "uni"   ← ① 的依据确定
  │     └── worker_cls = "auto"
  └── CudaPlatform.check_and_update_config()
        └── worker_cls = "vllm...gpu_worker.Worker" ← ② 的依据确定

Executor.get_class(vllm_config)              ①决策+import ← 懒加载 ①
  └── from vllm.v1.executor.uniproc_executor import UniProcExecutor

    ... executor_class 透传 ...

EngineCore.__init__()
  └── executor_class(vllm_config)
        └── UniProcExecutor._init_executor()
              │
              ├── WorkerWrapperBase.init_worker()   ②真正import ← 懒加载 ②
              │     └── resolve_obj_by_qualname("vllm...gpu_worker.Worker")
              │
              ├── Worker.init_device()              ③决策+import ← 懒加载 ③
              │     └── from vllm.v1.worker.gpu.model_runner import GPUModelRunner
              │
              └── Worker.load_model()
                    └── GPUModelRunner.load_model()
                          │
                          ├── get_model_loader(load_config)   ④决策 ← 懒加载 ④
                          │     └── _LOAD_FORMAT_TO_MODEL_LOADER["auto"] → DefaultModelLoader
                          │
                          └── DefaultModelLoader.load_model()
                                └── initialize_model()
                                      └── get_model_architecture()
                                            └── _LazyRegisteredModel    ⑤决策+import ← 懒加载 ⑤
                                                  .load_model_cls()
                                                  └── importlib.import_module("...qwen3")
```

### 为什么要这么做？

一句话总结：**让主进程尽可能"轻"，把 GPU 相关的 import 全部推迟到 Worker 进程里**。

具体原因：

1. **避免 CUDA 初始化污染**：`import torch.cuda` 或 import 一个含 CUDA 算子的模块，会触发 CUDA context 初始化。如果主进程先初始化了 CUDA，再 `fork` 出 Worker 子进程，子进程会继承这个已损坏的 CUDA context，导致各种诡异的 GPU 报错。
2. **跨进程序列化**：`MultiprocExecutor` 通过 `multiprocessing` fork 子进程时，传参必须可序列化。字符串天然可序列化，而类对象、模块对象不行。所以 `worker_cls`、`_LazyRegisteredModel` 都用字符串存储。
3. **按需加载节省内存**：vLLM 注册了上百个模型类，如果在 import 阶段就全部加载，会浪费大量内存和启动时间。懒加载让你用 Qwen3 就只 import `qwen3.py`，不会碰 LLaMA、DeepSeek 等无关代码。

---

## 7.16 小结

这一章给你两样东西：

1. **一张完整的调用栈地图**（7.13 节），把"从用户脚本第一行到 GPU 上权重就绪"的全部 13 个站点全部串了起来。
2. **一份「跳转手册」**：每一站都有源码位置（文件 + 行号），方便你在 IDE 里下断点单步追踪。

回头看，整套机制其实只是**两个简单设计模式**的叠加：

- **多层包装的进程模型**：`LLM` → `LLMEngine` → `EngineCoreClient` → `EngineCore` → `Executor` → `Worker` → `GPUModelRunner` → `ModelLoader`，每一层只关心一件事，把别的事情委托给下一层。这种分层让 vLLM 既能在**单 GPU 同进程内跑**，也能在**多机多卡分布式跑**，主路径的代码完全不变。
- **注册表 + 多态权重加载**（前面 6 章已经反复讲过）：让模型种类和权重格式可以**零侵入**地扩展。

到这里，你已经走完了 vLLM 模型加载的**全部路径**——从用户脚本的第一行 import，一直到 GPU 显存里那个 `Qwen3ForCausalLM` 实例的每个权重张量都被精确写入。

接下来你可以做的事：

- 选一个真实模型（Qwen / LLaMA / 你的自研模型）按 [`05_add_new_model_mlp.md`](./05_add_new_model_mlp.md) 的清单接入
- 在 7.13 全景图的任意一站打断点，亲自看一遍调用栈
- 读姊妹教程 `2_vLLM 核心组件-引擎模块和流式执行/`，深入到 `EngineCore` ↔ `AsyncLLM` 之间的 ZeroMQ 流式协议
