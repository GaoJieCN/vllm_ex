# 01 vLLM v1 架构总览

> **本文目标**：读完后你能说清 vLLM v1 的核心组件（LLMEngine、AsyncLLM、EngineCore、Scheduler、Executor、Worker、ModelRunner）各自的职责，理解它们之间的交互关系，并掌握 vLLM v1 整体运行流程。

---

## 目录

1. [引言：ModelRunner 在 vLLM 中的位置](#1-引言modelrunner-在-vllm-中的位置)
2. [vLLM v1 架构核心类介绍](#2-vllm-v1-架构核心类介绍)
3. [vLLM 核心组件关系图解](#3-vllm-核心组件关系图解)
4. [vLLM 整体运行流程](#4-vllm-整体运行流程)
5. [本节小结](#5-本节小结)

---

## 1. 引言：ModelRunner 在 vLLM 中的位置

从前面章节中可以看出，`ModelRunner`（模型运行器）是每个模型分片的实际拥有者。例如，在配置了张量并行（Tensor Parallelism）的推理服务中，每个 `ModelRunner` 实例各自持有一份模型权重分片以及对应的 KV Cache。此外，它还承担着一个关键职责：在接收到调度器输出的结果后，**执行实际的模型推理计算**。

本章的内容就是分析 `ModelRunner` 在收到调度结果后：
1. 如何计算其所占用的**显存页表**（Block Table）
2. 如何确定每个 Block 在页表中的**相对偏移**（Slot Mapping）

这些信息在后续的推理过程中——尤其是在 **PagedAttention**（分页注意力）机制中——是必不可少的。

在深入解析 `ModelRunner` 如何执行模型推理之前，我们先自顶向下回顾 vLLM v1 的核心组件架构。

---

## 2. vLLM v1 架构核心类介绍

vLLM 提供了多个与系统交互的入口点，主要包括：
- 用于执行**离线推理**的 `LLM` 类
- 用于启动 **OpenAI 兼容 API 服务器**的 `vllm serve` 命令

下图展示了它们之间的关系：

```
                    ┌─────────────────┐
                    │    用户代码       │
                    └───────┬─────────┘
                            │
              ┌─────────────┼─────────────┐
              │                           │
              ▼                           ▼
   ┌──────────────────┐       ┌──────────────────┐
   │    LLM 类         │       │  vllm serve      │
   │  (离线推理入口)    │       │  (在线服务入口)   │
   └────────┬─────────┘       └────────┬─────────┘
            │                          │
            ▼                          ▼
   ┌──────────────────┐       ┌──────────────────┐
   │   LLMEngine       │       │    AsyncLLM      │
   │  (同步引擎)       │       │  (异步引擎)      │
   └────────┬─────────┘       └────────┬─────────┘
            │                          │
            └──────────┬───────────────┘
                       │
                       ▼
              ┌──────────────────┐
              │   EngineCore      │
              │  (引擎核心进程)    │
              │  含 Scheduler     │
              │  含 Executor      │
              └──────────────────┘
```

`LLM` 类和 `vllm serve` 命令的使用都很简单（在第一章已经介绍过），本文不再赘述。从图中可以看到，`LLM` 类和 `vllm serve` 命令分别调用了 `LLMEngine` 类和 `AsyncLLM` 类。

### 2.1 LLMEngine 和 AsyncLLM

**LLMEngine** 类是 vLLM 引擎的核心组件。它负责接收客户端请求并从模型生成输出。LLMEngine 包括以下四个关键功能模块：

| 功能模块 | 职责 |
|---------|------|
| **输入处理** | 使用指定的 Tokenizer（分词器）处理输入文本的分词 |
| **调度** | 选择在每个步骤中处理哪些请求 |
| **模型执行** | 管理语言模型的执行，包括跨多个 GPU 的分布式执行 |
| **输出处理** | 处理模型生成的输出，将 token ID 解码为人类可读的文本 |

> **源码位置**：`vllm/v1/engine/llm_engine.py`

**AsyncLLM** 类是 `LLMEngine` 类的异步封装。它使用 `asyncio` 创建一个后台循环，持续处理传入请求。`AsyncLLM` 专为在线服务设计，可以处理**多个并发请求**并将输出**流式传输**到客户端。

> **源码位置**：`vllm/v1/engine/async_llm.py`

```python
# vllm/v1/engine/llm_engine.py（简化展示）
class LLMEngine:
    """vLLM 离线推理引擎，同步接口。"""

    def __init__(self, vllm_config: VllmConfig, ...):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        # ... 初始化输入处理器、输出处理器、EngineCoreClient 等

# vllm/v1/engine/async_llm.py（简化展示）
class AsyncLLM(EngineClient):
    """vLLM 在线服务引擎，异步接口。"""

    def __init__(self, vllm_config: VllmConfig, ...):
        # ... 初始化与 LLMEngine 类似，但支持异步操作
        pass
```

### 2.2 EngineCore（引擎核心）

`EngineCoreProc`（在数据并行场景下为 `DPEngineCoreProc`）是引擎的**核心进程类**，负责管理整个推理循环。它的关键特性：

| 特性 | 说明 |
|------|------|
| 封装 | 封装了 `EngineCore`，在后台进程中运行 |
| 通信 | 通过 ZeroMQ 或 Ray 等机制处理输入/输出队列 |
| 主循环 | 包含一个忙碌循环（busy loop），持续调度和执行请求 |
| 管理 | 管理输入线程、输出线程，并与 Executor 交互 |

> **源码位置**：`vllm/v1/engine/core.py`

`EngineCore` 的核心循环伪代码如下：

```python
# EngineCore 的主循环（简化伪代码）
class EngineCore:
    def __init__(self, vllm_config):
        self.scheduler = Scheduler(vllm_config)  # 调度器
        self.executor = Executor(vllm_config)    # 执行器

    def step(self):
        """执行一步推理循环"""
        # 1. 调度：决定本轮处理哪些请求
        scheduler_output = self.scheduler.schedule()

        # 2. 执行：将调度结果发给 Executor，驱动 GPU 推理
        model_output = self.executor.execute_model(scheduler_output)

        # 3. 后处理：更新请求状态，生成输出
        engine_outputs = self.scheduler.update_from_output(model_output)

        return engine_outputs
```

### 2.3 Scheduler（调度器）和 Executor（执行器）

**Scheduler（调度器）**嵌入在 `EngineCore` 中，负责请求的批处理和资源分配。它的核心职责：

- 维护请求队列（waiting、running）
- 根据策略（如 FCFS 先来先服务或优先级）决定每个步骤处理的 token 数量
- 输出 `SchedulerOutput`，包括批次序列、执行元数据和 KV Cache 块分配
- 支持**预填充**（Prefill）和**解码**（Decode）阶段的混合处理

**Executor（执行器）**是实际执行推理计算的抽象层，位于 Scheduler 和 Worker 之间，主要作用是将调度器决定的计算任务**分发**给底层的 Worker 进程，并协调它们的执行。

> **源码位置**：
> - Scheduler：`vllm/v1/core/sched/scheduler.py`
> - Executor：`vllm/v1/executor/abstract.py`

### 2.4 Worker（工作进程）

Worker 是运行模型推理的**进程**！vLLM 遵循"一个进程控制一个加速设备"的常见做法。例如，如果使用大小为 2 的张量并行和大小为 2 的流水线并行，则总共有 **4 个 Worker**。

Worker 通过两个标识符进行识别：
- **rank**（全局 rank）：用于分布式协调
- **local_rank**（本地 rank）：用于分配设备和访问本地资源

> **源码位置**：`vllm/v1/worker/gpu_worker.py`

### 2.5 ModelRunner（模型运行器）

每个 Worker 都含有一个 `ModelRunner` 对象，它是**本章的核心**。ModelRunner 负责：

| 职责 | 说明 |
|------|------|
| 加载模型 | 将模型权重加载到 GPU 显存 |
| 准备输入 | 根据调度结果构建 GPU 输入张量 |
| 管理 KV Cache | 维护块表和槽位映射 |
| 执行推理 | 调用 `model.forward()` 进行前向计算 |
| CUDA Graph | 捕获和重放 CUDA 图以减少 CPU 开销 |

> **源码位置**：`vllm/v1/worker/gpu_model_runner.py`

```python
# vllm/v1/worker/gpu_model_runner.py（简化展示）
class GPUModelRunner(LoRAModelRunnerMixin, KVConnectorModelRunnerMixin, ...):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.device = device
        # ... 初始化 input_batch、block_table 等
```

### 2.6 模型对象

每个 `ModelRunner` 对象都含有一个**模型对象**，即实际的 `torch.nn.Module` 实例。这就是最终在 GPU 上执行矩阵乘法和注意力计算的 PyTorch 模型。

---

**核心类层次结构总结**：

```
LLMEngine / AsyncLLM          ← 用户入口
    │
    ▼
EngineCore                     ← 引擎核心（含 Scheduler）
    │
    ▼
Executor                       ← 执行器（管理 Worker）
    │
    ▼
Worker                         ← 工作进程（每 GPU 一个）
    │
    ▼
ModelRunner                    ← 模型运行器（准备输入 + 执行推理）
    │
    ▼
Model (torch.nn.Module)        ← 实际的 PyTorch 模型
```

---

## 3. vLLM 核心组件关系图解

vLLM v1 整体架构采用**多进程设计**：API 服务器进程 → 引擎进程（EngineCoreProc）→ Worker 进程。

`EngineCoreProc` 作为桥梁，内部包含 `Scheduler` 和 `Executor`；`Executor` 则管理多个 Worker 进程，每个 Worker 独占一张 GPU，实现高效的分布式推理。

### 3.1 典型架构图

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        API 服务器进程                                     │
│  ┌──────────────┐                                                       │
│  │   AsyncLLM   │  ← 接收 HTTP 请求，返回流式响应                        │
│  └──────┬───────┘                                                       │
│         │ ZeroMQ (跨进程通信)                                            │
└─────────┼───────────────────────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      引擎核心进程 (EngineCoreProc)                        │
│                                                                          │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │                      EngineCore                                    │   │
│  │                                                                    │   │
│  │  ┌─────────────┐         ┌──────────────────────────────┐        │   │
│  │  │  Scheduler   │────────▶│         Executor              │        │   │
│  │  │  (调度器)    │         │  (MultiProcExecutor /         │        │   │
│  │  │             │         │   UniProcExecutor)             │        │   │
│  │  └─────────────┘         └──────────────┬───────────────┘        │   │
│  │                                          │                         │   │
│  └──────────────────────────────────────────┼─────────────────────────┘   │
└─────────────────────────────────────────────┼───────────────────────────┘
                                              │ collective_rpc (集体远程调用)
          ┌───────────────────────────────────┼──────────────────┐
          │                                   │                  │
          ▼                                   ▼                  ▼
┌──────────────────┐            ┌──────────────────┐   ┌──────────────────┐
│   Worker 0        │            │   Worker 1        │   │   Worker N        │
│  ┌────────────┐  │            │  ┌────────────┐  │   │  ┌────────────┐  │
│  │ModelRunner │  │            │  │ModelRunner │  │   │  │ModelRunner │  │
│  │  + Model   │  │            │  │  + Model   │  │   │  │  + Model   │  │
│  └─────┬──────┘  │            │  └─────┬──────┘  │   │  └─────┬──────┘  │
│        │         │            │        │         │   │        │         │
│     GPU 0        │            │     GPU 1        │   │     GPU N        │
└──────────────────┘            └──────────────────┘   └──────────────────┘
```

### 3.2 数据并行场景下的架构

在数据并行（Data Parallelism）场景下，`DPEngineCoreProc` 会管理多个 `EngineCore` 副本，每个副本包含独立的 Scheduler 和 Executor：

```
┌──────────────────────────────────────────────────────────────┐
│               DPEngineCoreProc (数据并行引擎进程)              │
│                                                              │
│  ┌──────────────────┐  ┌──────────────────┐                 │
│  │  EngineCore #0    │  │  EngineCore #1    │  ...           │
│  │  ├─ Scheduler    │  │  ├─ Scheduler    │                 │
│  │  └─ Executor     │  │  └─ Executor     │                 │
│  │     └─Workers(0,1)│  │     └─Workers(2,3)│                 │
│  └──────────────────┘  └──────────────────┘                 │
└──────────────────────────────────────────────────────────────┘
```

### 3.3 EngineCore 内部流程

```
              请求进入
                │
                ▼
┌───────────────────────────────┐
│       EngineCore 忙碌循环      │
│                               │
│  ① 从输入队列取出新请求        │
│        │                      │
│        ▼                      │
│  ② scheduler.schedule()       │
│     → 生成 SchedulerOutput    │
│        │                      │
│        ▼                      │
│  ③ executor.execute_model()   │
│     → 分发给 Workers 执行      │
│        │                      │
│        ▼                      │
│  ④ Workers 返回模型输出        │
│        │                      │
│        ▼                      │
│  ⑤ 输出通过队列返回到 AsyncLLM │
│                               │
└───────────────────────────────┘
```

核心交互流程总结：

1. 请求进入 `EngineCoreProc` 的输入队列
2. `Scheduler` 在 `EngineCore` 的忙碌循环中调度请求，生成批次
3. `Executor` 接收 `SchedulerOutput`，协调 Worker 执行模型推理
4. 每个 Worker 在其进程中处理分配的任务，返回结果到 Executor
5. 输出通过队列返回到上层（如 `AsyncLLM`），最终返回给用户

---

## 4. vLLM 整体运行流程

前面的内容让我们对 vLLM 架构的核心组件（模块）和相互关系有了大致了解。下面我们通过一张更详细的流程图了解 vLLM v1 架构的整体运行流程，从全局角度理解关键模块的运行逻辑。

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          完整推理流程                                     │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  用户请求 ("帮我写一首诗")                                                │
│       │                                                                  │
│       ▼                                                                  │
│  ┌──────────┐                                                            │
│  │ Tokenizer │ → [101, 2043, 5765, 234, ...]  (token IDs)               │
│  └────┬─────┘                                                            │
│       │                                                                  │
│       ▼                                                                  │
│  ┌──────────────────────────────────────────┐                            │
│  │           Scheduler.schedule()            │                            │
│  │  ┌────────────────────────────────────┐  │                            │
│  │  │ 1. 维护 waiting/running 队列        │  │                            │
│  │  │ 2. 分配 KV Cache Blocks            │  │                            │
│  │  │ 3. 决定每请求处理的 token 数         │  │                            │
│  │  │ 4. 输出 SchedulerOutput            │  │                            │
│  │  └────────────────────────────────────┘  │                            │
│  └─────────────────────┬────────────────────┘                            │
│                        │                                                  │
│                        ▼  SchedulerOutput                                │
│  ┌──────────────────────────────────────────┐                            │
│  │     Executor.execute_model()              │                            │
│  │  → 将 SchedulerOutput 分发给所有 Worker   │                            │
│  └─────────────────────┬────────────────────┘                            │
│                        │                                                  │
│                        ▼                                                  │
│  ┌──────────────────────────────────────────┐                            │
│  │        Worker.execute_model()             │                            │
│  │  → 调用内部 ModelRunner.execute_model()   │                            │
│  └─────────────────────┬────────────────────┘                            │
│                        │                                                  │
│                        ▼                                                  │
│  ┌──────────────────────────────────────────┐                            │
│  │      ModelRunner.execute_model()          │                            │
│  │  ┌────────────────────────────────────┐  │                            │
│  │  │ ① _update_states()                 │  │  ← 更新请求状态和块表       │
│  │  │ ② _prepare_inputs()                │  │  ← 构建 GPU 输入张量       │
│  │  │ ③ model.forward()                  │  │  ← 执行模型前向推理        │
│  │  │ ④ sampling / pooling               │  │  ← 采样或池化             │
│  │  └────────────────────────────────────┘  │                            │
│  └─────────────────────┬────────────────────┘                            │
│                        │                                                  │
│                        ▼                                                  │
│  ModelRunnerOutput (sampled_token_ids, logprobs, ...)                     │
│       │                                                                  │
│       ▼                                                                  │
│  ┌──────────┐                                                            │
│  │ Detokenizer│ → "春风拂面..."  (解码为文本)                              │
│  └──────────┘                                                            │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

### 关键说明

1. **Tokenizer 的变化**：在 vLLM 0.13.0+ 版本中，早期的 `TokenizerGroup` 已被弃用，现在通过 `engine.get_tokenizer()` 函数获取 tokenizer 实例，类型为 `AnyTokenizer`：

```python
AnyTokenizer = Union[PreTrainedTokenizer, PreTrainedTokenizerFast, TokenizerBase]
```

2. **多进程架构**：`AsyncLLM` 与 `EngineCore` 运行在不同的进程中。前者属于客户端进程，后者属于服务端进程，两者通过 ZeroMQ 队列交互。

3. **Worker 与并行**：`EngineCore` 的任务由 `Executor` 下发，多个 Worker 共同完成 LLM 的端到端推理。一般情况下，每个 Worker 拥有一张 GPU 卡。多 Worker 可实现以下并行策略：
   - **TP（Tensor Parallelism，张量并行）**：将模型的每一层按维度切分
   - **SP（Sequence Parallelism，序列并行）**：将序列维度切分
   - **EP（Expert Parallelism，专家并行）**：将 MoE 模型的专家分布到不同 GPU
   - **PP（Pipeline Parallelism，流水线并行）**：将模型按层切分

---

## 5. 本节小结

本节我们完成了 vLLM v1 架构的宏观认识：

| 组件 | 职责 | 源码位置 |
|------|------|---------|
| LLMEngine | 离线推理的同步引擎入口 | `vllm/v1/engine/llm_engine.py` |
| AsyncLLM | 在线服务的异步引擎入口 | `vllm/v1/engine/async_llm.py` |
| EngineCore | 引擎核心，执行调度主循环 | `vllm/v1/engine/core.py` |
| Scheduler | 请求调度和资源分配 | `vllm/v1/core/sched/scheduler.py` |
| Executor | 管理 Worker 进程，分发计算任务 | `vllm/v1/executor/abstract.py` |
| Worker | 每个 GPU 的管理进程 | `vllm/v1/worker/gpu_worker.py` |
| ModelRunner | 模型推理执行器（本章重点） | `vllm/v1/worker/gpu_model_runner.py` |
| Model | 实际的 torch.nn.Module | 由 ModelRunner 加载 |

下一节我们将深入 `ModelRunner` 内部，详细分析它如何处理 `SchedulerOutput`、更新块表、构建模型输入并执行前向推理。
