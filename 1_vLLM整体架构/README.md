# 第 1 章：vLLM 整体架构——Engine → Executor → Worker → Runner

> 目标读者：计算机科学本科生（懂 Python、PyTorch 基础、了解过 Transformer 即可）
>
> 目标：读完之后，你能画出 vLLM 从接收请求到 GPU 执行前向的**完整组件层次图**，能回答"为什么要分这么多层"，能在源码里快速定位到每一层的核心代码。

---

## 这一章要讲什么？

当你执行 `vllm serve Qwen/Qwen3-1.7B` 启动一个 vLLM 推理服务时，内部究竟有哪些组件？它们是怎么分层组织的？为什么要这样设计？

这一章会回答四个问题：

1. vLLM 内部的 **Engine → Executor → Worker → Runner** 四层结构各自负责什么？
2. 一条用户请求从 HTTP 接入到 GPU 上跑完前向，**要经过哪些组件、哪些函数调用**？
3. 为什么 vLLM 要把自己设计成这么多层？**不能写成一个大文件吗**？
4. 如果我想**扩展 vLLM**（比如支持新硬件、新的分布式策略），该改哪一层？

> **专有名词速查**（更详细的解释见每一节）：
>
> - **Engine（引擎）**：vLLM 的"大脑"，负责接收请求、调度、返回结果
> - **Executor（执行器）**：Engine 的"双手"，负责管理 Worker 进程、下发指令
> - **Worker（工作者）**：每张 GPU 一个，负责设备初始化、分布式通信、模型加载
> - **Runner（运行器）**：Worker 内部真正跑模型前向的组件，负责准备输入、调度注意力、执行 `model.forward()`
> - **TP（Tensor Parallelism，张量并行）**：把一层算子按维度切成 N 份，分布在 N 张 GPU 上同时算
> - **PP（Pipeline Parallelism，流水线并行）**：把模型按层切，前几层放 GPU 0，后几层放 GPU 1
> - **RPC（Remote Procedure Call，远程过程调用）**：跨进程调函数的机制

---

## 阅读顺序

本章只有一个文档，按照从上到下的顺序阅读即可：

| 序号 | 章节 | 主题 |
|------|------|------|
| 1 | [01_architecture.md](./01_architecture.md) | **四层架构全景**：Engine、Executor、Worker、Runner 各自的职责、源码位置、设计哲学，以及一条请求的完整流转路径 |

---

## 一句话总结整张图

```
用户请求 → HTTP Server
              │
              ▼
         ┌──────────┐
         │  Engine   │  接请求、分词、调度、返回结果
         │(EngineCore│  ← "大脑"
         │ +AsyncLLM)│
         └────┬──────┘
              │ collective_rpc（跨进程）
              ▼
         ┌──────────┐
         │ Executor  │  管理 Worker 进程的创建与通信
         │(Uni/Multi │  ← "双手"
         │ /Ray)     │
         └────┬──────┘
              │ 方法调用 / ZeroMQ 消息
              ▼
         ┌──────────┐
         │  Worker   │  每张 GPU 一个，负责设备初始化和模型加载
         │(GPUWorker)│  ← "工人"
         └────┬──────┘
              │ 直接函数调用
              ▼
         ┌──────────┐
         │  Runner   │  真正跑 model.forward() 的地方
         │(GPUModel  │  ← "操作台"
         │ Runner)   │
         └──────────┘
              │
              ▼
           ┌─────┐
           │ GPU │  实际的矩阵乘法、注意力计算、采样
           └─────┘
```

**设计核心思想**：每一层只关心**一件事**，把其他事委托给下一层。这种分层让 vLLM 既能在**单 GPU 同进程**内跑，也能在**多机多卡分布式**环境跑，上层代码**完全不变**。

---

## 涉及的 vLLM 源码地图

下面这些文件就是后续章节会反复出现的「主角」，先收藏：

```
vllm-main/vllm/
├── entrypoints/
│   └── llm.py                          ← LLM 类：离线推理的用户入口
├── v1/engine/
│   ├── async_llm.py                    ← AsyncLLM：在线服务的异步引擎客户端
│   ├── llm_engine.py                   ← LLMEngine：离线推理的引擎门面
│   ├── core.py                         ← EngineCore：引擎核心，调度主循环
│   └── core_client.py                  ← EngineCoreClient：跨进程通信客户端
├── v1/executor/
│   ├── abstract.py                     ← Executor 基类：定义 collective_rpc 等抽象接口
│   ├── uniproc_executor.py             ← UniProcExecutor：单 GPU 执行器
│   └── multiproc_executor.py           ← MultiprocExecutor：多 GPU 执行器
├── v1/worker/
│   ├── worker_base.py                  ← WorkerBase + WorkerWrapperBase：Worker 接口与包装
│   ├── gpu_worker.py                   ← Worker（GPU）：GPU 设备管理与模型加载
│   └── gpu_model_runner.py             ← GPUModelRunner：单卡上的模型前向执行
└── v1/core/sched/
    └── scheduler.py                    ← Scheduler：请求调度算法
```

---

## 阅读完后你应该能回答这些问题

- [ ] vLLM 的 Engine → Executor → Worker → Runner 四层结构，每一层的核心职责是什么？
- [ ] 为什么 vLLM 要分这么多层？不分行不行？
- [ ] 单 GPU 和多 GPU 场景下，Executor 分别选择哪个实现？Worker 进程数有什么区别？
- [ ] `EngineCore.step()` 一次迭代干了哪几件事？
- [ ] `collective_rpc` 是什么意思？它在单 GPU 和多 GPU 场景下分别怎么实现？
- [ ] Worker 和 Runner 的边界在哪？Worker 做了什么 Runner 不做的事？
- [ ] 如果要给 vLLM 添加一种新的分布式策略（比如支持某种新的集群调度器），应该改哪一层？

如果都能答上来，恭喜你已经建立了 vLLM 的完整心智模型，后续读任何一章深入源码时都不会迷路。
