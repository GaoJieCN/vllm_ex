# 第 7 章：vLLM 推理过程详解——从调度结果到模型前向计算

> 目标读者：计算机科学本科生（懂 Python、PyTorch 基础、了解过 Transformer 和注意力机制即可）
>
> 目标：读完之后，你能完整说清 vLLM v1 中 `ModelRunner` 收到调度结果后，如何更新请求状态、构建模型输入（包括块表和槽位映射），以及最终如何驱动 GPU 上的模型前向推理。

---

## 这一章要讲什么？

在前面的课程中，我们学习了 vLLM 的整体架构和调度器的工作原理。本章将深入 **ModelRunner 的推理执行流程**——即当调度器决定好"本轮处理哪些请求、每个请求处理多少 token"之后，系统如何一步步把这些决策转化为实际的 GPU 计算。

本章将回答以下问题：

1. vLLM v1 的核心组件有哪些？它们如何协同工作？
2. `ModelRunner` 收到 `SchedulerOutput` 后，经历了哪些状态更新步骤？
3. 块表（Block Table）和槽位映射（Slot Mapping）是如何计算的？为什么 PagedAttention 需要它们？
4. 模型输入（`input_ids`、`query_start_loc`、`block_table`）是如何从 CPU 准备并传输到 GPU 的？
5. 最终模型的前向推理中，PagedAttention 如何利用这些信息完成注意力计算？

> **专有名词速查**（更详细的解释见每一节）：
>
> - **ModelRunner（模型运行器）**：每个 Worker 内部负责实际执行模型推理的对象，管理输入准备、KV Cache 地址映射和 CUDA Graph 捕获
> - **SchedulerOutput（调度器输出）**：调度器每一步产生的结果，包含本轮要处理的请求列表、每个请求的 token 数量、块分配信息等
> - **InputBatch（输入批次）**：ModelRunner 内部维护的持久化批处理结构，预分配固定内存，每步只更新增量
> - **Block Table（块表）**：记录每个请求的逻辑块到物理块的映射关系，用于定位 KV Cache 在显存中的位置
> - **Slot Mapping（槽位映射）**：每个 token 在 KV Cache 物理存储中的精确位置（= block_id × block_size + block_offset）
> - **PagedAttention（分页注意力）**：vLLM 的核心注意力算子，将 KV Cache 按页管理，实现显存的高效利用
> - **Prefill（预填充阶段）**：处理用户输入的 prompt，一次性计算所有 prompt token 的 KV 值并写入缓存
> - **Decode（解码阶段）**：逐 token 生成输出，每步只处理 1 个新 token
> - **Chunked Prefill（分块预填充）**：当 prompt 过长时，将 prefill 分成多个步骤执行，避免单步占用过多资源

---

## 阅读顺序

| 序号 | 文档 | 主题 |
|------|------|------|
| 1 | [01_vllm_v1_architecture.md](./01_vllm_v1_architecture.md) | **vLLM v1 架构总览**：核心组件介绍、组件关系图解、整体运行流程 |
| 2 | [02_model_runner_inference.md](./02_model_runner_inference.md) | **ModelRunner 推理执行详解**：状态更新、输入构建、块表和槽位映射计算、PagedAttention 工作原理 |

---

## 一句话总结整张图

```
SchedulerOutput（调度结果）
         │
         ▼
┌─────────────────────────────────────┐
│        GPUModelRunner                │
│                                      │
│  ① _update_states()                  │
│     ├─ 删除已完成请求                 │
│     ├─ 移除未调度请求                 │
│     ├─ 更新 block_ids（页表）         │
│     └─ 添加新请求到 input_batch       │
│                                      │
│  ② _prepare_inputs()                 │
│     ├─ 拷贝 block_table → GPU        │
│     ├─ 计算 token_indices             │
│     ├─ 构建 input_ids                 │
│     ├─ 构建 query_start_loc           │
│     └─ 计算 slot_mapping              │
│                                      │
│  ③ model.forward()                   │
│     ├─ Embedding → Hidden States     │
│     ├─ Attention（使用 block_table    │
│     │   和 slot_mapping 读写 KV Cache）│
│     └─ Sampling → output_token_ids   │
└─────────────────────────────────────┘
```

---

## 涉及的 vLLM 源码地图

```
vllm-main/vllm/v1/
├── engine/
│   ├── async_llm.py                ← AsyncLLM：在线服务的异步引擎
│   ├── llm_engine.py               ← LLMEngine：离线推理的引擎
│   └── core.py                     ← EngineCore：引擎核心进程，包含调度主循环
├── core/sched/
│   ├── scheduler.py                ← Scheduler：请求调度器
│   └── output.py                   ← SchedulerOutput / NewRequestData / CachedRequestData
├── executor/
│   ├── abstract.py                 ← Executor 基类
│   └── multiproc_executor.py       ← 多进程执行器
├── worker/
│   ├── gpu_worker.py               ← GPUWorker：GPU 工作进程
│   ├── gpu_model_runner.py         ← GPUModelRunner：模型推理执行器（本章核心）
│   ├── gpu_input_batch.py          ← InputBatch：持久化批处理结构
│   └── block_table.py              ← BlockTable：块表管理（含 slot_mapping 计算）
└── attention/
    └── backends/                   ← 各种注意力后端实现（FlashAttention 等）
```

---

## 阅读完后你应该能回答这些问题

- [ ] vLLM v1 的核心组件层次是什么？LLMEngine、AsyncLLM、EngineCore、Scheduler、Executor、Worker、ModelRunner 各自的职责？
- [ ] `_update_states` 方法做了哪几件事？为什么要先删除再添加？
- [ ] 新增请求和已缓存请求的处理有什么区别？块表更新逻辑有何不同？
- [ ] `input_ids` 是如何从二维的 `token_ids_cpu` 中通过 `token_indices` 索引出来的？
- [ ] `query_start_loc` 的作用是什么？它如何帮助 Attention 算子区分不同请求的 token？
- [ ] `slot_mapping` 的计算公式是什么？为什么需要 block 内偏移？
- [ ] PagedAttention 需要哪些关键输入才能正确读写 KV Cache？

如果都能答上来，恭喜你已经理解了 vLLM 推理执行的核心机制！
