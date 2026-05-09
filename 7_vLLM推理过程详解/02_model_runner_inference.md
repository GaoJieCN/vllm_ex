# 02 ModelRunner 推理执行详解

> **本文目标**：读完后你能完整说清 `GPUModelRunner` 从接收 `SchedulerOutput` 到产出 `ModelRunnerOutput` 的全流程，包括如何更新请求状态、如何构建模型输入张量、块表和槽位映射的计算方式，以及 PagedAttention 如何利用这些信息读写 KV Cache。

---

## 目录

1. [模型的执行入口：execute_model](#1-模型的执行入口execute_model)
2. [第一阶段：更新请求状态 _update_states](#2-第一阶段更新请求状态-_update_states)
3. [第二阶段：模型输入构建 _prepare_inputs](#3-第二阶段模型输入构建-_prepare_inputs)
4. [第三阶段：PagedAttention 如何使用这些输入](#4-第三阶段pagedattention-如何使用这些输入)
5. [总结](#5-总结)
6. [练习：为 ModelRunner 添加推理耗时统计](#6-练习为-modelrunner-添加推理耗时统计)
7. [本章 Q&A 自测](#7-本章-qa-自测)

---

## 1. 模型的执行入口：execute_model

在之前的课程中，我们讲解了调度器如何根据请求的等待时长及其所处的状态进行请求调度，最终生成当前步骤的调度结果——`SchedulerOutput`。

### 1.1 SchedulerOutput 的关键字段

`SchedulerOutput` 包含多个重要字段，我们先回顾其中几个关键部分：

```python
# vllm/v1/core/sched/output.py
@dataclass
class SchedulerOutput:
    # 本轮首次被调度的新请求列表
    scheduled_new_reqs: list[NewRequestData]

    # 之前已被调度过的请求（正在 decode 或被恢复的请求）
    scheduled_cached_reqs: CachedRequestData

    # 每个请求本轮调度的 token 数量（req_id → num_tokens）
    num_scheduled_tokens: dict[str, int]

    # 所有请求本轮调度的 token 总数
    total_num_scheduled_tokens: int

    # 已完成的请求 ID 集合
    finished_req_ids: set[str]

    # ... 其他字段
```

各字段含义说明：

| 字段 | 含义 |
|------|------|
| `scheduled_new_reqs` | 本轮首次被调度的请求，通常是刚从 waiting 队列进入执行阶段的新请求 |
| `scheduled_cached_reqs` | 之前已被调度过的请求，包括正在 decode 的请求或曾被抢占后恢复的请求 |
| `num_scheduled_tokens` | 记录本步实际调度执行的每个请求的 token 数 |
| `finished_req_ids` | 在当前步骤已完成的请求 ID 列表 |

### 1.2 NewRequestData 和 CachedRequestData

对于**新请求**，调度器会传递完整的请求信息：

```python
# vllm/v1/core/sched/output.py
@dataclass
class NewRequestData:
    req_id: str                              # 请求唯一标识
    prompt_token_ids: list[int] | None       # 用户输入的 prompt token ID 序列
    sampling_params: SamplingParams | None   # 采样参数（温度、top_p 等）
    block_ids: tuple[list[int], ...]         # 分配的物理 block ID 列表
    num_computed_tokens: int                  # 已通过前向计算写入 KV Cache 的 token 数
    # ... 其他字段
```

对于**已缓存请求**，只需传递增量变化：

```python
@dataclass
class CachedRequestData:
    req_ids: list[str]                            # 请求 ID 列表
    resumed_req_ids: set[str]                     # 从抢占中恢复的请求 ID 集合
    new_block_ids: list[tuple[list[int], ...] | None]  # 新分配的 block ID
    num_computed_tokens: list[int]                # 每个请求已计算的 token 数
    num_output_tokens: list[int]                  # 每个请求已输出的 token 数
    # ... 其他字段
```

### 1.3 execute_model 方法

在模型执行开始前，`ModelRunner` 需要依据调度结果对内部维护的状态信息进行更新。整个 `execute_model` 方法的核心流程如下：

```python
# vllm/v1/worker/gpu_model_runner.py（简化展示）
@torch.inference_mode()
def execute_model(
    self,
    scheduler_output: "SchedulerOutput",
    intermediate_tensors: IntermediateTensors | None = None,
) -> ModelRunnerOutput | IntermediateTensors | None:

    # 第一阶段：更新请求状态和块表
    self._update_states(scheduler_output)

    # 第二阶段：构建模型输入张量
    num_scheduled_tokens_np = ...  # 从 scheduler_output 获取
    logits_indices, spec_decode_metadata = self._prepare_inputs(
        scheduler_output, num_scheduled_tokens_np
    )

    # 第三阶段：执行模型前向推理
    hidden_states = self.model(
        input_ids=self.input_ids.gpu[:total_num_scheduled_tokens],
        positions=self.positions.gpu[:total_num_scheduled_tokens],
        intermediate_tensors=intermediate_tensors,
        inputs_embeds=...,
    )

    # 第四阶段：采样，产生输出 token
    return self._generate_output(hidden_states, logits_indices, ...)
```

下面我们逐一深入每个阶段。

---

## 2. 第一阶段：更新请求状态 _update_states

### 2.1 InputBatch：持久化批处理结构

在分析 `_update_states` 之前，需要理解 `ModelRunner` 中的 `input_batch` 是什么。

`InputBatch` 记录了当前步待执行的所有请求的 token 序列、块表、采样参数以及已解码出的 token 序列等信息。它的内存分配策略有两个关键特点：

1. **预分配固定内存**：在 `ModelRunner` 初始化阶段，按照 `max_num_reqs × max_model_len` 的最大容量一次性申请整块 CPU pinned memory（锁页内存），用于存储如 `token_ids_cpu` 等关键张量
2. **增量更新**：调度器在每一步仅将新增或变更的 token 和参数写入对应行，不重新进行内存分配，真正的 CPU → GPU 数据拷贝发生在模型执行前

```python
# vllm/v1/worker/gpu_input_batch.py（简化展示）
class InputBatch:
    def __init__(self, max_num_reqs, max_model_len, ...):
        # 预分配 token ID 存储空间 [max_num_reqs, max_model_len]
        self.token_ids_cpu_tensor = torch.zeros(
            (max_num_reqs, max_model_len),
            device="cpu", dtype=torch.int32, pin_memory=False,
        )
        self.token_ids_cpu = self.token_ids_cpu_tensor.numpy()

        # 预分配每个请求已计算的 token 数
        self.num_computed_tokens_cpu = ...  # shape: [max_num_reqs]

        # 块表管理
        self.block_table = MultiGroupBlockTable(...)

        # 请求 ID 到索引的映射
        self.req_id_to_index: dict[str, int] = {}
```

这种设计意味着：数据按照二维矩阵组织，每一行对应一个请求，行的宽度是 `max_model_len`。通过 `req_id_to_index` 字典可以快速找到某个请求在矩阵中的行号。

### 2.2 _update_states 的整体流程

```
_update_states(scheduler_output)
        │
        ├─── ① 删除已完成请求 (finished_req_ids)
        │
        ├─── ② 移除未被调度的请求 (unscheduled_req_ids)
        │
        ├─── ③ 处理新增请求 (scheduled_new_reqs)
        │         └─ 创建 CachedRequestState 并加入 self.requests
        │
        ├─── ④ 更新已缓存请求 (scheduled_cached_reqs)
        │         ├─ 更新 num_computed_tokens
        │         ├─ 更新 block_ids（追加或替换）
        │         └─ 更新 input_batch 的 block_table
        │
        └─── ⑤ 将新请求添加到 input_batch (add_request)
```

下面逐步详解。

### 2.3 第一步：删除已完成的请求

```python
# vllm/v1/worker/gpu_model_runner.py
def _update_states(self, scheduler_output: "SchedulerOutput") -> Callable | None:
    """
    根据调度器输出更新缓存状态和持久化批处理结构。
    更新后的状态会被 _prepare_inputs 函数用于创建模型所需的 GPU 输入张量。
    """
    # 从缓存状态中移除已完成的请求
    for req_id in scheduler_output.finished_req_ids:
        self.requests.pop(req_id, None)

    # 从持久化批处理结构中移除已完成的请求
    for req_id in scheduler_output.finished_req_ids:
        self.input_batch.remove_request(req_id)
```

被终止的请求主要包括两类：

| 类型 | 说明 |
|------|------|
| **自然结束** | 在当前生成过程中输出了终止符（如 `eos_token`）或达到最大长度限制 |
| **强制终止** | 因用户主动中止、超时、被抢占且无法恢复或其他异常情况导致退出 |

这类请求一旦完成或被取消，其在 `input_batch` 中占用的资源必须及时释放，以确保后续调度能够高效复用内存空间，避免资源泄漏。

图示说明（以释放 req1 为例）：

```
释放前 input_batch:
┌─────────────────────────────────────────┐
│ 行 0: req1 的 token_ids [101,102,103...]│ ← 将被清除
│ 行 1: req2 的 token_ids [201,202,203...]│
│ 行 2: req3 的 token_ids [301,302,...]   │
└─────────────────────────────────────────┘

释放后 input_batch:
┌─────────────────────────────────────────┐
│ 行 0: (空，可复用)                       │ ← 已释放
│ 行 1: req2 的 token_ids [201,202,203...]│
│ 行 2: req3 的 token_ids [301,302,...]   │
└─────────────────────────────────────────┘
```

### 2.4 第二步：移除未被调度的请求

一些请求在当前步骤中未被调度（例如因为资源不足），因此也需要从 `input_batch` 中移除，但仍保留在 `self.requests` 中，以便未来某一步重新被调度时再加回 batch。

```python
def _update_states(self, scheduler_output: "SchedulerOutput") -> Callable | None:
    # ...（接上文）

    # scheduled_req_ids：本轮被实际调度的请求 ID
    scheduled_req_ids = scheduler_output.num_scheduled_tokens.keys()
    # cached_req_ids：当前 input_batch 中已记录的活跃请求 ID
    cached_req_ids = self.input_batch.req_id_to_index.keys()
    # resumed_req_ids：从抢占中恢复的请求
    resumed_req_ids = scheduler_output.scheduled_cached_reqs.resumed_req_ids

    # 计算未被调度的请求集合
    unscheduled_req_ids = cached_req_ids - (scheduled_req_ids - resumed_req_ids)

    # 从 input_batch 中移除，但保留在 self.requests 中
    for req_id in unscheduled_req_ids:
        self.input_batch.remove_request(req_id)
```

计算逻辑的解释：
- `scheduled_req_ids`：本轮实际有 token 被安排执行的请求
- `cached_req_ids`：当前 `input_batch` 中存在的请求
- `cached_req_ids - scheduled_req_ids`：在 batch 中但本轮未被调度的请求 → 需要移除

> **关键区别**：已完成的请求会从 `self.requests` 和 `input_batch` 中**同时**删除（彻底清除）；而未调度的请求只从 `input_batch` 中移除（保留缓存状态，等待后续恢复）。

### 2.5 第三步：处理新增请求

本轮新增的请求包含两类：
1. **全新请求**：首次被调度，来自 waiting 队列
2. **恢复类请求**：此前被抢占或暂停，现在重新执行

对于新请求，系统会将其信息封装为 `CachedRequestState` 并保存：

```python
def _update_states(self, scheduler_output: "SchedulerOutput") -> Callable | None:
    # ...（接上文）

    reqs_to_add: list[CachedRequestState] = []

    # 处理新增请求
    for new_req_data in scheduler_output.scheduled_new_reqs:
        req_id = new_req_data.req_id
        sampling_params = new_req_data.sampling_params

        # 如果使用随机种子采样，创建独立的随机数生成器
        if (sampling_params
            and sampling_params.sampling_type == SamplingType.RANDOM_SEED):
            generator = torch.Generator(device=self.device)
            generator.manual_seed(sampling_params.seed)
        else:
            generator = None

        # 创建请求的缓存状态对象
        req_state = CachedRequestState(
            req_id=req_id,
            prompt_token_ids=new_req_data.prompt_token_ids,  # 用户输入
            sampling_params=sampling_params,
            generator=generator,
            block_ids=new_req_data.block_ids,                # 分配的物理块 ID
            num_computed_tokens=new_req_data.num_computed_tokens,  # 已计算 token 数
            output_token_ids=[],                             # 初始为空
            lora_request=new_req_data.lora_request,
            # ... 其他字段
        )
        self.requests[req_id] = req_state
        reqs_to_add.append(req_state)
```

`CachedRequestState` 中几个重要参数的含义：

| 参数 | 含义 |
|------|------|
| `prompt_token_ids` | 用户的原始输入 token ID 序列 |
| `num_computed_tokens` | 已通过前向计算写入 KV Cache 的 token 数量。如果不能一次处理完所有 prompt tokens，需要分批处理（即 Chunked Prefill） |
| `block_ids` | 调度器为该请求分配的物理显存 block ID 列表 |
| `output_token_ids` | 已生成的输出 token（新请求初始化为空列表） |

图示说明（新增 req2 到系统中）：

```
当前状态:
self.requests = {
    "req1": CachedRequestState(block_ids=[31,32,33], num_computed_tokens=5, ...)
}

scheduler_output.scheduled_new_reqs = [
    NewRequestData(req_id="req2", prompt_token_ids=[201,202,203,204], block_ids=[41,42], ...)
]

更新后:
self.requests = {
    "req1": CachedRequestState(block_ids=[31,32,33], num_computed_tokens=5, ...),
    "req2": CachedRequestState(block_ids=[41,42], num_computed_tokens=0, ...)  ← 新增
}
```

### 2.6 第四步：更新已缓存请求的块表

对于已经执行过的请求（`scheduled_cached_reqs`），需要更新其在 `self.requests` 中的状态，最关键的是**显存页表**（block_ids）的更新。

根据请求是否曾被抢占，分为两种情况：

```python
def _update_states(self, scheduler_output: "SchedulerOutput") -> Callable | None:
    # ...（接上文）

    req_data = scheduler_output.scheduled_cached_reqs
    for i, req_id in enumerate(req_data.req_ids):
        req_state = self.requests[req_id]
        num_computed_tokens = req_data.num_computed_tokens[i]
        new_block_ids = req_data.new_block_ids[i]
        resumed_from_preemption = req_id in req_data.resumed_req_ids

        # 更新已计算的 token 数
        req_state.num_computed_tokens = num_computed_tokens

        # 更新块 ID
        if not resumed_from_preemption:
            if new_block_ids is not None:
                # 情况1：正常运行的请求 → 追加新块
                for block_ids, new_ids in zip(req_state.block_ids, new_block_ids):
                    block_ids.extend(new_ids)
        else:
            # 情况2：从抢占中恢复 → 替换整个块表
            assert new_block_ids is not None
            req_state.block_ids = new_block_ids

        # 检查是否需要重新加入 input_batch
        req_index = self.input_batch.req_id_to_index.get(req_id)
        if req_index is None:
            # 需要重新添加到 input_batch
            reqs_to_add.append(req_state)
            continue

        # 如果已在 input_batch 中，直接更新块表
        self.input_batch.num_computed_tokens_cpu[req_index] = num_computed_tokens
        if new_block_ids is not None:
            self.input_batch.block_table.append_row(new_block_ids, req_index)
```

**两种块表更新方式的区别**：

| 情况 | 原因 | 操作 |
|------|------|------|
| 正常请求（未被抢占） | 原有的 block 资源仍然有效 | `extend`：追加新块到末尾 |
| 恢复请求（曾被抢占） | 原有的 block 可能已被回收/复用 | 直接**替换**为新分配的完整块表 |

图示说明（正常请求新增块）：

```
更新前 req1 的 block_ids:
[31, 32, 33]
 ↓   ↓   ↓
┌───┬───┬───┐
│B31│B32│B33│  每个块能存 block_size 个 token 的 KV Cache
└───┴───┴───┘
token: 0,1  2,3  4,5    (假设 block_size = 2)

当前需要处理第7个token，已有的3个block不够用 → 调度器分配新块45

更新后 req1 的 block_ids:
[31, 32, 33, 45]        ← extend([45])
 ↓   ↓   ↓   ↓
┌───┬───┬───┬───┐
│B31│B32│B33│B45│
└───┴───┴───┴───┘
token: 0,1  2,3  4,5  6,7
```

### 2.7 第五步：将新请求添加到 InputBatch

最后，将所有需要加入的请求（新请求 + 恢复的请求）通过 `add_request` 正式加入 `input_batch`：

```python
def _update_states(self, scheduler_output: "SchedulerOutput") -> Callable | None:
    # ...（接上文）

    # 将新增或恢复的请求添加到持久化批处理
    for request in reqs_to_add:
        self.input_batch.add_request(request)

    # 压缩批处理结构，填补已删除请求留下的空隙
    self.input_batch.condense()
```

`add_request` 函数的核心工作：

```python
# vllm/v1/worker/gpu_input_batch.py（简化展示）
def add_request(self, request: CachedRequestState) -> int:
    # 1. 分配行索引
    req_index = self._register_add_request(request)
    self.req_id_to_index[request.req_id] = req_index

    # 2. 拷贝 prompt token IDs 到 token_ids_cpu 的对应行
    num_prompt_tokens = len(request.prompt_token_ids)
    self.token_ids_cpu[req_index, :num_prompt_tokens] = request.prompt_token_ids

    # 3. 拷贝已生成的 output token IDs
    start_idx = num_prompt_tokens
    end_idx = start_idx + len(request.output_token_ids)
    self.token_ids_cpu[req_index, start_idx:end_idx] = request.output_token_ids

    # 4. 记录已计算的 token 数
    self.num_computed_tokens_cpu[req_index] = request.num_computed_tokens

    # 5. 添加块表映射
    self.block_table.add_row(request.block_ids, req_index)

    # 6. 设置采样参数（温度、top_p、top_k 等）
    # ...

    return req_index
```

图示说明（add_request 后的 input_batch 状态）：

```
input_batch.token_ids_cpu:
          ┌── max_model_len ──────────────────────────────┐
          │                                               │
行 0 (req1): [101, 102, 103, 104, 105, 501, 0, 0, 0, ...]
              ├── prompt_token_ids ──┤ ├out┤
行 1 (req2): [201, 202, 203, 204, 0, 0, 0, 0, 0, 0, ...]
              ├── prompt_token_ids ─┤
行 2 (空):   [  0,   0,   0,   0, 0, 0, 0, 0, 0, 0, ...]

input_batch.num_computed_tokens_cpu:
行 0 (req1): 5     ← 已经计算了5个token的KV
行 1 (req2): 0     ← 新请求，还没计算
行 2 (空):   0

input_batch.block_table (每行对应一个请求的物理块列表):
行 0 (req1): [31, 32, 33, 45, 0, 0, ...]
行 1 (req2): [41, 42, 0, 0, 0, 0, ...]
行 2 (空):   [ 0,  0, 0, 0, 0, 0, ...]
```

### 2.8 _update_states 小结

`_update_states` 完成后，`input_batch` 精确反映了当前步需要执行的所有请求及其资源分配情况。具体包括：

- 每个请求的完整 token 序列（prompt + 已生成的 output）
- 每个请求使用的物理 block ID 列表
- 每个请求已计算的 token 数量
- 采样参数等元信息

这些信息是下一阶段 `_prepare_inputs` 构建 GPU 张量的基础。

---

## 3. 第二阶段：模型输入构建 _prepare_inputs

当请求状态更新完毕后，`_prepare_inputs` 函数根据最新状态构建模型执行所需的 GPU 输入张量。

### 3.1 整体流程概览

```python
# vllm/v1/worker/gpu_model_runner.py（简化展示）
def _prepare_inputs(
    self,
    scheduler_output: "SchedulerOutput",
    num_scheduled_tokens: np.ndarray,  # 每个请求本轮调度的 token 数
) -> tuple[torch.Tensor, ...]:
    total_num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
    num_reqs = self.input_batch.num_reqs

    # ① 启动 block_table 从 CPU 到 GPU 的异步拷贝（先发起，后续可与 CPU 计算重叠）
    self.input_batch.block_table.commit_block_table(num_reqs)

    # ② 计算 req_indices（每个 token 属于哪个请求）
    req_indices = np.repeat(self.arange_np[:num_reqs], num_scheduled_tokens)

    # ③ 计算 positions（每个 token 在其请求中的位置）
    positions_np = (
        self.input_batch.num_computed_tokens_cpu[req_indices]
        + self.query_pos.np[:total_num_scheduled_tokens]
    )

    # ④ 计算 token_indices 并构建 input_ids
    token_indices = positions_np + req_indices * self.input_batch.token_ids_cpu.shape[1]
    torch.index_select(
        self.input_batch.token_ids_cpu_tensor.flatten(), 0,
        torch.from_numpy(token_indices),
        out=self.input_ids.cpu[:total_num_scheduled_tokens]
    )

    # ⑤ 构建 query_start_loc
    self.query_start_loc.np[0] = 0
    self.query_start_loc.np[1:num_reqs+1] = cu_num_tokens  # 累积和

    # ⑥ 计算 slot_mapping
    self.input_batch.block_table.compute_slot_mapping(...)

    # ⑦ 拷贝所有张量到 GPU
    # ...
```

### 3.2 构建 input_ids：从二维矩阵中提取本轮需要处理的 token

`input_batch.token_ids_cpu_tensor` 是一个二维矩阵，形状为 `[max_num_reqs, max_model_len]`。但模型前向推理需要的是一个**一维扁平化**的 token ID 序列，只包含本轮需要计算的 token。

如何从二维矩阵中精确提取？关键在于 `token_indices` 的计算：

```python
# token_indices 的计算公式
token_indices = positions_np + req_indices * self.input_batch.token_ids_cpu.shape[1]
#               ↑                ↑                       ↑
#         token在该请求中      该请求在矩阵中          每行的宽度
#         的列偏移(position)   的行号 × M              (M = max_model_len)
```

**举例说明**：假设 `max_model_len = 32`，本轮需要处理 3 个请求的 token：

| 请求 | 请求行号 | 本轮处理的 position | token_indices 计算 |
|------|---------|-------------------|-------------------|
| req0 | 0 | position = 5 | 5 + 0 × 32 = **5** |
| req1 | 1 | position = 3 | 3 + 1 × 32 = **35** |
| req2 | 2 | position = 7 | 7 + 2 × 32 = **71** |

然后用 `torch.index_select` 从展平后的一维 `token_ids_cpu_tensor`（长度 = max_num_reqs × max_model_len）中按这些索引取出对应的 token ID。

图示说明：

```
token_ids_cpu_tensor（展平后）:
索引:  0    1    2    3    4    5    6  ... 31   32   33   34   35  ... 63  64  ...  71
值: [101, 102, 103, 104, 105, 501,  0, ...  0, 201, 202, 203, 204, ...  0, 301,..., 308]
      ├────── req0 (行0) ──────┤          ├────── req1 (行1) ──────┤   ├── req2 ──┤

token_indices = [5, 35, 71]

index_select 的结果 → input_ids_cpu = [501, 204, 308]
                                        ↑    ↑    ↑
                                     req0  req1  req2 本轮需要计算的token
```

**更完整的例子**（多个 token 的情况）：

假设本轮调度：
- 请求 A：处理最后 2 个 token（position 2 和 3），token ID 为 103、104
- 请求 B：处理全部 3 个 token（position 0、1、2），token ID 为 201、202、203

```
num_scheduled_tokens = [2, 3]
req_indices = [0, 0, 1, 1, 1]  ← 前2个属于请求A，后3个属于请求B

positions_np = [2, 3, 0, 1, 2]  ← 每个token在其请求中的位置

token_indices = [2, 3, 32, 33, 34]  (假设 M=32)

index_select 结果 → input_ids_cpu = [103, 104, 201, 202, 203]
```

### 3.3 构建 query_start_loc：标记每个请求的边界

`query_start_loc` 是一个形状为 `[num_reqs + 1]` 的数组，记录每个请求在扁平化 token 序列中的**起始位置**（前缀和形式）。Attention 算子通过它来区分不同请求的 token 范围。

```python
# 构建 query_start_loc
# num_scheduled_tokens = [2, 3] → cu_num_tokens（累积和） = [2, 5]
self.query_start_loc.np[0] = 0
self.query_start_loc.np[1:num_reqs+1] = cu_num_tokens
# 结果: query_start_loc = [0, 2, 5]
```

**含义**：
- 请求 0 的 token 范围：`input_ids[0:2]` → 2 个 token
- 请求 1 的 token 范围：`input_ids[2:5]` → 3 个 token

更一般地，对于 5 个请求，`query_start_loc = [0, 1, 4, 6, 9, 16]` 意味着：

| 请求编号 | token 起始索引 | token 结束索引 | token 数量 |
|---------|--------------|--------------|-----------|
| 0 | 0 | 1 | 1 |
| 1 | 1 | 4 | 3 |
| 2 | 4 | 6 | 2 |
| 3 | 6 | 9 | 3 |
| 4 | 9 | 16 | 7 |

**为什么需要 query_start_loc？**

在 Attention 计算中，所有请求的 token 被拼接为一个大的一维序列统一处理（这就是 Continuous Batching 的核心思想）。但每个请求的注意力计算是独立的（请求 A 的 token 不应该 attend 到请求 B 的 token）。`query_start_loc` 就像每个请求之间的"界碑"，帮助 Attention 算子划分边界。

图示说明：

```
total_num_tokens = 16（来自5个请求）

input_ids（扁平化）:
[t0 | t1, t2, t3 | t4, t5 | t6, t7, t8 | t9, t10, t11, t12, t13, t14, t15]
 ↑    ↑           ↑        ↑            ↑
 │    │           │        │            └── query_start_loc[4] = 9
 │    │           │        └── query_start_loc[3] = 6
 │    │           └── query_start_loc[2] = 4
 │    └── query_start_loc[1] = 1
 └── query_start_loc[0] = 0

Embedding 后: shape = [16, hidden_dim]

提取请求1的embedding:
embeddings[query_start_loc[1] : query_start_loc[2], :]  →  embeddings[1:4, :]
shape = [3, hidden_dim]  ← 请求1有3个token
```

### 3.4 计算 slot_mapping：定位每个 token 在 KV Cache 中的物理位置

#### 为什么需要 slot_mapping？

KV Cache 的显存按**块**（Block）管理。每个 Block 的大小为 `block_size`（单位：token 数），能存储 `block_size` 个 token 的 Key 和 Value 向量。

整个 KV Cache 的显存空间为：

```
KV Cache 总大小 = num_layers × num_blocks × block_size × num_kv_heads × head_size × 2 × dtype_bytes
                                                                                      ↑
                                                                              K 和 V 两个矩阵
```

要定位某个 token 的 KV Cache 存储位置，需要知道两个信息：
1. 该 token 属于哪个物理 Block（`block_id`）
2. 该 token 在 Block 内的偏移量（`block_offset`）

**slot_mapping** 将这两个信息编码为一个整数：

```
slot = block_id × block_size + block_offset
```

#### 计算过程

```python
# vllm/v1/worker/block_table.py（概念性展示）
def compute_slot_mapping(self, req_indices, positions):
    # 第一步：计算每个token属于请求块表中的第几个块（逻辑块号）
    block_table_indices = (
        req_indices * self.max_num_blocks_per_req
        + positions // self.block_size
    )

    # 第二步：查表获取物理块号
    block_numbers = self.block_table_np.ravel()[block_table_indices]

    # 第三步：计算块内偏移
    block_offsets = positions % self.block_size

    # 第四步：计算最终的 slot 值
    slot_mapping = block_numbers * self.block_size + block_offsets
```

**详细举例**：

假设 `block_size = 2`，请求 req1 使用了 3 个 Block（block_ids = [31, 32, 33]），本轮需要处理 position 3、4、5 的 token：

```
positions = [3, 4, 5]

第一步：逻辑块号 = positions // block_size = [3//2, 4//2, 5//2] = [1, 2, 2]

第二步：查块表
  req1 的块表: [31, 32, 33]
  block_numbers = [块表[1], 块表[2], 块表[2]] = [32, 33, 33]

第三步：块内偏移 = positions % block_size = [3%2, 4%2, 5%2] = [1, 0, 1]

第四步：slot_mapping = block_numbers × block_size + block_offsets
                     = [32×2+1, 33×2+0, 33×2+1]
                     = [65, 66, 67]
```

图示说明：

```
Block 31 (物理块):     Block 32 (物理块):     Block 33 (物理块):
┌───────┬───────┐     ┌───────┬───────┐     ┌───────┬───────┐
│slot 62│slot 63│     │slot 64│slot 65│     │slot 66│slot 67│
│token 0│token 1│     │token 2│token 3│     │token 4│token 5│
└───────┴───────┘     └───────┴───────┘     └───────┴───────┘
                              ↑   ↑                  ↑   ↑
                        position 2  position 3   position 4  position 5
```

对于 position = 3：
- 逻辑块号 = 3 // 2 = 1 → 物理块 = 块表[1] = 32
- 块内偏移 = 3 % 2 = 1
- slot = 32 × 2 + 1 = 65 ✓

### 3.5 _prepare_inputs 输出总结

`_prepare_inputs` 完成后，以下关键张量已经准备就绪并被传输到 GPU：

| 张量名称 | 形状 | 含义 |
|---------|------|------|
| `input_ids` | [total_num_scheduled_tokens] | 本轮所有待处理的 token ID（扁平化） |
| `positions` | [total_num_scheduled_tokens] | 每个 token 在其所属请求中的位置编号 |
| `query_start_loc` | [num_reqs + 1] | 每个请求 token 的起始偏移（前缀和） |
| `block_table` | [num_reqs, max_num_blocks_per_req] | 请求到物理 block 的映射表 |
| `slot_mapping` | [total_num_scheduled_tokens] | 每个 token 在 KV Cache 中的精确物理位置 |
| `seq_lens` | [num_reqs] | 每个请求的总序列长度（= num_computed_tokens + num_scheduled_tokens） |

这些信息是 PagedAttention 正确读写 KV Cache 所必需的。

---

## 4. 第三阶段：PagedAttention 如何使用这些输入

### 4.1 从 input_ids 到 Attention 计算

当上述张量准备完毕后，模型前向推理开始执行：

```
input_ids: [total_num_tokens]
     │
     ▼
Embedding Layer
     │ → embeddings: [total_num_tokens, hidden_dim]
     ▼
Linear Layer (W_q, W_k, W_v)
     │ → query: [total_num_tokens, num_heads × head_dim]
     │ → key:   [total_num_tokens, num_kv_heads × head_dim]
     │ → value: [total_num_tokens, num_kv_heads × head_dim]
     ▼
PagedAttention
     │ → 使用 block_table + slot_mapping 读写 KV Cache
     │ → 计算 attention output
     ▼
后续 FFN 层...
     │
     ▼
最终 Logits → Sampling → output_token_ids
```

### 4.2 KV Cache 的写入过程（Prefill 阶段）

在 Prefill 阶段，新计算出的 Key 和 Value 需要被写入 KV Cache。PagedAttention 使用 `query_start_loc` 和 `slot_mapping` 来确定写入位置：

```python
# 以下是概念性伪代码，用于说明 PagedAttention 的工作原理
# 实际实现使用 CUDA kernel 高效并行执行

for req_i in range(num_reqs):
    # 通过 query_start_loc 切分每个请求的 K/V
    start = query_start_loc[req_i]
    end = query_start_loc[req_i + 1]

    req_k = key[start:end]      # 当前请求的所有新 Key
    req_v = value[start:end]    # 当前请求的所有新 Value

    # 获取该请求的块表
    blocks = block_table[req_i]

    # 将 K/V 按 slot_mapping 写入物理位置
    for token_idx in range(end - start):
        slot = slot_mapping[start + token_idx]
        block_id = slot // block_size
        offset_in_block = slot % block_size

        # 写入 KV Cache 的对应物理位置
        kv_cache[block_id, :num_kv_heads, offset_in_block, :head_dim] = req_k[token_idx]
        # （Value 类似）
```

### 4.3 KV Cache 的读取过程（Decode 阶段）

在 Decode 阶段，需要读取该请求之前所有 token 的 KV Cache 来计算注意力：

```python
# 伪代码：Decode 阶段的注意力计算
for req_i in range(num_reqs):
    # 获取当前请求的 query（decode 阶段只有1个新token）
    q = query[query_start_loc[req_i]]  # shape: [1, num_heads, head_dim]

    # 获取该请求的序列长度和块表
    seq_len = seq_lens[req_i]
    blocks = block_table[req_i]
    num_blocks_needed = (seq_len + block_size - 1) // block_size

    # 从 KV Cache 中读取所有历史 K/V
    all_keys = []
    all_values = []
    for blk_idx in range(num_blocks_needed):
        block_id = blocks[blk_idx]
        tokens_in_block = min(block_size, seq_len - blk_idx * block_size)
        all_keys.append(kv_cache[block_id, :, :tokens_in_block, :])
        all_values.append(...)

    # 计算 attention: softmax(Q @ K^T / sqrt(d)) @ V
    # （实际使用 FlashAttention 等优化实现）
```

### 4.4 完整流程的伪代码

为了更深入理解 PagedAttention 为何需要前面准备的所有信息，下面展示一个完整的简化伪代码：

```python
# 完整的 PagedAttention 工作流程（伪代码）
def paged_attention_forward(
    input_ids,           # [total_num_tokens]
    query_start_loc,     # [num_reqs + 1]
    block_table,         # [num_reqs, max_num_blocks]
    slot_mapping,        # [total_num_tokens]
    seq_lens,            # [num_reqs]
    kv_cache,            # [num_blocks, 2, num_kv_heads, block_size, head_dim]
    block_size,          # 每个块的 token 容量
):
    # === 第一步：Embedding + 线性变换 ===
    embeddings = embedding_layer(input_ids)   # [total_num_tokens, hidden_dim]
    query = embeddings @ W_q                  # [total_num_tokens, num_heads * head_dim]
    key = embeddings @ W_k                    # [total_num_tokens, num_kv_heads * head_dim]
    value = embeddings @ W_v                  # [total_num_tokens, num_kv_heads * head_dim]

    # === 第二步：将新的 K/V 写入 KV Cache ===
    for req_i in range(num_reqs):
        start = query_start_loc[req_i]
        end = query_start_loc[req_i + 1]
        seq_length = seq_lens[req_i]

        # 切分当前请求的 K/V
        req_k = key[start:end]
        req_v = value[start:end]

        # 获取该请求所有的 block
        blocks = block_table[req_i]

        # 将 K/V 写入对应的物理块位置
        for blk_idx in range((seq_length + block_size - 1) // block_size):
            blk_id = blocks[blk_idx]
            pos_in_blk = blk_idx * block_size
            chunk_len = min(block_size, seq_length - pos_in_blk)
            if chunk_len <= 0:
                break

            global_token_offset = start + pos_in_blk
            slot = slot_mapping[global_token_offset : global_token_offset + chunk_len]
            slot_in_block = slot % block_size

            for token_idx in range(chunk_len):
                kv_cache[blk_id, 0, :, slot_in_block[token_idx]] = req_k[pos_in_blk + token_idx]
                kv_cache[blk_id, 1, :, slot_in_block[token_idx]] = req_v[pos_in_blk + token_idx]

    # === 第三步：计算注意力输出 ===
    output = compute_attention(query, kv_cache, block_table, seq_lens, block_size)

    return output
```

> **重要说明**：以上只是为了理解流程的伪代码。实际的 Attention 实现中（如 FlashAttention），加载和计算是**同时进行**的——FlashAttention 将 K/V 分块加载到 SRAM 中，每加载一块就立即计算对应的注意力分数，而不是先加载所有 K/V 再计算。这种方式大幅减少了显存访问（HBM I/O），是 FlashAttention 相比朴素实现快数倍的关键原因。

---

## 5. 总结

在本节课程中，`SchedulerOutput`（调度结果）经历了从 `_update_states` 到 `_prepare_inputs`，再到模型执行阶段的完整流程：

### 5.1 三个阶段的职责

```
┌──────────────────────────────────────────────────────────────────────┐
│                                                                      │
│  阶段一：_update_states                                              │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │ 输入：SchedulerOutput                                          │ │
│  │ 输出：更新后的 input_batch（请求集合、块表、token序列）          │ │
│  │                                                                │ │
│  │ 具体操作：                                                      │ │
│  │   1. 清理已完成的请求                                           │ │
│  │   2. 移除本轮未被调度的请求                                      │ │
│  │   3. 更新 block_table，处理新增或恢复的请求                      │ │
│  └────────────────────────────────────────────────────────────────┘ │
│         │                                                            │
│         ▼                                                            │
│  阶段二：_prepare_inputs                                             │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │ 输入：更新后的 input_batch                                      │ │
│  │ 输出：GPU 上的输入张量                                          │ │
│  │                                                                │ │
│  │ 具体操作：                                                      │ │
│  │   1. 拷贝 block_table 到 GPU                                   │ │
│  │   2. 计算 token_indices，构建 input_ids                        │ │
│  │   3. 构建 query_start_loc（请求边界标记）                       │ │
│  │   4. 计算 slot_mapping（token → KV Cache 物理位置）             │ │
│  └────────────────────────────────────────────────────────────────┘ │
│         │                                                            │
│         ▼                                                            │
│  阶段三：model.forward() + sampling                                  │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │ 输入：input_ids, positions, block_table, slot_mapping, ...     │ │
│  │ 输出：ModelRunnerOutput (sampled_token_ids, logprobs)          │ │
│  │                                                                │ │
│  │ 具体操作：                                                      │ │
│  │   1. Embedding: token_ids → hidden_states                      │ │
│  │   2. Attention: 使用 block_table 读写 KV Cache                 │ │
│  │   3. FFN: 全连接变换                                           │ │
│  │   4. Sampling: logits → next_token_ids                        │ │
│  └────────────────────────────────────────────────────────────────┘ │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

### 5.2 关键数据结构关系

```
block_table（每个请求的块列表）:
  req_id="req1" → block_ids = [31, 32, 33, 45]
  req_id="req2" → block_ids = [41, 42]

      ↓ 通过 positions // block_size 定位逻辑块号
      ↓ 通过 block_table[req_idx][逻辑块号] 获取物理块号
      ↓ 通过 positions % block_size 获取块内偏移

slot_mapping（每个 token 的 KV Cache 物理位置）:
  slot = 物理块号 × block_size + 块内偏移

      ↓ PagedAttention 使用 slot_mapping 读写 KV Cache

kv_cache（物理显存）:
  kv_cache[block_id, layer, num_kv_heads, offset, head_dim]
```

### 5.3 核心设计思想

1. **持久化批处理**（Persistent Batch）：`input_batch` 预分配固定大小的内存，每步只做增量更新，避免频繁的内存分配和释放
2. **分页式 KV Cache 管理**：通过 `block_table` 和 `slot_mapping` 实现类似操作系统虚拟内存的页表机制，允许非连续存储和动态扩展
3. **CPU-GPU 异步传输**：先发起 `block_table` 的 GPU 拷贝，再在 CPU 上计算 `token_indices` 等，实现计算和数据传输的重叠

---

## 6. 练习：为 ModelRunner 添加推理耗时统计

### 练习目标

在 `GPUModelRunner.execute_model()` 中添加每个阶段的耗时统计，帮助理解推理过程中各阶段的时间占比。

### 练习步骤

1. 打开文件 `vllm/v1/worker/gpu_model_runner.py`
2. 找到 `execute_model` 方法
3. 在三个关键阶段前后添加时间戳记录
4. 每隔 N 步打印一次统计信息

### 参考实现

在 `execute_model` 方法中添加如下修改：

```python
import time

# 在 GPUModelRunner 类中添加一个计数器（__init__ 中）
# self._step_count = 0
# self._timing_stats = {"update_states": 0.0, "prepare_inputs": 0.0, "forward": 0.0}

@torch.inference_mode()
def execute_model(self, scheduler_output, intermediate_tensors=None):
    self._step_count += 1

    # 阶段一计时
    t0 = time.perf_counter()
    self._update_states(scheduler_output)
    t1 = time.perf_counter()

    # 阶段二计时
    logits_indices, spec_decode_metadata = self._prepare_inputs(
        scheduler_output, num_scheduled_tokens_np
    )
    t2 = time.perf_counter()

    # 阶段三计时（包含 GPU 同步）
    hidden_states = self.model(...)
    torch.cuda.synchronize()  # 等待 GPU 完成
    t3 = time.perf_counter()

    # 累积统计
    self._timing_stats["update_states"] += (t1 - t0)
    self._timing_stats["prepare_inputs"] += (t2 - t1)
    self._timing_stats["forward"] += (t3 - t2)

    # 每100步打印一次
    if self._step_count % 100 == 0:
        total = sum(self._timing_stats.values())
        print(f"\n=== 推理耗时统计 (最近100步平均) ===")
        print(f"  _update_states:  {self._timing_stats['update_states']/100*1000:.2f} ms "
              f"({self._timing_stats['update_states']/total*100:.1f}%)")
        print(f"  _prepare_inputs: {self._timing_stats['prepare_inputs']/100*1000:.2f} ms "
              f"({self._timing_stats['prepare_inputs']/total*100:.1f}%)")
        print(f"  model.forward:   {self._timing_stats['forward']/100*1000:.2f} ms "
              f"({self._timing_stats['forward']/total*100:.1f}%)")
        print(f"  总计:            {total/100*1000:.2f} ms/step")
        # 重置统计
        self._timing_stats = {"update_states": 0.0, "prepare_inputs": 0.0, "forward": 0.0}

    # ... 后续采样和返回
```

### 预期输出示例

```
=== 推理耗时统计 (最近100步平均) ===
  _update_states:  0.15 ms (1.2%)
  _prepare_inputs: 0.42 ms (3.4%)
  model.forward:   11.73 ms (95.4%)
  总计:            12.30 ms/step
```

### 思考题

- 为什么 `model.forward` 占了绝大部分时间？
- 如果 `_update_states` 或 `_prepare_inputs` 占比过高，可能说明什么问题？
- `torch.cuda.synchronize()` 会对实际推理性能有什么影响？在生产环境中应该如何处理？

---

## 7. 本章 Q&A 自测

**Q1：`_update_states` 方法的主要职责是什么？它为什么要先删除再添加请求？**

<details>
<summary>参考答案</summary>

`_update_states` 的主要职责是根据 `SchedulerOutput` 更新 `ModelRunner` 内部的请求状态和 `input_batch` 结构，使其精确反映当前步需要执行的请求集合。

之所以先删除再添加，是因为：

1. **释放资源**：已完成的请求不再参与后续计算，其占用的 `input_batch` 行应尽早释放，以便新请求复用
2. **避免状态冲突**：在极端情况下，一个请求可能被 abort 后以相同 ID 重新提交，先删除旧状态可避免混淆
3. **保证一致性**：移除未调度请求后，`input_batch` 中只保留本轮实际参与计算的请求，不会浪费 GPU 计算资源

执行顺序为：删除已完成 → 移除未调度 → 创建新请求状态 → 更新已缓存请求 → add_request 到 input_batch → condense 压缩空隙。

</details>

---

**Q2：新增请求和从抢占中恢复的请求，在块表更新时有什么区别？为什么？**

<details>
<summary>参考答案</summary>

- **新增请求**：直接使用调度器分配的 `block_ids` 创建全新的块表
- **正常运行的已缓存请求**：使用 `extend` 操作，在现有块表末尾追加新分配的 block
- **从抢占中恢复的请求**：使用 `replace` 操作，直接替换整个块表

原因：
- 正常运行的请求：原有的 block 仍然有效（KV Cache 数据还在），只需追加新块来容纳新增的 token
- 从抢占恢复的请求：原有的 block 可能已经被系统回收并分配给其他请求使用，原有的 KV Cache 数据已经丢失，因此需要完全替换为新分配的块，后续需要重新计算 KV Cache

</details>

---

**Q3：`token_indices` 的计算公式 `positions + req_indices × max_model_len` 为什么能从扁平化的 `token_ids_cpu_tensor` 中正确取出目标 token？**

<details>
<summary>参考答案</summary>

`token_ids_cpu_tensor` 是一个 `[max_num_reqs, max_model_len]` 的二维矩阵，flatten 后变成长度为 `max_num_reqs × max_model_len` 的一维数组。

在这个一维数组中，第 `req_idx` 行、第 `pos` 列的元素对应的索引为：
```
index = req_idx × max_model_len + pos
```

这正是 `token_indices = positions + req_indices × max_model_len` 的计算结果。

举例：`max_model_len = 32`
- 请求 0 的第 5 个 token：index = 0 × 32 + 5 = 5
- 请求 1 的第 3 个 token：index = 1 × 32 + 3 = 35
- 请求 2 的第 7 个 token：index = 2 × 32 + 7 = 71

这种计算方式本质上就是将二维索引 `[row, col]` 转换为一维索引的标准公式。

</details>

---

**Q4：`query_start_loc` 的作用是什么？如果没有它，Attention 计算会出什么问题？**

<details>
<summary>参考答案</summary>

`query_start_loc` 记录了每个请求在扁平化 token 序列中的起始位置（前缀和形式），用于在 Attention 计算中区分不同请求的 token 边界。

如果没有 `query_start_loc`：
1. Attention 算子无法知道哪些 token 属于同一个请求
2. 请求 A 的 token 可能会 attend 到请求 B 的 token，产生信息泄漏
3. 无法从扁平化的 embedding 张量中提取出每个请求对应的子序列

具体来说，对于请求 `i`，其 embedding 为：
```
embeddings[query_start_loc[i] : query_start_loc[i+1], :]
```
Attention 也只在这个范围内计算 self-attention（对 Prefill）或 cross-attention（对 Decode 读取历史 KV）。

</details>

---

**Q5：`slot_mapping` 的计算公式是 `block_id × block_size + block_offset`，请解释每个分量的含义。**

<details>
<summary>参考答案</summary>

- **block_id**：该 token 对应的物理 Block 编号。通过 `positions // block_size` 得到逻辑块号，再查块表得到物理块号
- **block_size**：每个 Block 能存储的 token 数量。例如 `block_size = 16` 表示每个块能存 16 个 token 的 KV Cache
- **block_offset**：该 token 在 Block 内的偏移位置，通过 `positions % block_size` 计算

最终的 `slot` 值给出了该 token 在整个 KV Cache 线性地址空间中的精确位置。PagedAttention 内核使用这个 slot 值直接定位到 KV Cache 张量中的对应位置进行读写。

举例：`block_size = 16`，某 token 位于物理块 5、块内偏移 3：
```
slot = 5 × 16 + 3 = 83
```
这意味着该 token 的 KV Cache 存储在 KV Cache 张量的第 83 个 slot 位置。

</details>

---

**Q6：为什么 vLLM 在 `_prepare_inputs` 中要先启动 `block_table` 的 GPU 拷贝，再做 CPU 上的 `token_indices` 计算？**

<details>
<summary>参考答案</summary>

这是一种**计算-通信重叠**（Compute-Communication Overlap）优化：

1. `block_table` 的 CPU → GPU 拷贝是一个异步 DMA（Direct Memory Access）操作，一旦发起，GPU 的 DMA 引擎会独立完成数据传输
2. 在 DMA 传输的同时，CPU 可以继续执行 `token_indices`、`query_start_loc` 等计算
3. 当 CPU 计算完成时，`block_table` 的 GPU 拷贝很可能已经完成

如果按顺序执行：总时间 = 拷贝时间 + CPU 计算时间
通过重叠：总时间 ≈ max(拷贝时间, CPU 计算时间)

这种优化在 vLLM 中很常见，体现了系统级的性能优化思维。

</details>

---

**Q7：请简述 PagedAttention 在 Prefill 阶段和 Decode 阶段分别做了什么？它们对 `block_table` 和 `slot_mapping` 的使用有何不同？**

<details>
<summary>参考答案</summary>

**Prefill 阶段**：
- 目的：处理 prompt 的所有 token，计算并写入完整的 KV Cache
- 使用 `slot_mapping`：将新计算的 K/V 写入 KV Cache 的对应物理位置
- 特点：一次处理多个 token，写入量大

**Decode 阶段**：
- 目的：逐 token 生成，每步只处理 1 个新 token
- 使用 `slot_mapping`：将新 token 的 K/V 写入 KV Cache（单个位置）
- 使用 `block_table`：读取该请求所有历史 block 中的 KV Cache 来计算注意力
- 特点：写入量小（1 个 token），但读取量大（所有历史 token）

核心区别：
- Prefill 主要是**写入** KV Cache（计算密集型，Compute Bound）
- Decode 主要是**读取** KV Cache（访存密集型，Memory Bound）

这也是 vLLM 采用 Continuous Batching 和 Chunked Prefill 策略的原因之一：将 Prefill 和 Decode 混合调度，可以更好地平衡计算和访存的资源利用率。

</details>

---

**Q8：如果一个请求的 prompt 有 2048 个 token，但 `block_size = 16`，那么调度器需要为它分配多少个 Block？如果后续 decode 阶段生成了 100 个新 token，总共需要多少个 Block？**

<details>
<summary>参考答案</summary>

Block 的数量计算公式：`num_blocks = ceil(num_tokens / block_size)`

- Prefill 阶段（2048 个 prompt token）：
  ```
  num_blocks = ceil(2048 / 16) = 128 个 Block
  ```

- 加上 Decode 阶段（100 个新 token）后：
  ```
  总 token 数 = 2048 + 100 = 2148
  num_blocks = ceil(2148 / 16) = 135 个 Block
  ```

  也就是说，Decode 阶段额外需要分配 `135 - 128 = 7` 个新 Block。

注意：在实际实现中，由于 Chunked Prefill，调度器可能不会在第一步就一次性分配 128 个 Block，而是根据每步实际处理的 token 数量逐步分配。这也是为什么 `_update_states` 中需要在每步更新块表的原因。

</details>

---

## 参考资料

- [vLLM 架构概览（官方文档）](https://docs.vllm.ai/en/latest/design/arch_overview.html)
- [图解 vLLM V1 系列2：Executor-Workers 架构](https://zhuanlan.zhihu.com/p/...)
- [vLLM V1: A Major Upgrade to vLLM's Core Architecture（vLLM Blog）](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)
- [vLLM 不知如何开始？看这篇：vLLM 框架快速入门引导](https://zhuanlan.zhihu.com/p/...)
