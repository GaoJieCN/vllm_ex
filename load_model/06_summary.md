# 第 6 章：总结与常见问题

## 这一章要讲什么？

前面 5 章是「**树木**」——每一片叶子（`initialize_model`、注册表、`weight_loader`、融合算子拼装等）都讲清楚了。
这一章是「**森林**」——把整个模型加载机制再从高处俯视一遍，并回答几个常被问到、容易混淆的概念问题。

如果你**只想快速复习**：直接看 6.1 和 6.2。
如果你想**确认理解到位**：在 6.3 自检。

---

## 6.1 一图总览整个加载流程

```
================================================================================
                          vLLM 模型加载完整流程图
================================================================================

[启动入口] vllm serve /path/to/Qwen3-1.7B --tensor-parallel-size 4
                                          │
              ┌───────────────────────────┴───────────────────────────┐
              ▼                                                       ▼
      EngineCore（主进程）                              发 RPC 给所有 Worker
                                                              │
                            ┌─────────────┬─────────────┬────┴────────────┐
                            ▼             ▼             ▼                 ▼
                       Worker 0       Worker 1      Worker 2         Worker 3
                       (GPU 0)        (GPU 1)       (GPU 2)          (GPU 3)
                                          │
                                          │ 接下来每个 Worker 都做一模一样的事
                                          │（只是 tp_rank 不同）
                                          ▼
                          ┌───────────────────────────────┐
                          │  Worker.load_model()           │ ← 第 1 章 §1.2
                          │  (vllm/v1/worker/gpu_worker.py)│
                          └────────────┬───────────────────┘
                                       │
                                       ▼
                          ┌───────────────────────────────────┐
                          │  GPUModelRunner.load_model()      │ ← 第 1 章 §1.3
                          │  (v1/worker/gpu/model_runner.py)  │
                          └────────────┬──────────────────────┘
                                       │
                                       │  get_model_loader(load_config)
                                       │  → DefaultModelLoader
                                       │
                                       ▼
                          ┌──────────────────────────────────┐
                          │  DefaultModelLoader.load_model() │ ← 第 1 章 §1.4
                          │  (model_loader/base_loader.py)   │
                          └────────────┬─────────────────────┘
                                       │
                ┌──────────────────────┼──────────────────────┐
                ▼                      ▼                      ▼
        Step 1: dtype/device   Step 2: initialize_model   Step 3: load_weights
        上下文设置             实例化模型骨架             灌权重
        （fp16, cuda:0）       (utils.py)                (default_loader.py)
                                       │                      │
                                       ▼                      ▼
                              ┌────────────────┐    ┌────────────────────┐
                              │ get_model_     │    │ get_all_weights()  │
                              │ architecture() │    │ → safetensors      │
                              └───────┬────────┘    │   _weights_iterator│
                                      │              └─────────┬──────────┘
                                      ▼                        │
                             ┌──────────────────┐               │
                             │ ModelRegistry    │ ← 第 2 章       │
                             │ .resolve_model_  │               │
                             │  cls()           │               │
                             └───────┬──────────┘               │
                                     │                          │
                                     ▼                          │
                             ┌──────────────────┐               │
                             │ _LazyRegistered  │               │
                             │ Model            │               │
                             │ .load_model_cls()│               │
                             │  ↳ importlib     │               │
                             └───────┬──────────┘               │
                                     │                          │
                                     ▼                          │
                          Qwen3ForCausalLM (类)                  │
                                     │                          │
                                     ▼                          │
                  ┌────────────────────────────────────────┐    │
                  │  Qwen3ForCausalLM(vllm_config, prefix) │    │ ← 第 3 章
                  │   ├── self.model = Qwen3Model(...)      │   │
                  │   │   ├── embed_tokens                  │   │
                  │   │   ├── layers (× num_hidden_layers)  │   │
                  │   │   └── norm                          │   │
                  │   └── self.lm_head                      │   │
                  │                                          │   │
                  │  此时：参数张量都已分配，但值是垃圾        │   │
                  └─────────────────────────────────────────┘   │
                                                                 │
                                                                 ▼
                                              ┌──────────────────────────────┐
                                              │ model.load_weights(iter)     │ ← 第 4 章
                                              │  (Qwen3ForCausalLM)          │
                                              └────────────┬─────────────────┘
                                                           │
                                                           ▼
                                              ┌──────────────────────────┐
                                              │ AutoWeightsLoader        │
                                              │  按 "." 分发到子模块      │
                                              └────────────┬─────────────┘
                                                           │
                                                           ▼
                                              ┌──────────────────────────────┐
                                              │ Qwen2Model.load_weights      │
                                              │  for (name, w) in weights:   │
                                              │    if 在 stacked_mapping:    │
                                              │       改名 → 调融合 weight_loader  │
                                              │    else:                     │
                                              │       直接 weight_loader     │
                                              │  return loaded_params         │
                                              └──────────────────────────────┘
                                                           │
                                                           ▼
                                              ┌──────────────────────────────┐
                                              │ 校验：weights_to_load -      │
                                              │ loaded_params == ∅?          │
                                              │ 否 → ValueError              │
                                              └──────────────────────────────┘
                                                           │
                                                           ▼
                                              ┌──────────────────────────────┐
                                              │ process_weights_after_loading │
                                              │ （量化重打包、attention 后处理）│
                                              └──────────────────────────────┘
                                                           │
                                                           ▼
                                                  return model.eval()
                                                           │
                                                           ▼
                                  Worker 状态：模型 + 权重已就绪，等待请求
```

---

## 6.2 一句话总结每一章

| 章 | 一句话总结 |
|---|---|
| 1 | 模型加载 = `初始化骨架` + `灌权重`，由 `DefaultModelLoader.load_model()` 总调度 |
| 2 | 注册表是「字符串 → 懒加载条目」的字典，`importlib.import_module` 在用时才真正 import 对应模块 |
| 3 | 模型实例化用「外壳类 + 内部模型类」二层结构，所有 `nn.Linear`/`nn.Embedding` 都换成 vLLM 的 TP 友好版本 |
| 4 | 权重加载本质是**遍历权重流 + 改名 + 调用 weight_loader**；融合算子的 `weight_loader` 同时处理「融合内部偏移」+「TP 切分」 |
| 5 | 接入新模型只需要 **3 件事**：写一个 `xxx.py`、在注册表加一行、准备 HF 格式权重 |

---

## 6.3 自检：能回答这些问题吗？

### Q1：`architectures: ["Qwen3ForCausalLM"]` 这一行在 `config.json` 里，vLLM 是怎么用它定位到 `vllm/model_executor/models/qwen3.py` 这个文件的？

**A**：通过 `ModelRegistry`：
1. `ModelConfig.hf_config.architectures` 取出字符串 `"Qwen3ForCausalLM"`。
2. 调 `model_config.registry.resolve_model_cls(["Qwen3ForCausalLM"], model_config)`。
3. 注册表内部查 `self.models["Qwen3ForCausalLM"]`，得到一个 `_LazyRegisteredModel(module_name="vllm.model_executor.models.qwen3", class_name="Qwen3ForCausalLM")`。
4. 调它的 `load_model_cls()`，里面 `importlib.import_module("vllm.model_executor.models.qwen3")`，再 `getattr(mod, "Qwen3ForCausalLM")`。
5. 返回类对象。

### Q2：什么是 `_LazyRegisteredModel`？为什么 vLLM 不一次性把所有模型类都 import 进来？

**A**：`_LazyRegisteredModel` 是只存 `module_name + class_name` 两个字符串的 dataclass，不真正持有类对象。等到 `load_model_cls()` 被调用时才动态 import。

不一次性 import 的原因：
- 启动会很慢（要加载几百个模型文件）
- 每个模型文件可能 import 一些重型依赖（`flash_attn`、`transformers.XxxConfig`），有的甚至会触发 CUDA 初始化
- 一旦在父进程触发了 CUDA 初始化，`fork` 出 Worker 子进程后再用 CUDA 会报「Cannot re-initialize CUDA in forked subprocess」

### Q3：`qkv_proj` 是融合算子，但 Hugging Face 的权重文件里只有 `q_proj.weight / k_proj.weight / v_proj.weight`，vLLM 是怎么把它们拼成一个张量的？

**A**：靠两层协作：

1. **`Qwen2Model.load_weights`**：用 `stacked_params_mapping` 把权重名 `q_proj/k_proj/v_proj` 改成融合后的 `qkv_proj`，并附上 `shard_id`（`'q' / 'k' / 'v'`）。
2. **`QKVParallelLinear.weight_loader`**：根据 `shard_id` 算出在融合参数张量中的写入起点（`shard_offset`）和长度（`shard_size`），然后 `param_data.narrow(...).copy_(loaded_weight.narrow(...))`。

### Q4：在 8 卡 TP 下，`q_proj.weight` 这个 Hugging Face 张量是怎么被切成 8 份并各自写入到对应 rank 的融合算子里的？

**A**：在 `QKVParallelLinear.weight_loader` 内部：

```python
shard_size = self.num_heads * self.head_size      # 当前 rank 应得的 q 段宽度
start_idx = self.tp_rank * shard_size              # 当前 rank 在原始权重里的起点
loaded_weight = loaded_weight.narrow(output_dim, start_idx, shard_size)
```

每张卡各自挑出 `loaded_weight` 的不同段，但写入位置（融合后参数的 `q` 段）的相对偏移是一样的。

### Q5：如果我想接入一个全新的模型，最少要改几个文件？需不需要写 C++/CUDA？

**A**：最少改 2 个文件：

1. **新建** `vllm/model_executor/models/<your_model>.py`：实现外壳类 + 内部类 + `load_weights`
2. **修改** `vllm/model_executor/models/registry.py` 的 `_TEXT_GENERATION_MODELS`：加一行注册

**不需要写 C++/CUDA**——vLLM 把底层 kernel 都封装在算子里（`Attention`、`RowParallelLinear` 等），你只需要在 Python 层组合这些算子。

### Q6：我自己写的 `load_weights` 必须返回什么？返回值有什么用？

**A**：必须返回**已加载权重的名字集合**（`set[str]`）。

返回值用于 `DefaultModelLoader.load_weights` 的最终校验：
```python
weights_to_load = {name for name, _ in model.named_parameters()}
loaded_weights = model.load_weights(...)
weights_not_loaded = weights_to_load - loaded_weights
if weights_not_loaded:
    raise ValueError(...)
```

漏返一个，启动时就会报错说「这个权重没有被加载」。

### Q7：为什么 `forward` 函数即使用不到 `positions / intermediate_tensors` 也要保留这些参数？

**A**：vLLM 的 `GPUModelRunner` 在调用模型时会**统一传这些参数**——它不知道你的模型有没有 attention，就一律传过去。如果你的 `forward` 签名不接收这些参数，调用就会报「unexpected keyword argument」。

### Q8：`prefix=` 是什么用的？为什么我写 MLP 时也要传？

**A**：`prefix` 是当前模块在整个模型里的「层级路径名」。它有两个主要用途：

1. **量化器查表**：量化配置里可能为某些层指定特殊量化方式（按路径匹配）
2. **PP（流水线并行）的层归属判断**：从 `prefix` 解析出层索引，判断这层属不属于当前 PP rank

简单的 MLP 模型即使不用这两个特性，**也要保留 `prefix=""` 这个参数**——因为 vLLM 在 `initialize_model` 里强制要求新式模型类的 `__init__` 接收 `vllm_config + prefix` 两个参数（用 `inspect.signature` 检查），不接受就会被认为是「旧式模型」并打 deprecation warning。

---

## 6.4 接入新模型的「速查清单」

下次你想接入一个新模型时，按这个清单走：

### 准备阶段

- [ ] 已经有这个模型的 Hugging Face 格式权重（`config.json` + `model.safetensors`）
- [ ] `config.json` 里 `architectures: ["XxxForCausalLM"]` 字段命名清晰
- [ ] 知道这个模型有几个**融合算子**（QKV、gate/up 等）

### 编写阶段

- [ ] 在 `vllm/model_executor/models/` 新建一个 `<model>.py`
- [ ] 写一个外壳类 `XxxForCausalLM(nn.Module, [SupportsLoRA, SupportsPP, ...])`：
  - [ ] 构造函数签名是 `def __init__(self, *, vllm_config: VllmConfig, prefix: str = "")`
  - [ ] 内部持有 `self.model = XxxModel(...)`
  - [ ] 实现 `forward(input_ids, positions, intermediate_tensors=None, inputs_embeds=None)`
  - [ ] 实现 `compute_logits(hidden_states)` 返回 logits
  - [ ] 实现 `load_weights(weights) -> set[str]`，**记得返回已加载名字集合**
  - [ ] 如果有融合算子，加上 `packed_modules_mapping = {...}`
- [ ] 写一个内部类 `XxxModel(nn.Module)`：
  - [ ] 同样的构造函数签名
  - [ ] 把 `nn.Embedding` 换成 `VocabParallelEmbedding`
  - [ ] 把 attention 的 QKV 换成 `QKVParallelLinear`
  - [ ] 把 MLP 的 gate/up 换成 `MergedColumnParallelLinear`
  - [ ] 把 attention 的 `o_proj` 和 MLP 的 `down_proj` 换成 `RowParallelLinear`
  - [ ] 用 `make_layers(num_hidden_layers, lambda prefix: ...)` 构造 Decoder 层列表

### 注册阶段

- [ ] 在 `vllm/model_executor/models/registry.py` 的 `_TEXT_GENERATION_MODELS`（或对应类别字典）加一行：
  ```python
  "XxxForCausalLM": ("<model>", "XxxForCausalLM"),
  ```

### 测试阶段

- [ ] `LLM(model="...", tensor_parallel_size=1)` 启动成功
- [ ] 跑一次 `generate()` 不报错
- [ ] 用 `tensor_parallel_size=2` 测试 TP 也能跑通
- [ ] 检查输出 shape / 数量级是否合理

---

## 6.5 进一步学习的方向

读完这一系列教程后，如果你对 vLLM 的其他部分感兴趣，下面是几个深入方向：

| 方向 | 推荐起点 |
|---|---|
| KV cache & PagedAttention | 看本仓库 `page_attention/` 系列 |
| 调度器 / 请求批处理 | `vllm/v1/core/sched/` |
| Triton kernel 实战 | 看本仓库 `triton/` 系列 |
| 分布式通信（TP / PP / EP） | `vllm/distributed/` |
| 量化（fp8、int4 等） | `vllm/model_executor/layers/quantization/` |
| 多模态（图像、视频） | `vllm/multimodal/` |

---

## 6.6 结语

vLLM 模型加载机制的本质，其实是**两个简单的设计模式**叠加在一起：

1. **注册表模式（Registry Pattern）**：用 dict 把字符串映射到「描述符」，按需懒加载。
2. **抽象工厂 + 多态权重加载**：每个算子自己负责教 vLLM「我这个张量该怎么从原始权重切出来」，整个 `load_weights` 主流程只是一个简单的遍历。

正是这两个设计，让 vLLM 能：
- 同时支持几百种模型而代码不爆炸
- 兼容各种 TP/PP/量化配置而不需要改主路径
- 让第三方零侵入地接入新模型

接入新模型的整套流程已经被简化到「**写一个文件 + 加一行注册**」。希望读完这一系列教程，你不只是「会用 vLLM」，而是真的**理解 vLLM**——并且具备把它推得更远的能力。
