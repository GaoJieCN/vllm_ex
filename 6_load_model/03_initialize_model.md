# 第 3 章：模型骨架实例化 `initialize_model`

## 这一章要讲什么？

第 2 章我们解决了「**字符串 → 类**」的查找问题。这一章解决「**类 → 实例**」的问题：

> 拿到 `Qwen3ForCausalLM` 这个类对象之后，vLLM 是怎么把它实例化成一个 `nn.Module`、并且让它**先有结构（骨架）但暂时没权重**的？

具体会讲：

- `initialize_model` 函数的源码逐行解析
- 「**新式模型类（new-style model class）**」与「**旧式模型类（old-style model class）**」的区别——这是写新模型时一定要遵守的接口规范
- `Qwen3Model` / `Qwen3ForCausalLM` 这种「外壳类 + 内部模型类」的双层结构是为什么
- vLLM 怎么用 `VocabParallelEmbedding` / `QKVParallelLinear` / `RowParallelLinear` 等**TP 友好**的算子替换 PyTorch 原生算子，从而让你写一份代码就能跑各种 TP 切分

读完这一章你会理解：**写一个 vLLM 模型类的 `__init__` 应该长什么样**——这是第 5 章实战的基础。

---

## 3.1 `initialize_model` 总览

源码位置：`vllm-main/vllm/model_executor/model_loader/utils.py:40`

```40:96:vllm-main/vllm/model_executor/model_loader/utils.py
@instrument(span_name="Initialize model")
def initialize_model(
    vllm_config: VllmConfig,
    *,
    prefix: str = "",
    model_class: type[nn.Module] | None = None,
    model_config: ModelConfig | None = None,
) -> nn.Module:
    """Initialize a model with the given configurations."""
    if model_config is None:
        model_config = vllm_config.model_config
    if model_class is None:
        model_class, _ = get_model_architecture(model_config)

    if vllm_config.quant_config is not None:
        configure_quant_config(vllm_config.quant_config, model_class)

    signatures = inspect.signature(model_class.__init__)
    all_params = [param.name for param in signatures.parameters.values()]
    if "vllm_config" in all_params and "prefix" in all_params:
        # new-style model class
        with set_current_vllm_config(vllm_config, check_compile=True, prefix=prefix):
            model = model_class(vllm_config=vllm_config, prefix=prefix)
            record_metadata_for_reloading(model)
            return model

    msg = (
        "vLLM model class should accept `vllm_config` and `prefix` as "
        "input arguments. Possibly you have an old-style model class"
        " registered from out of tree and it is used for new vLLM version. "
        "Check https://docs.vllm.ai/en/latest/design/arch_overview.html "
        "for the design and update the model class accordingly."
    )
    warnings.warn(msg, DeprecationWarning, stacklevel=2)
    ...
```

我们一步一步看。

### Step 1：拿到模型类

```python
if model_class is None:
    model_class, _ = get_model_architecture(model_config)
```

`get_model_architecture` 就是第 2 章讲的入口，最终通过 `ModelRegistry.resolve_model_cls` 拿到一个类对象，比如 `Qwen3ForCausalLM`。

> 第二个返回值（用 `_` 接住的）是字符串形式的架构名 `"Qwen3ForCausalLM"`。这里只关心类对象。

### Step 2：把量化配置挂到模型类上（如果有）

```python
if vllm_config.quant_config is not None:
    configure_quant_config(vllm_config.quant_config, model_class)
```

`configure_quant_config` 会把模型类上的两个静态属性传给 `quant_config`：

- `hf_to_vllm_mapper`：Hugging Face 权重名到 vLLM 内部权重名的映射规则
- `packed_modules_mapping`：哪些算子是融合算子（比如 `qkv_proj` = `q_proj + k_proj + v_proj`）

量化器需要知道这两个，才能把权重正确地量化、按融合后的布局打包。

> 没用量化时这一段直接跳过，不影响你理解主流程。

### Step 3：检查模型类是「新式」还是「旧式」

```python
signatures = inspect.signature(model_class.__init__)
all_params = [param.name for param in signatures.parameters.values()]
if "vllm_config" in all_params and "prefix" in all_params:
    # new-style model class
    ...
```

vLLM 用 `inspect.signature` 检查 `__init__` 的形参列表里有没有 `vllm_config` 和 `prefix`。

- **有**：新式模型类。直接 `model_class(vllm_config=..., prefix=...)`。
- **没有**：旧式模型类。打 `DeprecationWarning`，然后用一段 `if-else` 逻辑去**猜**应该传哪些参数（比如 `cache_config`、`quant_config` 等）。

> 我们这里**只讲新式接口**，因为：
> 1. 旧式接口已被弃用
> 2. 新写的模型必须用新式
>
> **你写新模型时，构造函数签名必须是这样**：
>
> ```python
> def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
>     ...
> ```
>
> 注意 `*` 强制后面所有参数都得用关键字传递。

### Step 4：进入「当前 vllm_config」上下文

```python
with set_current_vllm_config(vllm_config, check_compile=True, prefix=prefix):
    model = model_class(vllm_config=vllm_config, prefix=prefix)
```

`set_current_vllm_config` 是一个上下文管理器，它把 `vllm_config` 设置成「当前进程的全局配置」。

为什么需要这个？因为模型内部用到的某些**底层算子**（比如 `Attention` 类）会调用 `get_current_vllm_config()` 取配置，避免一层层透传。这是 vLLM 的一个工程妥协：减少接口参数膨胀。

进入这个 `with` 块后，下面这一行才会真正实例化模型：

```python
model = model_class(vllm_config=vllm_config, prefix=prefix)
```

> 这一行就是 `Qwen3ForCausalLM(vllm_config=..., prefix="")` 的调用。后面我们会展开看它做了什么。

### Step 5：记录用于热重载的元数据

```python
record_metadata_for_reloading(model)
return model
```

这一步是把模型构造时的参数记录下来，给「权重热重载（reload_weights）」功能用。**和我们当前要讲的「冷启动加载流程」无关**，跳过。

---

## 3.2 看一个真实的新式模型 `Qwen3ForCausalLM`

我们以 `Qwen3ForCausalLM` 为例看「新式模型类」长什么样。源码：`vllm-main/vllm/model_executor/models/qwen3.py:261`

```261:312:vllm-main/vllm/model_executor/models/qwen3.py
class Qwen3ForCausalLM(
    nn.Module, SupportsLoRA, SupportsPP, SupportsEagle, SupportsEagle3
):
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": [
            "gate_proj",
            "up_proj",
        ],
    }

    embedding_modules = {
        "embed_tokens": "input_embeddings",
        "lm_head": "output_embeddings",
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config

        self.config = config

        self.vllm_config = vllm_config
        self.quant_config = quant_config
        self.model = Qwen3Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        if get_pp_group().is_last_rank:
            if config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    prefix=maybe_prefix(prefix, "lm_head"),
                )
        ...
```

我们逐段拆解。

### 3.2.1 类继承关系

```python
class Qwen3ForCausalLM(
    nn.Module, SupportsLoRA, SupportsPP, SupportsEagle, SupportsEagle3
):
```

- `nn.Module`：标准的 PyTorch 模型基类，必须继承
- `SupportsLoRA`、`SupportsPP`、`SupportsEagle`、`SupportsEagle3`：vLLM 定义的「能力标记 mixin」，告诉 vLLM「这个模型支持什么特性」

> 这些 mixin 都不强制实现新方法，只是「打标签」。vLLM 在某些地方会用 `isinstance(model, SupportsLoRA)` 检查这个模型支不支持 LoRA，然后决定要不要做对应处理。
>
> 写新模型时，**最少只要继承 `nn.Module`**；其他 mixin 按需添加。

### 3.2.2 静态属性 `packed_modules_mapping`

```python
packed_modules_mapping = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
}
```

这个字典告诉 vLLM：

> 这个模型有两个**融合算子（fused operator）**：
> - `qkv_proj` 是把原本独立的 `q_proj`、`k_proj`、`v_proj` 三个 `Linear` 合并成一个；
> - `gate_up_proj` 是把 `gate_proj` 和 `up_proj` 合并成一个。

这个映射会被量化器、LoRA 等组件用到，告诉它们「权重文件里看到 `q_proj`、`k_proj`、`v_proj` 这三个名字时，知道实际目标是 `qkv_proj`」。

> **入门时不必太纠结这一段**。一个最简单的非融合模型完全可以不写这个属性。第 5 章的 MLP 例子就没有它。

### 3.2.3 `__init__` 主体：构造模型骨架

```python
def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
    super().__init__()
    config = vllm_config.model_config.hf_config       # ① Hugging Face 的原始配置（hidden_size 等）
    quant_config = vllm_config.quant_config           # ② 量化配置

    self.config = config
    self.vllm_config = vllm_config
    self.quant_config = quant_config
    
    # ③ 构造内部模型（Decoder 层堆叠）
    self.model = Qwen3Model(
        vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
    )

    # ④ 构造 lm_head（输出投影到词表大小）
    if get_pp_group().is_last_rank:
        if config.tie_word_embeddings:
            self.lm_head = self.model.embed_tokens   # 词嵌入和输出投影共享权重
        else:
            self.lm_head = ParallelLMHead(...)
    else:
        self.lm_head = PPMissingLayer()              # 不是最后一个 PP 阶段，没有 lm_head
```

四个关键动作：

1. **`config = vllm_config.model_config.hf_config`**：拿到 Hugging Face 的原始 `transformers.Qwen3Config`，里面有 `hidden_size`、`num_attention_heads` 等所有结构参数。
2. **`quant_config`**：量化配置，无量化时是 `None`。
3. **`self.model = Qwen3Model(...)`**：构造**真正干活的内部模型**。`Qwen3ForCausalLM` 只是个外壳，真正的 Transformer 层堆叠在 `Qwen3Model` 里。
4. **`self.lm_head`**：把最后一层的 hidden state 投影到词表大小（`vocab_size`）的输出层。

> 「**外壳类 + 内部模型类**」是 vLLM 模型的统一约定，源自 Hugging Face transformers 库的命名传统：
>
> - **外壳类**：`{Model}ForCausalLM`，负责输入处理、`lm_head` 投影、计算 logits、`load_weights` 调度等
> - **内部模型类**：`{Model}Model`，负责 Embedding + Decoder Layer 堆叠 + RMSNorm，是真正的 Transformer
>
> 权重文件里的参数名通常是 `model.embed_tokens.weight`、`model.layers.0.self_attn.qkv_proj.weight` 这种带 `model.` 前缀的——前缀对应着 `self.model = Qwen3Model(...)` 这个属性名。

### 3.2.4 `prefix` 参数的作用

可能你会疑惑：`prefix` 这个参数到处传是干嘛的？

`prefix` 是**当前模块在整个模型里的路径名前缀**。比如：

```
prefix=""                     ← Qwen3ForCausalLM 顶层
prefix="model"                ← self.model = Qwen3Model(prefix="model")
prefix="model.layers.0"       ← self.model.layers[0] = Qwen3DecoderLayer(prefix="model.layers.0")
prefix="model.layers.0.self_attn"  ← Qwen3Attention(prefix="model.layers.0.self_attn")
prefix="model.layers.0.self_attn.qkv_proj"  ← QKVParallelLinear(prefix="model.layers.0.self_attn.qkv_proj")
```

`prefix` 主要用于两件事：

1. **量化器查表**：量化配置里可能为某些层指定特殊量化方式（比如 `model.layers.0.self_attn.qkv_proj` 用 fp8、其他用 bf16），算子需要 `prefix` 才知道自己是谁。
2. **流水线并行（Pipeline Parallelism, PP）的层归属判断**：PP 切分时要根据层索引（从 `prefix` 提取，例如 `model.layers.5` 中的 5）判断这一层属不属于当前 PP 阶段。

> 工具函数 `maybe_prefix(prefix, suffix)` 就是把 `prefix` 和 `suffix` 拼起来。如果 `prefix=""` 就直接返回 `suffix`，否则返回 `f"{prefix}.{suffix}"`。

---

## 3.3 内部模型类 `Qwen3Model`

外壳讲完了，看真正堆叠 Transformer 层的内部模型。源码：`vllm-main/vllm/model_executor/models/qwen3.py:254`

```254:259:vllm-main/vllm/model_executor/models/qwen3.py
class Qwen3Model(Qwen2Model):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(
            vllm_config=vllm_config, prefix=prefix, decoder_layer_type=Qwen3DecoderLayer
        )
```

`Qwen3Model` **直接继承 `Qwen2Model`**——因为 Qwen3 和 Qwen2 的整体骨架是一样的，只有某些细节（比如 `Qwen3Attention` 多了 q-norm/k-norm）不同。
传一个不同的 `decoder_layer_type=Qwen3DecoderLayer` 进去就行。

`Qwen2Model` 的核心代码：`vllm-main/vllm/model_executor/models/qwen2.py:358`

```358:418:vllm-main/vllm/model_executor/models/qwen2.py
class Qwen2Model(nn.Module, EagleModelMixin):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        decoder_layer_type: type[nn.Module] = Qwen2DecoderLayer,
    ):
        super().__init__()

        config = vllm_config.model_config.hf_config.get_text_config()
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        ...

        self.config = config
        self.quant_config = quant_config
        self.vocab_size = config.vocab_size

        if get_pp_group().is_first_rank or (
            config.tie_word_embeddings and get_pp_group().is_last_rank
        ):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: decoder_layer_type(
                config=config,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )
        ...
        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
```

它的结构非常清晰，对应着 LLaMA / Qwen 系列模型的标准 Transformer：

```
Qwen2Model
├── embed_tokens : VocabParallelEmbedding   ← 输入 token 的词嵌入（按词表维度切的）
├── layers       : nn.ModuleList[Qwen2DecoderLayer × num_hidden_layers]   ← N 层 Transformer Decoder
└── norm         : RMSNorm                 ← 最后的归一化
```

注意几个细节：

### 3.3.1 PP 友好：用 `PPMissingLayer` 替换不属于自己的层

```python
if get_pp_group().is_first_rank or ...:
    self.embed_tokens = VocabParallelEmbedding(...)
else:
    self.embed_tokens = PPMissingLayer()
```

流水线并行（PP）下，模型被切成多段：第 1 段处理 Embedding + 前几层 Decoder，第 2 段处理后几层 Decoder + lm_head。**只有第 1 段需要 Embedding**，其他段把 `embed_tokens` 设成 `PPMissingLayer`（一个空壳，不占显存，也不参与权重加载）。

> 即使你不用 PP，也要照着这个模式写——只是判断条件永远为 `True`，所有层都创建。

### 3.3.2 用 `make_layers` 创建 Decoder 层

```python
self.start_layer, self.end_layer, self.layers = make_layers(
    config.num_hidden_layers,
    lambda prefix: decoder_layer_type(
        config=config,
        cache_config=cache_config,
        quant_config=quant_config,
        prefix=prefix,
    ),
    prefix=f"{prefix}.layers",
)
```

`make_layers` 是 vLLM 提供的工具函数，作用是：

1. 计算 PP 切分后**当前进程要负责的层范围**（`start_layer` 到 `end_layer`）
2. 对每一层调用 lambda 创建一个 `Qwen2DecoderLayer` 实例，并自动设置 `prefix` 为 `model.layers.0`、`model.layers.1`、……
3. 返回值是 `(start_layer, end_layer, ModuleList)`

> **要点**：vLLM 中所有用 `make_layers` 创建的层列表，**总长度 = `num_hidden_layers`**（不是当前 PP 段的层数）。其他段的层用 `PPMissingLayer` 占位。这样所有 PP rank 看到的 `self.layers` 索引都一样。

---

## 3.4 vLLM 的 TP 友好算子是怎么回事？

到目前为止你可能已经注意到一些「奇怪」的算子名：

- `VocabParallelEmbedding`（不是 `nn.Embedding`）
- `QKVParallelLinear`（不是 3 个 `nn.Linear`）
- `RowParallelLinear` / `ColumnParallelLinear`（不是 `nn.Linear`）
- `RMSNorm`（不是 `nn.LayerNorm`）

这些都是 vLLM 自己实现的「**TP 友好**」算子，签名上和 PyTorch 原生算子接近，但**内部已经处理好了张量并行所需要的所有事情**。

我们以 `ColumnParallelLinear` 为例，源码：`vllm-main/vllm/model_executor/layers/linear.py:410`

```text
普通的 Linear:    Y = X · W^T + b
                  W shape: [out_features, in_features]

ColumnParallelLinear:  Y = X · A + b
                       A shape: [in_features, out_features]
                       A 沿第 1 维（out_features）切成 p = tp_size 份: A = [A_1, A_2, ..., A_p]
                       每个 GPU 持有 A_i, 计算 Y_i = X · A_i
                       结果按需要 gather 或保留分片
```

构造时，每张 GPU 只为 `A_i` 分配显存，因此**所占显存是 `1/tp_size`**。

```450:455:vllm-main/vllm/model_executor/layers/linear.py
        # Divide the weight matrix along the last dimension.
        self.tp_rank = get_tensor_model_parallel_rank() if not disable_tp else 0
        self.tp_size = get_tensor_model_parallel_world_size() if not disable_tp else 1
        self.input_size_per_partition = input_size
        self.output_size_per_partition = divide(output_size, self.tp_size)
        self.output_partition_sizes = [self.output_size_per_partition]
```

注意 `output_size_per_partition = output_size / tp_size`——这就是切分。

`RowParallelLinear` 类似，但切分的是输入维度（行方向）：每个 GPU 拿 `[in_features/tp_size, out_features]` 一片。

> **直觉**：QKV 投影通常是 `ColumnParallelLinear`（或它的子类 `QKVParallelLinear`），output projection（`o_proj`）通常是 `RowParallelLinear`。这样**两个连续的 Linear 之间不需要中间通信**，只在最后一层 `RowParallelLinear` 里做一次 all-reduce 就好——这正是经典的 Megatron-LM TP 设计。

我们写新模型时**不需要关心这些通信细节**。只要：

| 原始算子 | 应该用 vLLM 的什么算子 |
|---|---|
| `nn.Embedding(vocab_size, hidden_dim)` | `VocabParallelEmbedding(vocab_size, hidden_dim, ...)` |
| `nn.Linear(hidden, hidden)` 当作 QKV 的拼接 | `QKVParallelLinear(...)` |
| `nn.Linear(in, out)` 后面紧跟另一个 `Linear` | `ColumnParallelLinear(in, out, ...)` |
| 跟在 ColumnParallelLinear 后面的 `Linear` | `RowParallelLinear(in, out, ...)` |
| `nn.LayerNorm(...)` | `RMSNorm(...)` 或保留 `nn.LayerNorm`（取决于模型） |

替换后你的模型**自动支持 TP**——你写 `tp=1` 的代码，vLLM 在 `tp=4` 时也能直接跑。

---

## 3.5 `forward` 长什么样？

外壳类的 `forward`：

```316:326:vllm-main/vllm/model_executor/models/qwen3.py
    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )
        return hidden_states
```

外壳的 `forward` 几乎只做一件事：**把活儿转交给 `self.model` 这个内部模型**。

为什么不直接在外壳里 forward？因为还有 `compute_logits` 等单独的接口需要 `self.model` 输出的 hidden state 上单独做投影，把 forward 拆开能减少冗余计算。

> 写最简模型时，外壳的 forward 也可以直接不存在 hidden state、直接产出 logits。具体见第 5 章的 MLP 例子。

---

## 3.6 `initialize_model` 完成后，模型什么样？

经过 `initialize_model` 之后，你拿到的 `model` 对象有这些特点：

1. **结构完整**：所有 `nn.Module` 子模块都已经构造好，`model.named_parameters()` 能列出所有参数张量的 `(name, tensor)`。
2. **张量已分配**：每个权重张量在 GPU 上已有空间（按 `tp_size` 切好）。
3. **值是垃圾**：因为只是 `torch.empty(...)` 创建，没有初始化。所以**这一刻的模型 forward 出来的结果是噪声**。
4. **每个权重张量带有特殊属性**：通过 `set_weight_attrs(...)` 在张量上挂了 `weight_loader`、`output_dim`、`shard_dim` 等属性，**等下一步 `load_weights` 用**。

我们看一下到底挂了哪些属性。还是 `ColumnParallelLinear` 的代码：

```492:505:vllm-main/vllm/model_executor/layers/linear.py
        if bias:
            self.bias = Parameter(
                torch.empty(self.output_size_per_partition, dtype=params_dtype)
            )
            set_weight_attrs(
                self.bias,
                {
                    "output_dim": 0,
                    "weight_loader": self.weight_loader,
                },
            )
```

`bias` 这个张量被挂了：

- `output_dim=0`：表示这个张量是「沿第 0 维分片的」
- `weight_loader=self.weight_loader`：表示加载这个张量时用 `ColumnParallelLinear.weight_loader` 这个方法（而不是默认的简单 copy）

下一章我们会看到，权重加载时**优先调用张量上挂的 `weight_loader`**——这就是「如何让一个普通 `Linear` 跟一个 `QKVParallelLinear` 用同一个加载流程」的关键：每个算子负责教 vLLM「我这个张量该怎么从原始权重切出来」。

---

## 3.7 一张图总结

```
initialize_model
  │
  ├── get_model_architecture(model_config) ─── 拿到类对象 Qwen3ForCausalLM
  │
  ├── 检查 __init__ 签名 ── 确认是新式（有 vllm_config + prefix）
  │
  └── with set_current_vllm_config(vllm_config):
        model = Qwen3ForCausalLM(vllm_config=..., prefix="")
        │
        ├── self.config / self.vllm_config / self.quant_config
        │
        ├── self.model = Qwen3Model(vllm_config=..., prefix="model")
        │     │
        │     ├── self.embed_tokens = VocabParallelEmbedding(...)        │
        │     ├── self.layers = make_layers(num_hidden_layers, ...)       │
        │     │   for i in range(num_hidden_layers):                      │
        │     │       layers[i] = Qwen3DecoderLayer(prefix=f"...layers.{i}")
        │     │       │                                                   │
        │     │       ├── self_attn = Qwen3Attention(...)                  │
        │     │       │   ├── qkv_proj = QKVParallelLinear(...)            │  ← 融合 q/k/v
        │     │       │   ├── o_proj = RowParallelLinear(...)              │
        │     │       │   ├── rotary_emb = get_rope(...)                   │
        │     │       │   ├── attn = Attention(...)                        │
        │     │       │   ├── q_norm = RMSNorm(head_dim)                   │
        │     │       │   └── k_norm = RMSNorm(head_dim)                   │
        │     │       │                                                   │
        │     │       ├── mlp = Qwen3MLP(...)                              │
        │     │       │   ├── gate_up_proj = MergedColumnParallelLinear(...) ← 融合 gate/up
        │     │       │   └── down_proj = RowParallelLinear(...)           │
        │     │       │                                                   │
        │     │       ├── input_layernorm = RMSNorm(...)                   │
        │     │       └── post_attention_layernorm = RMSNorm(...)          │
        │     │                                                            │
        │     └── self.norm = RMSNorm(...)                                 │
        │
        └── self.lm_head = ParallelLMHead(...)
                                                            │
       ┌─────────────────────────────────────────────────────┘
       ▼
此时整个模型骨架就绪：
  - 所有参数张量已经在 GPU 上分配（按 TP 切好）
  - 张量上挂了 weight_loader 属性
  - 但张量值是垃圾，等待下一步加载权重
```

---

## 3.8 给下一章的引子

这一章我们看到了「模型骨架」是怎么搭起来的，最关键的一句话是：

> 每个 vLLM 算子（`QKVParallelLinear`、`VocabParallelEmbedding` 等）会把自己的 `weight_loader` 方法挂到自己的参数张量上。

下一章 [`04_weight_loading.md`](./04_weight_loading.md) 我们就会看到，`load_weights` 是如何一边遍历 Hugging Face 权重文件，一边调用这些挂在参数上的 `weight_loader`，**让每个算子用自己的方式去消化属于自己的那部分权重**——尤其是融合算子怎么把 `q/k/v` 三段权重拼成一个 `qkv_proj`。
