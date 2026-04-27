# 第 4 章：权重加载流程（含融合算子的拼装）

## 这一章要讲什么？

第 3 章我们得到了一个**模型骨架**：所有参数张量都在 GPU 上分配好了，但值是垃圾。
这一章要把权重真的灌进去。

具体会回答：

1. vLLM 怎么从磁盘上的 `.safetensors` 文件读出权重？
2. `model.load_weights(weights_iter)` 内部做了什么？
3. **融合算子的难点**：原始 Hugging Face 文件里只有 `q_proj.weight / k_proj.weight / v_proj.weight` 三个独立张量，vLLM 是怎么把它们拼成一个 `qkv_proj.weight` 的？
4. 在 TP（张量并行）下，每张 GPU 怎么知道自己应该拿权重的哪一段？
5. 最后会引出我们自己在第 5 章会写的 `MLPModel.load_weights`——它最少需要做什么。

读完这一章，你就理解了**整个 vLLM 模型加载里最复杂的一环**。

---

## 4.1 从哪里开始？`DefaultModelLoader.load_weights`

回到第 1 章我们看过的总流程，权重加载是在这一行触发：

```python
self.load_weights(model, model_config)
```

`self` 是 `DefaultModelLoader`，源码：`vllm-main/vllm/model_executor/model_loader/default_loader.py:367`

```367:397:vllm-main/vllm/model_executor/model_loader/default_loader.py
    @instrument(span_name="Load weights")
    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        if model_config.quantization == "torchao":
            quant_config = get_quant_config(model_config, self.load_config)
            if (
                hasattr(quant_config, "is_checkpoint_torchao_serialized")
                and quant_config.is_checkpoint_torchao_serialized
                and torchao_version_at_least("0.15.0")
            ):
                self.load_config.safetensors_load_strategy = "torchao"

        self._init_ep_weight_filter(model_config)

        weights_to_load = {name for name, _ in model.named_parameters()}
        loaded_weights = model.load_weights(self.get_all_weights(model_config, model))

        self.counter_after_loading_weights = time.perf_counter()
        logger.info_once(
            "Loading weights took %.2f seconds",
            self.counter_after_loading_weights - self.counter_before_loading_weights,
        )
        # We only enable strict check for non-quantized models
        # that have loaded weights tracking currently.
        if model_config.quantization is None and loaded_weights is not None:
            weights_not_loaded = weights_to_load - loaded_weights
            if weights_not_loaded:
                raise ValueError(
                    "Following weights were not initialized from "
                    f"checkpoint: {weights_not_loaded}"
                )
```

抓住主线，这段代码的关键就 3 行：

```python
weights_to_load = {name for name, _ in model.named_parameters()}     # ① 模型期望加载哪些参数
loaded_weights = model.load_weights(self.get_all_weights(model_config, model))   # ② 真正加载
weights_not_loaded = weights_to_load - loaded_weights                # ③ 校验是否漏了
```

意思是：

1. **预期清单**：从模型骨架里收集所有参数名，这是「**应该被加载的所有权重**」。
2. **真正加载**：调用 `model.load_weights(weights_iter)`，传入一个**生成器（generator）** 作为权重源。`weights_iter` 一次产出一个 `(name, tensor)`。`model.load_weights` 处理完后**返回它实际加载了哪些权重的名字集合**。
3. **校验**：用「预期清单 - 实际加载」算出哪些权重没被加载到。如果非空，就报错。

> 这是一个非常重要的工程实践：**有清单**才能发现「权重文件改名了但代码没跟上」这种悄无声息的 bug。所以**你写新模型的 `load_weights` 时一定要返回所有已加载的权重名集合**。

下面我们重点看两个东西：
- `self.get_all_weights(...)`：怎么生成 `(name, tensor)` 的生成器
- `model.load_weights(...)`：模型类内部怎么消化这个生成器

---

## 4.2 权重源：`get_all_weights` & `safetensors_weights_iterator`

### 4.2.1 `get_all_weights`

源码：`vllm-main/vllm/model_executor/model_loader/default_loader.py:274`

```274:294:vllm-main/vllm/model_executor/model_loader/default_loader.py
    def get_all_weights(
        self,
        model_config: ModelConfig,
        model: nn.Module,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        primary_weights = DefaultModelLoader.Source(
            model_config.model,
            model_config.revision,
            prefix="",
            fall_back_to_pt=getattr(model, "fall_back_to_pt_during_load", True),
            allow_patterns_overrides=getattr(model, "allow_patterns_overrides", None),
        )
        yield from self._get_weights_iterator(primary_weights)

        secondary_weights = cast(
            Iterable[DefaultModelLoader.Source],
            getattr(model, "secondary_weights", ()),
        )
        for source in secondary_weights:
            yield from self._get_weights_iterator(source)
```

它做了两件事：

1. 把 `model_config.model`（模型路径，比如 `/home/.../Qwen3-1.7B`）封装成一个 `Source`（描述权重源的轻量对象）。
2. 调用 `_get_weights_iterator(source)`，它会真的遍历 `.safetensors` 文件并 `yield` 出 `(name, tensor)`。

> `secondary_weights` 是某些**多模态模型**才会用的特性——主权重之外还有副权重（比如视觉编码器的权重和 LLM 主体分别在两个目录）。普通模型没有，可以忽略。

### 4.2.2 `_get_weights_iterator`

源码：`vllm-main/vllm/model_executor/model_loader/default_loader.py:203`

```203:272:vllm-main/vllm/model_executor/model_loader/default_loader.py
    def _get_weights_iterator(
        self, source: "Source"
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Get an iterator for the model weights based on the load format."""
        extra_config = self.load_config.model_loader_extra_config
        hf_folder, hf_weights_files, use_safetensors = self._prepare_weights(
            source.model_or_path,
            source.subfolder,
            source.revision,
            source.fall_back_to_pt,
            source.allow_patterns_overrides,
        )
        ...
        elif use_safetensors:
            ...
            else:
                ...
                weights_iterator = safetensors_weights_iterator(
                    hf_weights_files,
                    self.load_config.use_tqdm_on_load,
                    self.load_config.safetensors_load_strategy,
                    local_expert_ids=self.local_expert_ids,
                )
        ...
        return ((source.prefix + name, tensor) for (name, tensor) in weights_iterator)
```

主要分两步：

1. **`_prepare_weights`**：在模型目录里**找出所有权重文件**。比如 `Qwen3-1.7B` 目录会得到：

   ```
   ['/.../models--Qwen--Qwen3-1.7B/snapshots/...../model-00001-of-00002.safetensors',
    '/.../models--Qwen--Qwen3-1.7B/snapshots/...../model-00002-of-00002.safetensors']
   ```

   这一步还会处理「在线下载、过滤无关文件、按 index 文件去重」等细节，我们不展开。

2. **选一个迭代器**。最常见的是 `safetensors_weights_iterator`（用 safetensors 库逐个文件读取）。其他可选：`fastsafetensors`（多进程加速）、`pt_weights_iterator`（`.bin` / `.pt` 文件）等等。

### 4.2.3 `safetensors_weights_iterator` 到底吐什么

源码：`vllm-main/vllm/model_executor/model_loader/weight_utils.py:878`

简化后的核心：

```python
def safetensors_weights_iterator(hf_weights_files, ...):
    for st_file in sorted(hf_weights_files):
        with safe_open(st_file, framework="pt") as f:
            for name in f.keys():
                tensor = f.get_tensor(name)   # 把这个张量从文件读到内存（CPU）
                yield name, tensor
```

它一次 `yield` 一个 `(name, tensor)`：

- `name` 是 Hugging Face 权重文件里的名字，比如 `"model.layers.0.self_attn.q_proj.weight"`。
- `tensor` 是 **CPU 上的 PyTorch 张量**，包含完整的权重数据（shape、dtype、值）。

> **为什么用生成器（yield）而不是一次性返回所有？**
>
> Qwen3-1.7B 的权重文件有 ~3GB（fp32 的话翻倍）。如果一次性全读到内存里，CPU RAM 压力很大，尤其是 70B、200B 这种模型。生成器**按需逐个读**：读一个，模型把它消化掉（拷到 GPU），就可以释放内存。这样**任何时刻 CPU 只额外占用一两个张量的空间**。

完整的权重源链路总结：

```
DefaultModelLoader.load_weights
       │
       ▼
DefaultModelLoader.get_all_weights
       │
       ▼ (yield 一组组 (name, tensor))
_get_weights_iterator
       │ 调用
       ▼
safetensors_weights_iterator
       │ 内部逐个文件打开、逐个张量读
       ▼
yield ("model.embed_tokens.weight", <CPU tensor>)
yield ("model.layers.0.input_layernorm.weight", <CPU tensor>)
yield ("model.layers.0.self_attn.q_proj.weight", <CPU tensor>)
yield ("model.layers.0.self_attn.k_proj.weight", <CPU tensor>)
yield ("model.layers.0.self_attn.v_proj.weight", <CPU tensor>)
yield ("model.layers.0.self_attn.o_proj.weight", <CPU tensor>)
... (大约 200~500 项)
```

---

## 4.3 模型自己的 `load_weights`：调度入口

回到 `model.load_weights(weights_iter)` 这一行。`Qwen3ForCausalLM.load_weights` 实现：

```335:340:vllm-main/vllm/model_executor/models/qwen3.py
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=(["lm_head."] if self.config.tie_word_embeddings else None),
        )
        return loader.load_weights(weights)
```

只有 4 行。它把活儿**完全转交**给 `AutoWeightsLoader`。
`AutoWeightsLoader` 是 vLLM 提供的一个工具类（`vllm/model_executor/models/utils.py:117`），核心功能是：

> 给我一个模块和一个 `(name, tensor)` 流，我会自动**按 `.` 拆分**权重名，找到对应的子模块，让子模块自己去 `load_weights`（或者最后 fallback 到 `default_weight_loader`）。

伪代码示意：

```python
class AutoWeightsLoader:
    def load_weights(self, weights):
        # 把 ("model.layers.0.self_attn.q_proj.weight", T) 按 "." 切开
        # 进 self.module.model 这个子模块
        # 进 self.module.model.layers[0]
        # 进 self.module.model.layers[0].self_attn 这个子模块
        # 直到找到一个有自己的 load_weights 方法的子模块（比如 Qwen2Model）
        # 或者找到 leaf 参数
        ...
```

实际效果：

- `Qwen3ForCausalLM.load_weights` 调用 `AutoWeightsLoader`
- `AutoWeightsLoader` 看到 `model.xxx` 前缀，把所有 `model.xxx` 的权重转交给 `self.model`
- `self.model` 是 `Qwen3Model`，它继承自 `Qwen2Model`，**有自己的 `load_weights`**
- 所以最终调用的是 `Qwen2Model.load_weights(weights)`——**这才是干活的地方**

> 为什么搞两层？因为外壳 `Qwen3ForCausalLM` 还要处理 `lm_head` 等顶层参数；内部 `Qwen2Model` 处理 Embedding + Decoder 层。`AutoWeightsLoader` 自动按前缀分流。

---

## 4.4 真正干活的 `Qwen2Model.load_weights`（重点）

源码：`vllm-main/vllm/model_executor/models/qwen2.py:461`

```461:524:vllm-main/vllm/model_executor/models/qwen2.py
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if self.quant_config is not None and (
                scale_name := self.quant_config.get_cache_scale(name)
            ):
                ...
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                if name.endswith("scale"):
                    name = maybe_remap_kv_scale_name(name, params_dict)
                    if name is None:
                        continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                if weight_loader == default_weight_loader:
                    weight_loader(param, loaded_weight)
                else:
                    weight_loader(param, loaded_weight, shard_id)
                break
            else:
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                # Remapping the name of FP8 kv-scale.
                name = maybe_remap_kv_scale_name(name, params_dict)
                if name is None:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                if name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params
```

这是整个文件**最值得读 5 遍**的一段。我们拆开来。

### 4.4.1 准备工作

```python
stacked_params_mapping = [
    ("qkv_proj", "q_proj", "q"),
    ("qkv_proj", "k_proj", "k"),
    ("qkv_proj", "v_proj", "v"),
    ("gate_up_proj", "gate_proj", 0),
    ("gate_up_proj", "up_proj", 1),
]
```

这是**融合权重映射表**。每一项三元组 `(param_name, weight_name, shard_id)` 表示：

> 「**Hugging Face 权重文件里**叫 `weight_name` 的权重（如 `q_proj`），实际要被加载到**模型骨架里**叫 `param_name` 的融合算子（如 `qkv_proj`）的第 `shard_id` 段（如 `'q'`）。」

例如：
- HF 的 `model.layers.0.self_attn.q_proj.weight` →  vLLM 的 `model.layers.0.self_attn.qkv_proj.weight` 的 `'q'` 段
- HF 的 `model.layers.0.mlp.gate_proj.weight` →  vLLM 的 `model.layers.0.mlp.gate_up_proj.weight` 的第 `0` 段

```python
params_dict = dict(self.named_parameters(remove_duplicate=False))
```

把模型里所有参数的 `(name, tensor)` 收集到字典里，方便按名字快速查找。

```python
loaded_params: set[str] = set()
```

记录已加载的参数名，**最终返回**给 `DefaultModelLoader.load_weights` 做校验。

### 4.4.2 主循环：处理每个 `(name, loaded_weight)`

```python
for name, loaded_weight in weights:
    if "rotary_emb.inv_freq" in name:
        continue       # rotary embedding 的 inv_freq 是计算出来的，不需要加载
    ...
```

vLLM 用计算的方式生成 rotary embedding 的 `inv_freq`，所以权重文件里的这个张量直接跳过。

接下来分两条路：

#### 路径 A：**这是融合权重的某一段**（关键路径）

```python
for param_name, weight_name, shard_id in stacked_params_mapping:
    if weight_name not in name:        # name 里没有 q_proj/k_proj/... 这个子串？
        continue                       #    那这一项跟我无关，下一项
    name = name.replace(weight_name, param_name)   # name = "model.layers.0.self_attn.qkv_proj.weight"
    ...
    param = params_dict[name]                                            # ① 找到融合算子的目标参数
    weight_loader = getattr(param, "weight_loader", default_weight_loader)  # ② 拿这个参数的 weight_loader
    if weight_loader == default_weight_loader:
        weight_loader(param, loaded_weight)
    else:
        weight_loader(param, loaded_weight, shard_id)                    # ③ 关键：传 shard_id
    break                              # 这条权重已处理完，不要再走 else 分支
```

**核心三步**：

1. **改名**：把 `q_proj` 改成 `qkv_proj`，得到融合算子的目标参数名。
2. **找参数**：从 `params_dict` 拿到目标参数对象（一个 `nn.Parameter`，也就是模型骨架里 `qkv_proj.weight`）。
3. **调用专属 `weight_loader`，传 `shard_id`**：因为目标参数是 `QKVParallelLinear` 创建的，它的 `weight_loader` 知道怎么把 `loaded_weight`（来自 `q_proj` 的整张权重）写到融合参数的「`q` 段」。

> 注意：上面的 `for ... else:` 是 Python 的语法。`for` 循环正常结束（没 `break`）才会进入 `else` 分支。这里的 `break` 表示「这条权重是融合算子的一部分，处理完了」。如果遍历完整个 `stacked_params_mapping` 都没匹配上，就走 `else` 分支——也就是路径 B。

#### 路径 B：**这是普通权重**（非融合）

```python
else:                                          # for-else: for 完整跑完没 break
    if name.endswith(".bias") and name not in params_dict:
        continue                               # GPTQ 量化模型可能有多余的 bias，跳过
    name = maybe_remap_kv_scale_name(name, params_dict)
    if name is None:
        continue
    if is_pp_missing_parameter(name, self):
        continue                               # PP 切分下，这一层不归我管
    if name not in params_dict:
        continue                               # 模型里没有这个参数，跳过（容错）
    param = params_dict[name]
    weight_loader = getattr(param, "weight_loader", default_weight_loader)
    weight_loader(param, loaded_weight)        # 普通加载，不传 shard_id
loaded_params.add(name)
```

普通权重的处理就直观多了：

1. 直接从 `params_dict` 找到对应参数。
2. 调用它的 `weight_loader`（如果有就用，没有就用 `default_weight_loader`）。
3. 不传 `shard_id`，因为不是融合权重。

> **谁会有自定义的 `weight_loader`？**
>
> - `RowParallelLinear` 的权重要按 0 维切（`row_parallel_weight_loader`）
> - `ColumnParallelLinear` 的权重要按 1 维切
> - `VocabParallelEmbedding` 的权重要按词表维度切
> - 普通 `nn.Linear` 不切（用 `default_weight_loader`，就是 `param.data.copy_(loaded_weight)`）

记录到 `loaded_params` 集合里，最终返回。

---

## 4.5 融合算子的内部：`QKVParallelLinear.weight_loader`

最难的一步是**融合权重 + TP 切分**：

> 假设 TP=4，原始 `q_proj.weight` 的 shape 是 `[hidden_size, num_heads * head_dim]`。
> 这一份完整的权重要被切成 4 段（每张 GPU 一段），且写入到一个**已经融合了 q/k/v** 的大参数张量的 **`q` 部分**。

`QKVParallelLinear` 的 `weight_loader` 就处理这件事。源码：`vllm-main/vllm/model_executor/layers/linear.py:1182`

我们看简化后的核心逻辑（去掉 GGUF、bitsandbytes、量化等特殊分支）：

```python
def weight_loader(self, param, loaded_weight, loaded_shard_id=None):
    self.validate_shard_id(loaded_shard_id)              # 校验 shard_id 是 'q'/'k'/'v' 之一
    
    param_data = param.data
    output_dim = getattr(param, "output_dim", None)
    
    assert loaded_shard_id in ["q", "k", "v"]
    
    # ① 算出在融合后参数中的写入位置
    if loaded_shard_id == "q":
        shard_offset = 0
        shard_size = self.num_heads * self.head_size
    elif loaded_shard_id == "k":
        shard_offset = self.num_heads * self.head_size
        shard_size = self.num_kv_heads * self.head_size
    elif loaded_shard_id == "v":
        shard_offset = (self.num_heads + self.num_kv_heads) * self.head_size
        shard_size = self.num_kv_heads * self.v_head_size
    
    # ② 从融合后的参数张量里切出这一段
    param_data = param_data.narrow(output_dim, shard_offset, shard_size)
    
    # ③ 算出这张 GPU 应该拿原始权重的哪一段（TP 切分）
    if loaded_shard_id == "q":
        shard_rank = self.tp_rank
    else:
        shard_rank = self.tp_rank // self.num_kv_head_replicas
    start_idx = shard_rank * shard_size
    
    # ④ 从原始权重里 narrow 出这张 GPU 对应的那一段
    loaded_weight = loaded_weight.narrow(output_dim, start_idx, shard_size)
    
    # ⑤ 真正拷贝（CPU → GPU）
    assert param_data.shape == loaded_weight.shape
    param_data.copy_(loaded_weight)
```

> `tensor.narrow(dim, start, length)` 是 PyTorch 的 API：返回 `tensor` 在 `dim` 维度上 `[start, start+length)` 的视图（view，不拷贝数据）。这里我们只是先「**选出要写的位置**」、「**选出要读的位置**」，最后用 `copy_` 真正搬数据。

我们把这五步翻译成图示。假设：

- `tp_size = 4`，当前 GPU 是 `tp_rank=1`（第二张卡）
- `num_heads_per_partition = 4`（这张 GPU 负责 4 个注意力头）
- `num_kv_heads_per_partition = 2`（这张 GPU 负责 2 个 KV 头，假设 GQA）
- `head_size = 128`

```
原始 q_proj.weight（在 .safetensors 文件里，未切分）:
shape = [hidden_size, total_num_heads * head_size]
     = [hidden_size, 4 * 4 * 128]    （total_num_heads = num_heads_per_partition × tp_size = 4 × 4 = 16）

融合后的 qkv_proj.weight（每张 GPU 持有一份）:
shape = [hidden_size, (num_heads + 2 × num_kv_heads) * head_size]
     = [hidden_size, (4 + 2×2) × 128]
     = [hidden_size, 8 × 128]

       ┌──── q 段 (4 heads × 128) ────┬── k 段 (2 heads × 128) ──┬── v 段 (2 heads × 128) ──┐
       │ shard_offset=0,             │ shard_offset=4×128,      │ shard_offset=6×128,      │
       │ shard_size=4×128            │ shard_size=2×128         │ shard_size=2×128         │
       └─────────────────────────────┴──────────────────────────┴──────────────────────────┘

加载 q_proj 时（shard_id='q'）：
  ① shard_offset = 0
     shard_size   = 4 × 128 = 512
  ② param_data 切片 = qkv_proj.weight[:, 0:512]                  ← 写入位置（融合参数的 q 段）
  ③ tp_rank = 1, start_idx = 1 × 512 = 512
  ④ loaded_weight 切片 = q_proj.weight[:, 512:1024]              ← 读取位置（原始权重的第 2/4 段）
  ⑤ param_data.copy_(loaded_weight)                               ← CPU → GPU 拷贝
```

> **数学口诀**：
> - **融合后参数张量内部**的写入位置，由 `shard_id`（`q/k/v`）决定，每个段顺序排列。
> - **原始 HF 权重内部**的读取位置，由 `tp_rank`（GPU 编号）决定，每张卡拿一片。
> - **写入 size 和读取 size 必须相等**，最后 `copy_` 才能成功。

加载完所有 `q_proj.weight` 后，再处理 `k_proj.weight` 和 `v_proj.weight`，分别写入到 `qkv_proj.weight` 的 `k` 段和 `v` 段。**整个过程对模型代码完全透明**——`Qwen2Model.load_weights` 只是按 `stacked_params_mapping` 遍历、传 `shard_id`，剩下的复杂度由 `QKVParallelLinear.weight_loader` 自己处理。

---

## 4.6 普通权重的加载：`default_weight_loader`

不是融合权重、也不需要 TP 切分的张量，最终走 `default_weight_loader`。

源码：`vllm-main/vllm/model_executor/model_loader/weight_utils.py:1361`

```1361:1379:vllm-main/vllm/model_executor/model_loader/weight_utils.py
def default_weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    """Default weight loader."""
    try:
        if param.numel() == 1 and loaded_weight.numel() == 1:
            # Sometimes scalar values aren't considered tensors with shapes
            # so if both param and loaded_weight are a scalar,
            # reshape to match before copying
            param.data.copy_(loaded_weight.view(param.shape))
        else:
            assert param.size() == loaded_weight.size(), (
                f"Attempted to load weight ({loaded_weight.size()}) "
                f"into parameter ({param.size()})"
            )

            param.data.copy_(loaded_weight)
    except Exception:
        # NOTE: This exception is added for the purpose of setting breakpoint to
        # debug weight loading issues.
        raise
```

**核心一行**：`param.data.copy_(loaded_weight)`。这就是把 CPU 上的 `loaded_weight` 拷贝到 GPU 上的 `param.data`。

> `param.data.copy_(loaded_weight)` 跨设备拷贝：源是 CPU 张量、目标是 GPU 张量时，PyTorch 内部会调用 `cudaMemcpyAsync`，把数据从 pinned memory 异步搬到 GPU 显存。

---

## 4.7 一次完整加载的时序（`load_weights` 路线图）

把上面所有内容串在一张时序图里：

```
DefaultModelLoader.load_weights(model, model_config)
   │
   ├── weights_to_load = {name for name, _ in model.named_parameters()}  ← 期望清单
   │
   ├── self.get_all_weights(model_config, model)  ──→ 生成器 [(name, tensor), ...]
   │       │
   │       └── safetensors_weights_iterator(...)  ──→ 逐个 yield
   │
   ├── model.load_weights(weights_iter)             ← Qwen3ForCausalLM.load_weights
   │       │
   │       └── AutoWeightsLoader(self).load_weights(weights_iter)
   │             │
   │             └── 按 "." 分发到子模块
   │                 │
   │                 ▼ 最终落到 Qwen2Model.load_weights
   │                 │
   │                 │  for (name, loaded_weight) in weights:
   │                 │      ├── 跳过 inv_freq 等无用张量
   │                 │      │
   │                 │      ├── 路径 A: 融合权重（命中 stacked_params_mapping）
   │                 │      │     ├── name = name.replace("q_proj", "qkv_proj")
   │                 │      │     ├── param = params_dict[name]
   │                 │      │     └── param.weight_loader(param, loaded_weight, shard_id="q")
   │                 │      │           │
   │                 │      │           └── QKVParallelLinear.weight_loader
   │                 │      │                  ├── 算 shard_offset / shard_size
   │                 │      │                  ├── param_data.narrow(...) 切出写入位置
   │                 │      │                  ├── loaded_weight.narrow(...) 切出读取位置
   │                 │      │                  └── param_data.copy_(loaded_weight)  ← CPU→GPU 拷贝
   │                 │      │
   │                 │      └── 路径 B: 普通权重
   │                 │            ├── param = params_dict[name]
   │                 │            └── param.weight_loader(param, loaded_weight)
   │                 │                  │
   │                 │                  └── default_weight_loader 或 row/column 切分版本
   │                 │
   │                 └── return loaded_params: set[str]
   │
   └── 校验：weights_not_loaded = weights_to_load - loaded_weights
       如果非空 → ValueError
```

---

## 4.8 自定义 `load_weights` 最少要做什么？

如果我自己写一个新模型，**完全不用融合算子、不用 TP**，那 `load_weights` 可以简单到只做三件事：

1. 接受一个 `(name, tensor)` 的迭代器；
2. 对每一个权重名字做必要的处理（比如改前缀、或者跳过某些）、找到对应的参数、调用 `default_weight_loader`；
3. 返回**已加载权重的名字集合**（`set[str]`）。

伪代码：

```python
def load_weights(self, weights):
    found_params = set()
    params_dict = dict(self.named_parameters())

    for name, loaded_weight in weights:
        if name not in params_dict:
            continue
        param = params_dict[name]
        weight_loader = getattr(param, "weight_loader", default_weight_loader)
        weight_loader(param, loaded_weight)
        found_params.add(name)

    return found_params
```

> 注意：返回值 `found_params` **必须包含所有已加载的权重名字**，因为 `DefaultModelLoader.load_weights` 会用它做完整性校验。漏返一个，校验就会报错说「这个权重没有被加载」。

第 5 章会基于这个最小模板，写一个**真的能在 vLLM 上跑通**的 MLP 模型例子。

---

## 4.9 小结

- 权重加载本质上是**两个集合的对碰**：
  - 模型骨架内部的「期望参数清单」`{name: param}`
  - 权重文件里的「实际权重流」`yield (name, tensor)`
- `Qwen2Model.load_weights` 用 `stacked_params_mapping` 把权重文件里的 `q_proj/k_proj/v_proj` 等独立权重，**改名**成融合算子里的参数（`qkv_proj`），然后传 `shard_id` 给融合算子的 `weight_loader`。
- 融合算子的 `weight_loader` 内部同时处理两件事：**融合内部的写入位置**（`shard_offset`）和**TP 切分的读取位置**（`start_idx`），最后 `copy_` 拷到 GPU。
- 普通权重直接 `default_weight_loader`，等价于 `param.data.copy_(loaded_weight)`。
- 写自己的 `load_weights` 最少要做三件事：遍历权重、按名字找参数、返回已加载名字集合。

下一章我们就把所有零件拼起来，**手把手把一个新模型接入 vLLM**。继续看 [`05_add_new_model_mlp.md`](./05_add_new_model_mlp.md)。
