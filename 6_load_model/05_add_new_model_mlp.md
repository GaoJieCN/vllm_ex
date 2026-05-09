# 第 5 章：实战 —— 手把手把一个 MLP 新模型接入 vLLM

## 这一章要讲什么？

前面四章已经把 vLLM 加载模型的所有机制讲清楚了。这一章是**实战章**：把所有零件拼起来，**亲手把一个全新的模型类型接入 vLLM**。

我们要做的事情：

1. 用 PyTorch 写一个**最简单的 MLP 模型**（一层 Embedding + 两层 Linear + 一个 ReLU）。
2. 用 Hugging Face 标准格式（`config.json` + `model.safetensors`）把权重导出到磁盘。
3. 在 vLLM 里写一个对应的 **MLP 加载实现**（`vllm/model_executor/models/mlp.py`），并且：
   - 把 `nn.Linear` 替换成 vLLM 的 `RowParallelLinear`，把 `nn.Embedding` 替换成 `VocabParallelEmbedding`，让模型自动支持 TP；
   - 写一个简单的 `load_weights` 把磁盘权重灌到这个 vLLM 模型里。
4. 在 `_TEXT_GENERATION_MODELS` 注册表里加一行。
5. 用 vLLM 启动这个新模型并跑一次前向，验证一切正常。

完成这一章后，你**就有能力把任意一个新的 Transformer 模型接入 vLLM**——区别只是结构更复杂、`load_weights` 要处理更多名字罢了。

---

## 5.1 我们要接入的模型：单层 MLP

为了让这个例子尽量简单（不被 attention、rotary embedding 等细节淹没），我们用一个最小的模型：

```
输入 token_ids  (shape: [batch_size, seq_len])
        │
        ▼
[ Embedding (vocab_size=1024, embedding_dim=128) ]
        │
        ▼
[ Linear (128 → 256) ]      ← 我们叫它 fc1
        │
        ▼
[ ReLU ]
        │
        ▼
[ Linear (256 → 10) ]       ← 我们叫它 fc2
        │
        ▼
输出 logits  (shape: [batch_size, seq_len, 10])
```

这个模型的结构虽然不是「真正能跑 LLM 推理」的（输出维度才 10），但**对于学习 vLLM 的接入流程已经足够**——所有要写的代码、要踩的坑都和真实模型一致。

---

## 5.2 第一步：用 PyTorch 写出原始 MLP 模型并导出

我们先用纯 transformers 的 API 把这个模型写出来，**导出成 Hugging Face 格式**。

### 5.2.1 写 `MLPConfig`

每个 Hugging Face 模型都需要一个 `PretrainedConfig` 类来描述它的超参数。

```python
# code/course6/build_mlp_model.py
from transformers import PretrainedConfig

class MLPConfig(PretrainedConfig):
    # transformers 用 model_type 来匹配自动加载的类，这里随便填一个已知的（比如 "llama"）即可，
    # 真正的类型识别在 vLLM 端通过 architectures 字段进行
    model_type = "llama"

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 256,
        output_dim: int = 10,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.vocab_size = 1024     # 词表大小
        self.pad_token_id = -1     # padding 用的占位 id
```

> **小坑**：`model_type` 字段在 transformers 的 `AutoConfig` 路径里有用。我们这里不会真的让 transformers 用 `AutoModel` 加载这个模型，所以填一个已知值就行（这里偷懒填 `"llama"`）。

### 5.2.2 写 `MLPModel`

```python
import torch.nn as nn
from transformers import PreTrainedModel

class MLPModel(PreTrainedModel):
    config_class = MLPConfig

    def __init__(self, config: MLPConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.input_dim,
            padding_idx=config.pad_token_id,
        )
        self.fc1 = nn.Linear(config.input_dim, config.hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(config.hidden_dim, config.output_dim)

    def forward(self, input_ids):
        x = self.embed_tokens(input_ids)
        x = self.fc1(x)
        x = self.relu(x)
        return self.fc2(x)
```

### 5.2.3 导出到 Hugging Face 格式

```python
from transformers import AutoTokenizer

config = MLPConfig(input_dim=128, hidden_dim=256, output_dim=10)
model = MLPModel(config)

save_dir = "/home/test_fss/code/vllm_learn/code/course6/mlp_model"

model.save_pretrained(save_dir)

tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.save_pretrained(save_dir)
```

执行完后，`mlp_model/` 目录里会有这些文件：

```
mlp_model/
├── config.json                ← 模型配置
├── model.safetensors          ← 权重文件
├── tokenizer.json
├── tokenizer_config.json
└── vocab.json / merges.txt    ← gpt2 占位用的分词器
```

最关键的是 `config.json`，打开看一眼：

```json
{
  "architectures": ["MLPModel"],
  "input_dim": 128,
  "hidden_dim": 256,
  "output_dim": 10,
  "model_type": "llama",
  "pad_token_id": -1,
  "vocab_size": 1024,
  ...
}
```

> 注意 `architectures` 字段自动写成了 `["MLPModel"]`——这是因为 `MLPModel.save_pretrained()` 会自动用类名填这个字段。

### 5.2.4 把架构名改成 `MLPForCausalLM`

vLLM 的命名约定是「外壳类叫 `XxxForCausalLM`」。为了和我们后面在 vLLM 里写的外壳类对齐，我们**手动**把 `config.json` 里的 `architectures` 改成：

```json
{
  "architectures": ["MLPForCausalLM"],
  ...
}
```

> 也可以在导出代码里直接 `config.architectures = ["MLPForCausalLM"]`，效果一样。

---

## 5.3 第二步：在 vLLM 里写 `mlp.py`

现在我们要在 vLLM 源码里**新建一个文件** `vllm-main/vllm/model_executor/models/mlp.py`，写出对应的 vLLM 模型实现。

回顾第 3 章和第 4 章，我们需要做的事情：

1. **构造模型骨架**：`MLPForCausalLM` 类（外壳）+ `MLPModel` 类（内部）
2. 把 `nn.Embedding` 换成 `VocabParallelEmbedding`，把 `nn.Linear` 换成 `RowParallelLinear`（或 `ColumnParallelLinear`）
3. 实现 `forward(input_ids, positions, ...)`，签名要和 vLLM 期望的一致
4. 实现 `load_weights(weights)`，把磁盘权重正确地灌到模型里
5. 实现 `compute_logits(hidden_states)`，告诉 vLLM 怎么从 hidden state 算 logits

完整代码（带详细中文注释）：

```python
# vllm-main/vllm/model_executor/models/mlp.py
from collections.abc import Iterable
from typing import Optional, Union

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.sequence import IntermediateTensors


class MLPModel(nn.Module):
    """
    内部模型类。负责构造 Embedding + 两层 Linear + ReLU 的骨架。
    所有 nn.Linear 替换成了 vLLM 的 TP 友好 RowParallelLinear，
    nn.Embedding 替换成了 VocabParallelEmbedding。
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        cfg = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config

        self.embed_tokens = VocabParallelEmbedding(
            cfg.vocab_size,
            cfg.input_dim,
            quant_config=quant_config,
        )

        self.fc1 = RowParallelLinear(
            cfg.input_dim,
            cfg.hidden_dim,
            bias=True,
            quant_config=quant_config,
        )
        self.act = nn.ReLU()
        self.fc2 = RowParallelLinear(
            cfg.hidden_dim,
            cfg.output_dim,
            bias=True,
            quant_config=quant_config,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, IntermediateTensors]:
        x = self.embed_tokens(input_ids)
        x, _ = self.fc1(x)
        x = self.act(x)
        x, _ = self.fc2(x)
        return x


class MLPForCausalLM(nn.Module):
    """
    外壳类。vLLM 在加载和调度时实际调用的就是这个类。
    它持有一个 self.model（内部模型），并实现 vLLM 必需的接口：
      - forward(input_ids, positions, ...)
      - compute_logits(hidden_states)
      - load_weights(weights)
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.config = vllm_config.model_config.hf_config
        self.model = MLPModel(vllm_config=vllm_config, prefix=f"{prefix}.model")

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, IntermediateTensors]:
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )
        return hidden_states

    def compute_logits(self, hidden_states: torch.Tensor) -> Optional[torch.Tensor]:
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """
        自定义权重加载。
        权重文件里的名字是：embed_tokens.weight / fc1.weight / fc1.bias / fc2.weight / fc2.bias
        模型骨架里的名字是：model.embed_tokens.weight / model.fc1.weight / model.fc1.bias / ...
        所以加载时需要在文件名前手动加上 "model." 前缀。
        """
        found_params: set[str] = set()
        params_dict = dict(self.named_parameters())

        for name, loaded_weight in weights:
            target_name = "model." + name
            if target_name not in params_dict:
                continue
            param = params_dict[target_name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            found_params.add(target_name)

        return found_params
```

下面把里面几个**关键设计**讲清楚。

### 5.3.1 为什么 `forward` 要接收 `positions / intermediate_tensors / inputs_embeds`？

vLLM 的 `GPUModelRunner` 调用模型 `forward` 时，**统一传这几个参数**——即使你的模型用不到（比如 MLP 用不到 `positions`，因为没有 attention）。所以即便不用，也要在签名里**接收**它们，否则 vLLM 调用时会报参数错误。

### 5.3.2 为什么用 `RowParallelLinear` 而不是 `ColumnParallelLinear`？

这两个的区别是切分维度不同（详见第 3 章 3.4 节）：

- `ColumnParallelLinear`：按输出维度切，每张 GPU 算 `Y_i = X · A_i`，输出是分片的（如果 `gather_output=False`）
- `RowParallelLinear`：按输入维度切，每张 GPU 算 `Y_i = X_i · A_i`，输出在内部 all-reduce 后是完整的

对于一个连续的两层 Linear（`fc1 → fc2`），最经济的设计是：
- `fc1` 用 `ColumnParallelLinear`（输出分片）
- `fc2` 用 `RowParallelLinear`（输入分片，正好接 `fc1` 的分片输出）

这样**只在 `fc2` 内部 all-reduce 一次**就能拿到正确结果。

但**MLP 例子里我们偷了一下懒，两层都用 `RowParallelLinear`**——它的输入会被自动分片处理（前提是输入维度能被 `tp_size` 整除）。这样写最简单。如果你想做最优 TP，就按上面 col→row 的组合。

> 入门时只要保证「**模型能跑通**」就好。性能优化等之后再做。

### 5.3.3 `RowParallelLinear` 返回什么？

注意 forward 里这两行：

```python
x, _ = self.fc1(x)
x, _ = self.fc2(x)
```

`RowParallelLinear` 的 `forward` 返回值是一个**二元组** `(output, bias)`——这是因为某些场景下 `bias` 不直接加到 `output` 上（用于和后面的 element-wise 操作融合）。我们这里不关心 bias，**用 `_` 接住就好**。

### 5.3.4 `compute_logits` 是干什么的？

vLLM 的调度器在生成下一个 token 时会调用 `model.compute_logits(hidden_states)`，期望返回 `[batch_size, seq_len, vocab_size]` 的 logits。

对于真正的 LLM，这一步通常是 `lm_head` 投影：`logits = LMHead(hidden_states)`。

我们这个 MLP 例子，`fc2` 已经把维度投到 `output_dim=10` 了，所以**直接把 `hidden_states` 当 logits 返回**就行。

### 5.3.5 `load_weights` 的关键：「模型 vs 文件」名字差异

权重文件里的张量名（HF 导出的）：

```
embed_tokens.weight
fc1.weight
fc1.bias
fc2.weight
fc2.bias
```

但 vLLM 模型骨架里的参数名（因为 `MLPForCausalLM.model = MLPModel(...)`，多了一层 `model.`）：

```
model.embed_tokens.weight
model.fc1.weight
model.fc1.bias
model.fc2.weight
model.fc2.bias
```

所以 `load_weights` 里要把权重文件里的 `name` 加上 `"model."` 前缀，再去 `params_dict` 里找。这就是这一行的作用：

```python
target_name = "model." + name
```

> **真实模型里的命名差异更复杂**（HF 的 `model.layers.0.self_attn.q_proj` vs vLLM 的 `model.layers.0.self_attn.qkv_proj`，还要加 `shard_id`），但思路完全一样：**改名 → 找参数 → 调 `weight_loader`**。

### 5.3.6 为什么不直接用 `model.named_parameters()` 取每个参数的 `weight_loader` 这个属性？

`getattr(param, "weight_loader", default_weight_loader)` 是关键：

- **如果 `param` 是 `RowParallelLinear` / `VocabParallelEmbedding` 等的参数**，`__init__` 时已经通过 `set_weight_attrs` 给它挂了 `weight_loader` 属性（处理 TP 切分）
- **如果是普通参数**，没有挂这个属性，`getattr` 返回 fallback 的 `default_weight_loader`

这一行让我们的 `load_weights` 同时支持「TP 友好算子」和「普通算子」，是一种**优雅的多态**。

---

## 5.4 第三步：在注册表里加一行

打开 `vllm-main/vllm/model_executor/models/registry.py`，找到 `_TEXT_GENERATION_MODELS` 字典，加上：

```python
_TEXT_GENERATION_MODELS = {
    ...
    "Qwen3ForCausalLM": ("qwen3", "Qwen3ForCausalLM"),
    "MLPForCausalLM":   ("mlp",   "MLPForCausalLM"),    # ← 新增这一行
    ...
}
```

回顾第 2 章的解释，这一行的含义是：

> 当某个模型的 `config.json` 里 `architectures: ["MLPForCausalLM"]` 时，从 `vllm.model_executor.models.mlp` 模块里 import 名为 `MLPForCausalLM` 的类。

加完这一行就够了：注册表会自动把它包成 `_LazyRegisteredModel`，等到真正用时再 import。

---

## 5.5 第四步：启动 vLLM 并验证

写一个简单的 Python 脚本测试：

```python
from vllm import LLM

# 用我们刚才导出的 MLP 模型路径
llm = LLM(
    model="/home/test_fss/code/vllm_learn/code/course6/mlp_model",
    dtype="float32",
    enforce_eager=True,        # 关掉 CUDA Graph，便于调试
    tensor_parallel_size=1,    # 先用 TP=1
)

# 简单跑一下
outputs = llm.generate(["hello"])
print(outputs[0].outputs[0].text)
```

> **注意**：因为我们的 MLP 模型不是真正的 LLM（输出维度只有 10，远小于词表大小），所以 `generate` 出来的内容是没意义的。但只要**程序不报错地跑完一次前向**，就证明你的接入完全正确。

启动时你会看到 vLLM 输出类似的日志：

```
INFO ... Starting to load model /home/test_fss/.../mlp_model...
INFO ... Loading model from scratch...
INFO ... Loading weights took 0.05 seconds
```

如果有错（比如某个权重没加载、名字对不上），日志会告诉你**确切**是哪个权重出了问题——这正是第 4 章讲的 `weights_to_load - loaded_weights` 校验的功劳。

---

## 5.6 进阶：把 MLP 升级成 col → row 组合 + TP 测试

我们再做一个小升级：把 `fc1` 改成 `ColumnParallelLinear`，让 TP 更经济。

```python
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)

class MLPModel(nn.Module):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        cfg = vllm_config.model_config.hf_config

        self.embed_tokens = VocabParallelEmbedding(
            cfg.vocab_size, cfg.input_dim,
        )
        self.fc1 = ColumnParallelLinear(
            cfg.input_dim, cfg.hidden_dim, bias=True,
        )
        self.act = nn.ReLU()
        self.fc2 = RowParallelLinear(
            cfg.hidden_dim, cfg.output_dim, bias=True,
        )

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        x = self.embed_tokens(input_ids)
        x, _ = self.fc1(x)              # 输出 shape = [batch, seq, hidden_dim/tp]
        x = self.act(x)
        x, _ = self.fc2(x)              # 内部做 all-reduce，输出 shape = [batch, seq, output_dim]
        return x
```

`load_weights` 不需要改——它对算子类型无感，只是把权重名映射好就行。

启动时可以试一下 TP=2：

```python
llm = LLM(
    model=".../mlp_model",
    dtype="float32",
    tensor_parallel_size=2,    # ← 现在用 2 张 GPU
)
```

如果两个 GPU 加载完全一致、输出一致（确切的输出会因为 ReLU 不可逆造成的小差异有点点不同，但形状和量级一致），就证明 TP 也跑通了。

---

## 5.7 把所有要修改的位置整理一份「Checklist」

为了让你以后接入**任何新模型**都能按图索骥，下面是一份精简的修改清单：

| 步骤 | 改什么 | 在哪里 | 需要做什么 |
|---|---|---|---|
| 1 | 写模型实现文件 | **新建** `vllm/model_executor/models/<your_model>.py` | 实现外壳类 `<Model>ForCausalLM` 和内部类 `<Model>Model`，包括 `__init__` / `forward` / `compute_logits` / `load_weights` |
| 2 | 注册到 `_VLLM_MODELS` | **修改** `vllm/model_executor/models/registry.py` | 在 `_TEXT_GENERATION_MODELS`（或对应类别的字典）里加一行 `"<Arch>ForCausalLM": ("<your_model>", "<Arch>ForCausalLM")` |
| 3 | 准备 HF 格式权重 | **任意目录** | 一个含 `config.json` 和 `model.safetensors` 的目录，`config.json` 里 `architectures` 字段指向你的 `<Arch>ForCausalLM` |
| 4 | 启动 vLLM | 命令行或 Python | `vllm serve <你的模型目录>` 或者 `LLM(model=...)` |

如果模型涉及**融合算子**（比如 attention 的 QKV、MLP 的 gate/up），还要：

- 在外壳类上加一个 `packed_modules_mapping = {...}`（参考 `Qwen3ForCausalLM`）
- 内部类的 `load_weights` 里参考 `Qwen2Model.load_weights` 的 `stacked_params_mapping` 模式，把 HF 的独立权重名映射到融合算子并传 `shard_id`

---

## 5.8 常见错误与排查

### 错误 1：`ValueError: Following weights were not initialized from checkpoint: {...}`

**原因**：`load_weights` 没把所有期望的权重都加载，导致校验失败。

**排查**：
1. 看错误信息里没加载的权重名，一般是 `model.xxx`。
2. 在 `load_weights` 里 print 看权重文件里有哪些 `name`，对照看是不是名字映射不对。
3. 检查 `load_weights` 是不是 `return found_params`——返回 `None` 的话校验就跑不动。

### 错误 2：`AttributeError: 'NoneType' object has no attribute 'xxx'`

**原因**：通常是 `vllm_config.model_config.hf_config` 里没有你要用的字段。

**排查**：检查 `config.json` 里有没有定义这个字段。比如我们的 `MLPConfig` 里有 `input_dim/hidden_dim/output_dim`，少一个就会报这个错。

### 错误 3：`RuntimeError: shape mismatch ...`

**原因**：在 TP 下，原始权重某个维度不能被 `tp_size` 整除。

**排查**：检查权重的 shape，确保「按 TP 切分的那一维」能被 `tp_size` 整除。

### 错误 4：`Cannot re-initialize CUDA in forked subprocess`

**原因**：注册模型时 import 路径里有提前触发 CUDA 初始化的代码（比如某个 import 时调用了 `torch.cuda.xxx`）。

**排查**：避免在 `mlp.py` 顶层（模块 import 时）调用任何 CUDA 操作。所有 CUDA 操作必须在 `__init__` 或 `forward` 里——只有 vLLM Worker 子进程会真的进入它们。

---

## 5.9 小结

到这里，你已经把所有零件拼起来了：

1. 写了 `mlp.py`（外壳 + 内部模型 + load_weights）
2. 在 `registry.py` 加了一行注册
3. 用 HF 格式导出了权重文件
4. 启动 vLLM 跑通了一次前向

**整个流程没改一行 C++/CUDA**——只在 Python 层做了适配，因为 vLLM 把所有底层细节（kernel 调度、TP 通信、KV cache 管理）都封装在了 `RowParallelLinear`、`Attention` 等 vLLM 算子里。

回头看[第 1 章给的图](./01_load_model_overview.md#15-一张图总结整个调用链)，你会发现整个加载流程对 MLP 这种新模型**完全没变**：

- `Worker.load_model()` → `GPUModelRunner.load_model()` → `DefaultModelLoader.load_model()`
- `initialize_model` 用第 2 章讲的注册表机制找到 `MLPForCausalLM` 类，然后调用它的 `__init__`
- `load_weights` 调用 `MLPForCausalLM.load_weights`（你自己写的那个）
- 校验权重清单 → 返回模型

你只需要写 `mlp.py` 和加一行注册——**剩下的 vLLM 全部搞定**。这就是模型注册表 + 懒加载架构的威力。

接下来的最后一章（[`06_summary.md`](./06_summary.md)）会做一个总结，并回答几个学完之后大家最容易混的概念问题。
