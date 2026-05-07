# 第 4 节：用 PyTorch forward hook 做逐层对齐

## 这一节要讲什么？

上一节我们用 HuggingFace `output_hidden_states=True` 获得了「**每个 Transformer block 输出**」的中间张量。但这里有两个问题：

1. **粒度太粗**：`output_hidden_states` 只给你「Transformer block 之间」的 hidden state，**block 内部**（attention 子模块、MLP 子模块、各个 LayerNorm）的中间结果完全看不到。如果 bug 藏在 attention 子模块里，你只知道「这个 block 算错了」，但不知道是 q_proj 错了、还是 RoPE 错了、还是 softmax 错了。
2. **vLLM 一侧没有这个开关**：vLLM 的 `LLM.generate()` 接口压根不暴露中间 hidden state，你拿不到。

解决方案：**PyTorch 的 forward hook（前向钩子）**。它是 PyTorch 自带的、几乎所有调试场景都用得到的「插桩工具」。

读完本节，你将能：

- 解释 forward hook 是什么、为什么它能在「不改源码」的情况下抓出中间张量
- 自己写一个「按名字注册 hook、收集张量、保存到字典」的工具类
- 在 vLLM 加载完模型之后，给 vLLM 内部的子模块挂 hook
- 处理几个 vLLM 特有的坑：分布式张量并行（TP）下 hook 抓到的是分片张量

---

## 4.1 forward hook 是什么？

PyTorch 给每个 `nn.Module` 都提供了三种 hook：

| 名称 | 触发时机 | 拿得到什么 |
|------|----------|------------|
| `register_forward_pre_hook` | forward 调用之前 | 输入张量 |
| `register_forward_hook` | forward 调用之后 | 输入张量 + 输出张量 |
| `register_full_backward_hook` | backward 调用之后 | 梯度 |

我们做对精度只关心前向，所以**只用 `register_forward_hook`**。

### 它的工作原理

`nn.Module.__call__` 内部大致长这样（伪代码）：

```python
class Module:
    def __call__(self, *args, **kwargs):
        # 1. \u8fd0\u884c\u6240\u6709 forward_pre_hook
        for hook in self._forward_pre_hooks.values():
            hook(self, args)

        # 2. \u8fd0\u884c forward()
        output = self.forward(*args, **kwargs)

        # 3. \u8fd0\u884c\u6240\u6709 forward_hook
        for hook in self._forward_hooks.values():
            new_output = hook(self, args, output)
            if new_output is not None:
                output = new_output

        return output
```

也就是说：**任何 `nn.Module` 在被调用时，PyTorch 都会自动顺便调用我们注册的 hook 函数**——不需要改 module 的源码。

### 一个最小例子

```python
import torch
import torch.nn as nn

linear = nn.Linear(4, 8)

# \u5b9a\u4e49 hook \u51fd\u6570\uff1asignature \u5fc5\u987b\u662f (module, inputs, output)
def my_hook(module, inputs, output):
    print(f"  module: {module.__class__.__name__}")
    print(f"  input shape: {inputs[0].shape}")
    print(f"  output shape: {output.shape}")

# \u6ce8\u518c hook
handle = linear.register_forward_hook(my_hook)

# \u8fd0\u884c forward
y = linear(torch.randn(2, 4))

# \u4e0d\u7528\u4e86\u8bb0\u5f97 remove\uff0c\u5426\u5219 hook \u4f1a\u4e00\u76f4\u751f\u6548
handle.remove()
```

输出：

```
  module: Linear
  input shape: torch.Size([2, 4])
  output shape: torch.Size([2, 8])
```

---

## 4.2 关键 API：`register_forward_hook` 的细节

### hook 函数的签名（signature）

```python
def hook(module: nn.Module, inputs: tuple, output) -> Optional[Any]:
    ...
```

| 参数 | 含义 |
|------|------|
| `module` | 被 hook 的模块本身（即 `self`） |
| `inputs` | 一个 tuple，对应 `module.forward()` 的 `*args` |
| `output` | `module.forward()` 的返回值 |

> **注意**：`inputs` 始终是 tuple，即使只有一个参数也会包成 `(x,)`。所以读单输入是 `inputs[0]`。

### 返回值

- 默认返回 `None`：hook 只「观察」，不修改输出。
- 返回非 None 值：替换 `module.forward()` 的输出。**调试时不要这样做**。

### 注册多个 hook

同一个 module 可以注册多个 hook，按注册顺序触发。卸载用：

```python
handle.remove()
```

如果你忘了 remove，下次再 forward 时它仍然会被调用。在交互式调试（比如 Jupyter）里这是个常见 bug。**必须配合 `try/finally` 保证 remove**。

### 可重入性 / 张量克隆

很重要的细节：**hook 拿到的 `output` 是原模块输出的「同一个张量引用」**。如果后续模块会**原地修改（in-place）**这个张量，等 hook 跑完你再去看，就已经是被改过的了。

> **工程经验**：在 hook 里**永远 `.detach().clone()`**，把张量复制一份再保存：
>
> ```python
> def hook(mod, inputs, output):
>     storage[name] = output.detach().clone().cpu()
> ```

---

## 4.3 一个可复用的「按名字收集中间张量」工具

下面是一个工程上常用的工具类，能：

- 给一个 root module，遍历所有子模块
- 按子模块的「全名」（`model.layers.0.self_attn.q_proj` 这种）注册 hook
- 把每个子模块的输出存到一个字典里，key 就是名字

完整代码（也在 `code/03_hooks/named_hooks.py`）：

```python
import torch
import torch.nn as nn
from typing import Optional


class LayerwiseRecorder:
    """\u9010\u5c42\u5f20\u91cf\u8bb0\u5f55\u5668\u3002

    \u7ed9\u5b9a\u4efb\u610f nn.Module \u6839\uff0c\u53ef\u4ee5\uff1a
      - \u6309\u540d\u5b57\u8fc7\u6ee4\u9700\u8981\u8bb0\u5f55\u54ea\u4e9b\u5c42\uff08\u6b63\u5219\u8868\u8fbe\u5f0f\uff09
      - \u8fd0\u884c forward \u540e\uff0c\u4e2d\u95f4\u5f20\u91cf\u4f1a\u88ab\u4fdd\u5b58\u5728 self.outputs[name] \u4e2d
      - \u5728 with \u8bed\u53e5\u91cc\u4f7f\u7528\uff0c\u7ed3\u675f\u540e\u81ea\u52a8\u53d6\u4e0b\u6240\u6709 hook
    """

    def __init__(
        self,
        root: nn.Module,
        include_pattern: Optional[str] = None,
        exclude_pattern: Optional[str] = None,
    ):
        self.root = root
        self.include_pattern = include_pattern
        self.exclude_pattern = exclude_pattern
        self.outputs: dict[str, torch.Tensor] = {}
        self._handles = []

    def _should_record(self, name: str) -> bool:
        import re
        if self.include_pattern and not re.search(self.include_pattern, name):
            return False
        if self.exclude_pattern and re.search(self.exclude_pattern, name):
            return False
        return True

    def _make_hook(self, name: str):
        def hook(module, inputs, output):
            # \u5982\u679c output \u662f tuple\uff08\u6bd4\u5982 RowParallelLinear\u3001\u6709\u4e9b attention\uff09\uff0c\u53ea\u53d6\u7b2c\u4e00\u4e2a
            if isinstance(output, tuple):
                output = output[0]
            if not isinstance(output, torch.Tensor):
                return  # \u8df3\u8fc7\u975e\u5f20\u91cf\u8f93\u51fa
            # \u5fc5\u987b detach + clone\uff0c\u907f\u514d\u540e\u7eed\u7b97\u5b50\u539f\u5730\u4fee\u6539
            self.outputs[name] = output.detach().clone().cpu()
        return hook

    def __enter__(self):
        for name, module in self.root.named_modules():
            if name == "":
                continue                       # \u8df3\u8fc7\u6839\u8282\u70b9\u81ea\u8eab
            if not self._should_record(name):
                continue
            handle = module.register_forward_hook(self._make_hook(name))
            self._handles.append(handle)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles.clear()
```

### 使用方式

```python
import torch.nn as nn

model = MyModel()
with LayerwiseRecorder(model, include_pattern=r"layers\.\d+$") as rec:
    y = model(x)

# rec.outputs \u73b0\u5728\u662f\uff1a
# {
#   "layers.0":  tensor(...),
#   "layers.1":  tensor(...),
#   ...
# }
```

`with` 退出时自动清理 hook，不会有残留。

---

## 4.4 给 vLLM 的模型挂 hook：怎么找到 root module

vLLM 的 `LLM(...)` 类是一个高度封装的对象，你不能直接拿到 PyTorch 的 `nn.Module`。但有一条「钻进去」的路径：

```python
from vllm import LLM

llm = LLM(model="/path/to/model", dtype="float32", enforce_eager=True)

# \u70b9\u8fdb\u53bb\u62ff PyTorch model\uff08\u8fd9\u4e9b\u5c5e\u6027\u540d\u4f1a\u968f vLLM \u7248\u672c\u5fae\u5c0f\u8c03\u6574\uff0c\u4ee5 v1 engine \u4e3a\u4f8b\uff09\u3002
# \u9762\u5411 v1 \u4ee3\u7801\u8def\u5f84\uff1a
engine = llm.llm_engine                                                         # AsyncLLM / LLMEngine
core = engine.engine_core                                                       # EngineCore
executor = core.model_executor                                                  # Executor
# \u5355\u5361\u573a\u666f\uff1a
worker = executor.driver_worker                                                 # Worker
runner = worker.model_runner                                                    # GPUModelRunner
pytorch_model = runner.model                                                    # \u8fd9\u4e2a\u624d\u662f nn.Module
```

> **重要**：上面这条路径在 vLLM 不同版本之间会有差异。出问题时**直接 `print(dir(...))`** 一层层往里扒，很快就能找到。

如果你只用单卡（tensor_parallel_size=1），路径基本就是：

```python
pytorch_model = llm.llm_engine.engine_core.model_executor.driver_worker.model_runner.model
```

拿到 `pytorch_model` 之后就可以挂 hook：

```python
with LayerwiseRecorder(pytorch_model, include_pattern=...) as rec:
    out = llm.generate(prompt_token_ids=[[1, 2, 3]], sampling_params=SamplingParams(max_tokens=1))

vllm_intermediate = rec.outputs           # \u8fd9\u4e2a\u5b57\u5178\u91cc\u5c31\u662f\u5404\u4e2a\u4e2d\u95f4\u5f20\u91cf
```

`include_pattern` 怎么写？先 print 一遍所有 module name 看一眼：

```python
for name, _ in pytorch_model.named_modules():
    print(name)
```

输出大概长这样（以 Qwen2 为例）：

```
                                       (root)
model
model.embed_tokens
model.layers
model.layers.0
model.layers.0.input_layernorm
model.layers.0.self_attn
model.layers.0.self_attn.qkv_proj
model.layers.0.self_attn.o_proj
model.layers.0.self_attn.rotary_emb
model.layers.0.post_attention_layernorm
model.layers.0.mlp
model.layers.0.mlp.gate_up_proj
model.layers.0.mlp.down_proj
model.layers.0.mlp.act_fn
model.layers.1
...
model.norm
lm_head
```

按需要写 pattern：

```python
# \u53ea\u770b "block \u8fb9\u754c"\u7684 hidden state\uff08\u5bf9\u5e94 HF \u7684 hidden_states tuple\uff09
include_pattern = r"^model\.layers\.\d+$"

# \u770b\u6240\u6709\u5b50\u5c42\uff08debug \u91cd\u70b9\u5c42\u65f6\u7528\uff0c\u8f93\u51fa\u4f1a\u591a\uff09
include_pattern = r"^model\.layers\.0\."
```

---

## 4.5 vLLM 特有的坑：分片张量

vLLM 的 `RowParallelLinear` / `ColumnParallelLinear` / `QKVParallelLinear` 在 TP > 1 时**只持有自己 rank 的那一份权重**。它们 forward 的输出**也是分片的**。

考虑下面这个 case（tp_size=2）：

- HuggingFace 一侧：`q_proj` 是一个完整的 `nn.Linear(hidden, num_heads * head_dim)`，输出 shape = `[seq, num_heads * head_dim]`。
- vLLM 一侧：`qkv_proj` 是一个 `QKVParallelLinear`，每张卡只算一半的头。所以 rank0 上 hook 抓到的输出 shape = `[seq, (num_heads / 2) * head_dim * 3]`（还是 q+k+v 拼在一起）。

**直接对比是错的**——形状都不一样。

#### 解决方案

**情况 1**：你只关心「block 之间的 hidden state」

block 之间的 hidden state（`model.layers.0` 的输出）是已经做完 all-reduce 的完整张量，**所有 rank 都一致**——这种情况直接对比就行。

**情况 2**：你需要看 block 内部的中间张量（比如 `q_proj` 的输出）

你需要在 vLLM 一侧手动把分片张量「all-gather 起来」再保存。但这个操作很容易破坏后续 forward。比较稳的做法是：

- 测试时把 `tensor_parallel_size=1`，单卡跑，绕开这个问题。
- 等单卡对齐后，再放到 TP 下做粗粒度（block 之间）对齐。

> **本章的练习一律用 `tensor_parallel_size=1`**，避免在「学对精度」时同时被 TP 折磨。第 5 节我们也只比 block 之间的 hidden state。

---

## 4.6 误差累积：为什么越靠后的层差异越大？

下面这个图说明「为什么所有层的 atol 不能用同一个数」：

```
Layer 0  ──[diff = 1e-5]──►  Layer 1
                                 │  Layer 1 \u8f93\u5165\u5df2\u7ecf\u9519\u4e86 1e-5
                                 ▼
Layer 1 forward (\u672c\u8eab\u5b8c\u7f8e)  ──►  diff \u53ef\u80fd\u88ab\u653e\u5927\u5230 5e-5
                                 │
                                 ▼
Layer 2 forward                ──►  diff = 2e-4
                                 │
                                 ▼
Layer N forward                ──►  diff \u53ef\u80fd\u8fbe\u5230 1e-2
```

每一层的内部运算（矩阵乘 + LayerNorm + 激活）都会**放大**前一层带来的小误差。这种现象叫「**误差累积（error accumulation）**」。所以工程上的做法是：

- **「逐层差量（per-layer delta）」比绝对值更有诊断意义**：算 `delta_i = (test_i - ref_i) - (test_{i-1} - ref_{i-1})`。如果某一层的 delta 突然爆炸，那 bug 就在这一层。
- 整体 logits 的 atol 阈值应该设得**比单层宽 10 ~ 100 倍**。

```python
def find_first_bad_layer(test_states, ref_states, atol=1e-3):
    """\u8fd4\u56de\u7b2c\u4e00\u4e2a\u5dee\u5f02\u8d85\u8fc7 atol \u7684\u5c42\u540d\u3002"""
    for name in test_states:
        if name not in ref_states:
            continue
        diff = (test_states[name].float() - ref_states[name].float()).abs().max().item()
        if diff > atol:
            return name, diff
    return None, 0.0
```

---

## 4.7 forward hook 全流程示例

把上面所有内容串起来，对一个简单的两层 MLP 做个 demo：

```python
import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


# \u53c2\u8003 vs \u5f85\u6d4b\uff0c\u53c2\u6570\u590d\u5236\u4e00\u4efd\u4fdd\u8bc1\u4e0e\u53c2\u8003\u4e00\u81f4
ref = MLP().eval()
test = MLP().eval()
test.load_state_dict(ref.state_dict())

# \u6545\u610f\u5728 test \u4e0a\u52a8\u4e2a"bug"\uff1afc1.bias \u4e58 1.01 \u53d8\u5f97\u4e0d\u4e00\u81f4
with torch.no_grad():
    test.fc1.bias.mul_(1.01)

# \u6536\u96c6\u4e2d\u95f4\u5f20\u91cf
ref_outputs, test_outputs = {}, {}
for name, mod in ref.named_modules():
    if name == "":
        continue
    mod.register_forward_hook(
        lambda m, i, o, n=name: ref_outputs.update({n: o.detach().clone()})
    )
for name, mod in test.named_modules():
    if name == "":
        continue
    mod.register_forward_hook(
        lambda m, i, o, n=name: test_outputs.update({n: o.detach().clone()})
    )

x = torch.randn(2, 8)
with torch.no_grad():
    ref(x); test(x)

# \u9010\u5c42\u6253\u5370 max abs error
for name in ref_outputs:
    diff = (ref_outputs[name] - test_outputs[name]).abs().max().item()
    print(f"{name:10s}  max_abs_error = {diff:.4e}")
```

输出（具体数值你跑出来会略有不同）：

```
fc1         max_abs_error = 1.2334e-02
act         max_abs_error = 1.2334e-02
fc2         max_abs_error = 4.5678e-02
```

观察：

- `fc1` 是第一层差异不为 0 的层 → 这就是「第一个出问题的层」。
- 后面 `act` 和 `fc2` 都差，是因为输入已经错了（误差传递）。

**结论**：bug 在 `fc1` ——和我们故意改的 `fc1.bias` 一致。

> 这就是 forward hook 做对精度的全部精髓：**找到第一个「突然出问题」的层，bug 就在那里**。

---

## 4.8 动手练习：写一个最小的「逐层对齐器」

练习目标：基于 4.7 节的例子，实现一个 `LayerwiseAligner` 类，要求：

1. `__init__(ref_model, test_model, atol=1e-5)`：传入两个 PyTorch 模型和阈值。
2. `align(x)`：用同一个输入跑两个模型，注册 hook 收集中间张量，对比，**返回一个报告**：
   - 第一个超阈值的层名
   - 每层的 max_abs_error
3. 用上下文管理器（`with`）保证 hook 自动清理。

提示：可以直接用 4.3 节的 `LayerwiseRecorder` 跑两次。

预期 API：

```python
aligner = LayerwiseAligner(ref_model, test_model, atol=1e-5)
report = aligner.align(x)
print(report.first_bad_layer)         # \u4f8b\u5982: "fc1"
for layer, err in report.errors.items():
    print(f"  {layer}  -> {err:.4e}")
```

参考实现见 `code/03_hooks/named_hooks.py` 末尾的 demo（按文件运行就能看到效果）。

---

## 4.9 本节小结

- forward hook 是 PyTorch 自带的「插桩工具」，**不改源码**就能抓出任意子模块的输入输出。
- 注册后**记得在 `with`/`finally` 里 remove**，避免污染后续 forward。
- hook 拿到的张量要 `.detach().clone()` 再保存，防止后续算子原地修改。
- vLLM 的模型可以通过 `llm.llm_engine.engine_core.model_executor.driver_worker.model_runner.model` 拿到。
- TP 下的子模块输出是分片的，**入门阶段一律 `tensor_parallel_size=1`**。
- 误差会逐层累积，**找第一个「突然变差」的层就能定位 bug**。

下一节我们就要把所有零件拼起来：把上一章的 MLP 模型在 HuggingFace 和 vLLM 两边都跑一遍，挂 hook 收集中间张量，找出（如果有的话）实现 bug，最后把它对到 1e-5 以内。

## 配套代码

```bash
python code/03_hooks/basic_hook.py        # \u6700\u5c0f\u4f8b\u5b50
python code/03_hooks/named_hooks.py       # LayerwiseRecorder \u5b8c\u6574\u5b9e\u73b0 + demo
```
