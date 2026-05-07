# 第 3 节：搭建参考实现（用 HuggingFace transformers）

## 这一节要讲什么？

要做对精度，必须先有「参考实现（reference implementation）」。本节我们把这件事做得**工程上干干净净**：

1. 解释为什么 HuggingFace transformers 是 vLLM 对精度时的「天然参考」。
2. 讲清楚搭参考实现时**最容易踩的 4 个坑**：dtype、device、随机性、padding。
3. 给一份**可复用的模板代码**：固定输入 → 跑 HuggingFace → 把输出张量保存到磁盘。

读完本节，你会得到一个「能拿来反复使用的参考输出文件」，后面无论 vLLM 一侧改多少次代码，都可以拿这个文件来对。

---

## 3.1 为什么选 HuggingFace transformers 作为参考

`transformers` 是几乎所有开源大模型的「事实标准实现」：

- 模型作者发布权重时，配套的就是 `transformers` 的实现。
- 它的代码非常**朴素**：用纯 PyTorch 算子（`nn.Linear`、`F.softmax`、`torch.matmul` 等），不做融合、不做并行、不做 KV cache 的复杂分页。
- 朴素 = **慢**，但也 = **数值上最可信**。

而 vLLM 是「面向部署」的：

- 各种 fused kernel（`qkv_proj`、`gate_up_proj`）
- 各种并行（TP / PP / DP）
- 各种 KV cache 优化（PagedAttention、Prefix Caching）

这些优化都可能引入数值差异。要找出「我的实现是不是错的」，就要拿一个「肯定不错的实现」做参照——这个角色就是 transformers。

> **比喻**：transformers 像一把刻度精准但很慢的卡尺，vLLM 像一个高速量产的电子卡尺。我们用前者校准后者的读数。

---

## 3.2 搭参考实现的「4 个一致性约束」

要让 HuggingFace 的输出真的能作为「参考」，下面 4 件事必须和 vLLM 那边对齐。任何一项错了，比对结果就完全不可信。

### 约束 1：模型权重必须完全相同

最容易忽略的：你不能这边 `transformers.from_pretrained("Qwen3-1.7B")` 拉一份，那边 vLLM 用本地的另一个权重目录。两边必须用**同一个权重目录**。

```python
MODEL_DIR = "/path/to/Qwen3-1.7B"          # \u4e24\u8fb9\u90fd\u4ece\u8fd9\u4e2a\u8def\u5f84\u52a0\u8f7d
hf_model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, ...)
# vLLM \u4e00\u4fa7\uff1a llm = LLM(model=MODEL_DIR, ...)
```

### 约束 2：dtype 必须一致

如果 vLLM 用 bf16 跑、HuggingFace 用 fp32 跑，比出来的差异有相当一部分是「dtype 差异」，不是「实现差异」。这种比对**没有诊断价值**。

正确做法是「**两边都用同样 dtype 跑**」或者「**两边都用 fp32 跑**」（最干净）：

```python
hf_model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR, torch_dtype=torch.float32     # \u53c2\u8003\u5b9e\u73b0\u7528 fp32\uff08\u9ed8\u8ba4\u9009\u9879\uff09
)

# vLLM \u4e00\u4fa7\uff1a
llm = LLM(model=MODEL_DIR, dtype="float32", enforce_eager=True)
```

> **`enforce_eager=True` 是关键**：vLLM 默认会用 CUDA Graph 来加速，但这会让某些算子的执行路径和「正常 forward」不同，反而引入额外差异。对精度时**必须关掉**。

### 约束 3：device 一致 / 决定性算子

如果一边在 GPU 跑、另一边在 CPU 跑，由于浮点 kernel 实现不同，会有差异。最稳的做法是**两边都在同一张 GPU 上跑**。

而且某些 GPU kernel 是非确定性的（non-deterministic）——同一份输入跑两次结果都可能不一样（一般在 1e-6 量级）。可以加：

```python
import torch
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

### 约束 4：输入完全相同

输入要包含：

- **`input_ids`**：固定的整数序列，比如 `[1, 2, 3, 4, ..., 16]`
- **`attention_mask`**：和 `input_ids` 形状相同的 0/1 张量
- **`position_ids`**：可选，但建议显式传

vLLM 调度器内部会做自己的 batching、prefix caching 等，但**只要给的是同一段 prompt**，对齐时只要看「最后一个 token 的 logits」即可。

---

## 3.3 一个可复用的「跑 HuggingFace 参考」模板

下面这段代码是**通用模板**，对任何 HuggingFace 兼容的因果语言模型（Causal Language Model）都适用。完整版本在 `code/02_reference/run_hf_reference.py`：

```python
"""\u8fd0\u884c HuggingFace transformers \u4f5c\u4e3a\u53c2\u8003\u5b9e\u73b0\uff0c\u4fdd\u5b58 logits \u548c hidden states\u3002

\u4e3a\u4f55\u8fd9\u6837\u5199\uff1a
- \u56fa\u5b9a\u968f\u673a\u79cd\u5b50\u3001\u56fa\u5b9a\u8f93\u5165 token\uff0c\u4fdd\u8bc1\u591a\u6b21\u8fd0\u884c\u5b8c\u5168\u4e00\u81f4
- \u5728 fp32 + GPU + \u5173\u95ed cudnn benchmark \u73af\u5883\u4e0b\u8dd1\uff0c\u907f\u514d\u4efb\u4f55\u989d\u5916\u5dee\u5f02\u6e90
- \u8f93\u51fa\u4fdd\u5b58\u4e3a torch \u5f20\u91cf\u6587\u4ef6 (.pt)\uff0c\u540e\u7eed\u811a\u672c\u53ef\u53cd\u590d\u8bfb\u53d6
"""
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def setup_determinism(seed: int = 0) -> None:
    """\u8bbe\u7f6e\u968f\u673a\u79cd\u5b50\u4e0e\u786e\u5b9a\u6027\u9009\u9879\uff0c\u4f7f\u591a\u6b21\u8fd0\u884c\u7ed3\u679c\u53ef\u590d\u73b0\u3002"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_reference_model(model_dir: str, device: str = "cuda"):
    """\u52a0\u8f7d HuggingFace \u53c2\u8003\u5b9e\u73b0\uff0c\u7edf\u4e00\u7528 fp32\u3002"""
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float32,           # \u53c2\u8003\u5b9e\u73b0\u4e00\u5f8b fp32
        trust_remote_code=False,
    ).to(device).eval()                       # eval \u6a21\u5f0f\u5173 dropout
    return model


def fixed_input(tokenizer, device: str = "cuda") -> dict:
    """\u6784\u9020\u4e00\u4e2a\u56fa\u5b9a\u7684\u5c0f\u8f93\u5165\uff0c\u907f\u514d\u968f\u673a\u91c7\u6837\u3002"""
    text = "Hello world!"                    # \u4f60\u53ef\u4ee5\u6362\uff0c\u4f46\u4e24\u8fb9\u8981\u5b8c\u5168\u4e00\u81f4
    encoded = tokenizer(text, return_tensors="pt")
    return {k: v.to(device) for k, v in encoded.items()}


def run_reference(
    model_dir: str,
    save_path: str = "reference_outputs.pt",
    device: str = "cuda",
) -> None:
    setup_determinism()

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = load_reference_model(model_dir, device=device)

    inputs = fixed_input(tokenizer, device=device)

    with torch.no_grad():
        outputs = model(
            **inputs,
            output_hidden_states=True,       # \u8ba9 transformers \u8f93\u51fa\u6bcf\u4e00\u5c42 hidden states
            return_dict=True,
        )

    # outputs.hidden_states \u662f\u4e00\u4e2a tuple\uff1a(embed_output, layer1_output, ..., layerN_output)
    # outputs.logits \u662f\u6700\u540e\u4e00\u5c42 LM Head \u7684\u8f93\u51fa
    payload = {
        "input_ids": inputs["input_ids"].cpu(),
        "attention_mask": inputs["attention_mask"].cpu(),
        "logits": outputs.logits.cpu(),
        "hidden_states": [h.cpu() for h in outputs.hidden_states],
    }
    torch.save(payload, save_path)
    print(f"\u5df2\u4fdd\u5b58\u53c2\u8003\u8f93\u51fa\u5230\uff1a{save_path}")
    print(f"  logits shape         = {tuple(outputs.logits.shape)}")
    print(f"  hidden_states layers = {len(outputs.hidden_states)}")


if __name__ == "__main__":
    MODEL_DIR = os.environ.get("MODEL_DIR", "/path/to/your/model")
    run_reference(MODEL_DIR, save_path="reference_outputs.pt")
```

---

## 3.4 把这段代码逐块拆开讲

### 3.4.1 为什么用 `output_hidden_states=True`？

```python
outputs = model(**inputs, output_hidden_states=True, return_dict=True)
```

如果不传这个参数，HuggingFace 默认只返回最后一层的 logits。你根本拿不到中间层的 hidden state，也就没法做「逐层对齐」。

返回后 `outputs.hidden_states` 是一个 **tuple**，长度是 `num_layers + 1`：

| 索引 | 含义 |
|------|------|
| `hidden_states[0]` | Embedding 层的输出（即第 1 个 Transformer block 的输入） |
| `hidden_states[1]` | 第 1 个 Transformer block 的输出 |
| `hidden_states[2]` | 第 2 个 Transformer block 的输出 |
| ... | ... |
| `hidden_states[N]` | 第 N 个 Transformer block 的输出（送进 lm_head 之前） |

后续对齐时，我们就拿 vLLM 一侧的相同位置的 hidden state 来比。

### 3.4.2 为什么 `model.eval()` 要加？

```python
model.eval()
```

`eval()` 会把所有 `Dropout` 层关闭、把所有 `BatchNorm` 切换到推理模式。如果忘了加，dropout 会引入随机噪声，比对就完全没意义。

> **小贴士**：vLLM 在 `LLM(...)` 创建时会**自动**进入推理模式（不调用 `train()`），所以 vLLM 一侧不需要你手动写 `eval()`。

### 3.4.3 为什么用 `with torch.no_grad()`?

```python
with torch.no_grad():
    outputs = model(...)
```

理由有两个：

1. **省显存**：不用建反向图，可以跑更大 batch。
2. **数值上更确定**：在某些 PyTorch 版本里，`torch.compile`、`torch.autocast` 会因为 autograd 上下文而走不同的路径。`no_grad` 让它们走最简单的路径，结果更稳定。

vLLM 一侧也是「推理模式 + 无梯度」，所以两边路径一致。

### 3.4.4 输出为什么 `.cpu()` 之后再保存？

```python
"logits": outputs.logits.cpu(),
```

如果直接 `torch.save(outputs.logits)`，张量会带着 GPU 信息一起保存。下次 `torch.load` 时如果 GPU 不在或者卡号不一样，就会报错。**保存到磁盘前 `.cpu()` 是好习惯**。

---

## 3.5 一个常被忽略的细节：`tokenizer` 的版本

有时你会发现：

> 我用同一个模型目录、同一个 prompt，HuggingFace 的 `input_ids` 和 vLLM 的 `input_ids` **不一样**！

原因往往是：

- HuggingFace 调用 `AutoTokenizer.from_pretrained` 用的是「fast tokenizer（基于 Rust）」
- vLLM 内部可能用「slow tokenizer（基于 Python）」
- 两者在某些边界情况（特殊符号、空格处理）上**真的不同**

排查办法：在两边都打印 `input_ids` 的 list，**人眼对比**。如果不一样，最稳的做法是**直接从外面传 `input_ids`**，绕开 tokenizer 差异：

```python
# \u5728\u8c03\u8bd5\u811a\u672c\u91cc\u624b\u52a8\u51c6\u5907 input_ids
input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long, device="cuda")

# \u4e24\u8fb9\u90fd\u76f4\u63a5\u4f20\u8fd9\u4e2a tensor
hf_outputs = hf_model(input_ids=input_ids, ...)
vllm_outputs = llm.generate(prompt_token_ids=[[1, 2, 3, 4, 5]], ...)
```

---

## 3.6 「金标」文件的复用

跑完 `run_hf_reference.py` 后，你会得到一个 `reference_outputs.pt`。这个文件**应该被反复使用**：

- 每次你改 vLLM 一侧的代码，重新跑一遍 vLLM，然后和这个文件比。
- 文件里包含 `input_ids`，所以**你不会忘记当时用的是什么 prompt**。
- 文件里包含 `hidden_states` 列表，可以做逐层对齐。
- 文件可以传给同事，或者 commit 到 CI 测试集里。

> **工程小技巧**：把 `reference_outputs.pt` 和它的 hash 一起 commit 到仓库里，CI 跑对精度时自动加载，能让回归测试（regression test）变得非常稳健。

---

## 3.7 动手练习：自己跑出一个参考输出

这一节的练习是**让脚本真的跑通**：

1. 准备一个 HuggingFace 上的小模型权重目录（推荐：`Qwen/Qwen2.5-0.5B`，只有几百兆，下载快），或者直接用「模型加载」一章生成的 MLP 模型目录。
2. 把 `code/02_reference/run_hf_reference.py` 里的 `MODEL_DIR` 改成你的路径。
3. 运行：
   ```bash
   MODEL_DIR=/path/to/your/model python code/02_reference/run_hf_reference.py
   ```
4. 检查输出的 `reference_outputs.pt`：
   ```python
   import torch
   p = torch.load("reference_outputs.pt")
   for k, v in p.items():
       if isinstance(v, list):
           print(k, "len =", len(v), "first shape =", tuple(v[0].shape))
       else:
           print(k, "shape =", tuple(v.shape))
   ```

如果一切正常，你应该看到类似：

```
input_ids       shape = (1, 4)
attention_mask  shape = (1, 4)
logits          shape = (1, 4, 151936)
hidden_states   len = 25 first shape = (1, 4, 1024)
```

> 这就是后续对齐时不断引用的「金标」。

---

## 3.8 本节小结

- HuggingFace transformers 是 vLLM 对精度时**首选**的参考实现：朴素、慢但数值可信。
- 搭参考要满足 4 个约束：**权重相同、dtype 相同、device 相同、输入相同**。
- `output_hidden_states=True` 让你能拿到逐层 hidden state，`enforce_eager=True` 让 vLLM 走「正常路径」，`eval()` + `no_grad()` 关掉随机性。
- 把参考输出**保存为文件**反复使用，是工程上最高效的做法。

下一节我们就来真正动手「逐层对齐」——用 PyTorch 的 forward hook 在两侧都收集中间张量，找出第一个超阈值的层。

## 配套代码

```bash
python code/02_reference/run_hf_reference.py    # \u62c5\u5fc3\u67e5\u4e0d\u5230\u6a21\u578b\uff1f\u53ef\u4ee5\u5148\u7528\u4e0a\u4e00\u7ae0\u7684 mlp_model \u8def\u5f84
```
