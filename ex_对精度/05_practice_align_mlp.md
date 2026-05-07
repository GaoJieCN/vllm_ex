# 第 5 节：实战 —— 把 MLP 模型对到 HuggingFace 一致

## 这一节要讲什么？

前面四节我们已经把对精度的「理论 + 工具」准备好了：

- 第 1 节：知道了什么是精度对齐、差异来源
- 第 2 节：知道了怎么衡量误差（绝对、相对、余弦）
- 第 3 节：能跑出 HuggingFace 的参考输出
- 第 4 节：能用 forward hook 抓中间张量

这一节我们要把所有零件**真的拼起来**，做一次完整的实战：

- **目标**：把「模型加载」一章接入 vLLM 的 `MLPForCausalLM`，和 HuggingFace 的 `MLPModel` 做完整的逐层对齐，确认两者数值一致。
- **技能**：你会**手把手**经历一次「先发现差异 → 定位 bug → 修 → 再跑 → 直到对齐」的全过程。

读完这一节，你就具备了**对接任何新模型时独立做对精度**的能力。

---

## 5.1 实战目标：让 vLLM 的 MLP 输出和 HuggingFace 完全一致

回顾一下「模型加载」第 5 章的 `MLPForCausalLM`：

```
\u8f93\u5165 token_ids
   │
   ▼
[Embedding (vocab_size=1024, dim=128)]
   │
   ▼
[Linear (128 \u2192 256)]   \u2190 fc1
   │
   ▼
[ReLU]
   │
   ▼
[Linear (256 \u2192 10)]    \u2190 fc2
   │
   ▼
\u8f93\u51fa logits
```

我们的对精度任务：

- HuggingFace 一侧用纯 `nn.Module` 实现的 `MLPModel`
- vLLM 一侧用 `VocabParallelEmbedding + RowParallelLinear` 实现的 `MLPForCausalLM`
- 给同样的 `input_ids`，两边 forward 一遍，逐层抓中间张量，**确认 max_abs_error < 1e-5**

---

## 5.2 实战流程图

```
\u2554\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2557
\u2551     Step 1\uff1a\u51c6\u5907\u540c\u4e00\u4efd\u6743\u91cd                                  \u2551
\u2551       build_mlp_model.py \u2192 \u751f\u6210 mlp_model/ \u76ee\u5f55              \u2551
\u2551       \u4e24\u8fb9\u90fd\u4ece\u8fd9\u4e2a\u8def\u5f84\u52a0\u8f7d                                    \u2551
\u255a\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u255d
                       \u2502
                       \u25bc
\u2554\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2557
\u2551     Step 2\uff1a\u51c6\u5907\u540c\u4e00\u4e2a input_ids                                \u2551
\u2551       \u624b\u52a8\u6307\u5b9a [[1, 2, 3, 4, 5, 6, 7, 8]]                       \u2551
\u2551       \u907f\u514d tokenizer \u5728\u4e24\u8fb9\u4e0d\u4e00\u81f4                              \u2551
\u255a\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u255d
                       \u2502
       \u250c\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2534\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2510
       \u25bc                       \u25bc
\u2554\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2557        \u2554\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2557
\u2551 Step 3a:  \u2551        \u2551 Step 3b:  \u2551
\u2551 HF \u4f9b\u8df3   \u2551        \u2551 vLLM \u4f9b\u8df3 \u2551
\u2551 hf_layer  \u2551        \u2551 vllm_lay  \u2551
\u2551 wise.py   \u2551        \u2551 erwise.py \u2551
\u2551 \u8f93\u51fa pt   \u2551        \u2551 \u8f93\u51fa pt   \u2551
\u255a\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u255d        \u255a\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u255d
       \u2502                       \u2502
       \u2514\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u252c\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2518
                       \u25bc
\u2554\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2557
\u2551     Step 4\uff1a\u6bd4\u5bf9\u4e24\u4efd pt \u6587\u4ef6                                  \u2551
\u2551       compare_layerwise.py \u2192 \u8f93\u51fa\u9010\u5c42\u8bef\u5dee\u8868                  \u2551
\u2551       \u627e\u5230\u7b2c\u4e00\u4e2a\u8d85\u9608\u503c\u7684\u5c42                                    \u2551
\u255a\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u255d
```

---

## 5.3 Step 1：构造 MLP 模型并保存为 HuggingFace 格式

回顾上一章 `build_mlp_model.py` 的核心：

```python
# code/04_alignment/build_mlp_model.py
import os
import torch
from transformers import PretrainedConfig, PreTrainedModel, AutoTokenizer
import torch.nn as nn


class MLPConfig(PretrainedConfig):
    """\u6a21\u578b\u914d\u7f6e\uff1a\u53ea\u542b\u51e0\u4e2a\u8d85\u53c2\u6570\u3002"""
    model_type = "llama"          # \u968f\u4fbf\u586b\u4e00\u4e2a\u5df2\u77e5\u7c7b\u578b\u5373\u53ef

    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 256,
        output_dim: int = 10,
        vocab_size: int = 1024,
        pad_token_id: int = -1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id


class MLPModel(PreTrainedModel):
    """HuggingFace \u4f9b\u7684 MLP \u53c2\u8003\u5b9e\u73b0\u3002"""
    config_class = MLPConfig

    def __init__(self, config: MLPConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.input_dim, padding_idx=config.pad_token_id
        )
        self.fc1 = nn.Linear(config.input_dim, config.hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(config.hidden_dim, config.output_dim)

    def forward(self, input_ids):
        x = self.embed_tokens(input_ids)
        x = self.fc1(x)
        x = self.relu(x)
        return self.fc2(x)


def build_and_save(save_dir: str, seed: int = 0):
    torch.manual_seed(seed)
    config = MLPConfig()
    model = MLPModel(config)

    # vLLM \u4e00\u4fa7\u671f\u5f85 architectures = ["MLPForCausalLM"]
    config.architectures = ["MLPForCausalLM"]
    model.config.architectures = ["MLPForCausalLM"]

    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)

    # tokenizer \u968f\u4fbf\u62fc\u4e00\u4e2a\uff08\u540e\u7eed\u5bf9\u7cbe\u5ea6\u4e0d\u4f9d\u8d56 tokenizer\uff09
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.save_pretrained(save_dir)

    print(f"\u5df2\u4fdd\u5b58 MLP \u6a21\u578b\u5230\uff1a{save_dir}")


if __name__ == "__main__":
    build_and_save("./mlp_model")
```

跑一下：

```bash
python code/04_alignment/build_mlp_model.py
```

执行后 `mlp_model/` 目录里会有：

```
mlp_model/
├── config.json
├── model.safetensors
├── tokenizer.json
├── tokenizer_config.json
└── ...
```

> **关键**：随机种子固定为 0，保证每次重跑生成的权重都一样。

---

## 5.4 Step 2 + 3a：HuggingFace 一侧跑 forward 并收集中间张量

```python
# code/04_alignment/hf_layerwise.py
import torch
from build_mlp_model import MLPConfig, MLPModel

def collect_hf_outputs(model_dir: str, save_path: str):
    # \u52a0\u8f7d\u4e0a\u4e00\u6b65\u4fdd\u5b58\u7684 MLP\uff08\u6ce8\u610f\uff1a\u4e3a\u4e86\u6f14\u793a\u7b80\u5355\uff0c\u8fd9\u91cc\u624b\u5de5\u52a0\u8f7d\u6743\u91cd\uff09
    config = MLPConfig.from_pretrained(model_dir)
    model = MLPModel(config).eval()

    # \u4ece safetensors \u91cc\u52a0\u8f7d\u6743\u91cd
    from safetensors.torch import load_file
    state_dict = load_file(f"{model_dir}/model.safetensors")
    model.load_state_dict(state_dict)

    # \u56fa\u5b9a\u8f93\u5165\uff1a\u624b\u52a8\u6307\u5b9a token_ids\uff0c\u907f\u514d\u4e0e tokenizer \u6709\u5173\u7684\u4e0d\u786e\u5b9a\u6027
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)

    # \u4e2d\u95f4\u5f20\u91cf\u6536\u96c6
    captured = {}
    def make_hook(name: str):
        def hook(module, inputs, output):
            # MLP \u4f9b\u8df3\u8f93\u51fa\u90fd\u662f\u5355\u4e2a tensor\uff0c\u4e0d\u9700\u8981\u62c6\u5305
            captured[name] = output.detach().clone()
        return hook

    # \u53ea\u8bb0\u5f55\u6211\u4eec\u5173\u5fc3\u7684\u51e0\u4e2a\u5b50\u6a21\u5757
    targets = ["embed_tokens", "fc1", "relu", "fc2"]
    handles = []
    for name, mod in model.named_modules():
        if name in targets:
            handles.append(mod.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        logits = model(input_ids)

    for h in handles:
        h.remove()

    payload = {
        "input_ids": input_ids,
        "logits": logits,
        "intermediates": captured,
    }
    torch.save(payload, save_path)
    print(f"[HF] \u5df2\u4fdd\u5b58\u4e2d\u95f4\u5f20\u91cf\u5230\uff1a{save_path}")
    print(f"[HF] logits shape = {tuple(logits.shape)}")
    for name in targets:
        if name in captured:
            print(f"[HF]   {name}.output = {tuple(captured[name].shape)}")


if __name__ == "__main__":
    collect_hf_outputs("./mlp_model", "./hf_outputs.pt")
```

跑一下：

```bash
python code/04_alignment/hf_layerwise.py
```

预期输出：

```
[HF] \u5df2\u4fdd\u5b58\u4e2d\u95f4\u5f20\u91cf\u5230\uff1a./hf_outputs.pt
[HF] logits shape = (1, 8, 10)
[HF]   embed_tokens.output = (1, 8, 128)
[HF]   fc1.output = (1, 8, 256)
[HF]   relu.output = (1, 8, 256)
[HF]   fc2.output = (1, 8, 10)
```

---

## 5.5 Step 3b：vLLM 一侧跑 forward 并收集中间张量

vLLM 一侧的脚本要做几件事：

1. 用 `LLM(...)` 加载同一个 `mlp_model` 目录
2. 钻进去拿到 PyTorch model（参考第 4 节 4.4）
3. 在它的子模块上挂 hook
4. 用 `llm.generate(prompt_token_ids=...)` 触发 forward
5. 保存中间张量

```python
# code/04_alignment/vllm_layerwise.py
import torch
from vllm import LLM, SamplingParams


def get_pytorch_model(llm: LLM):
    """\u4ece vLLM \u7684 LLM \u5bf9\u8c61\u4e2d\u62ff\u5230\u5e95\u5c42\u7684 PyTorch nn.Module\u3002

    \u8def\u5f84\u4f1a\u968f vLLM \u7248\u672c\u8c03\u6574\uff1b\u8fd9\u91cc\u7ed9\u4e00\u4e2a\u5728 v1 engine \u4e0a\u53ef\u8d70\u901a\u7684\u5199\u6cd5\u3002
    """
    engine = llm.llm_engine
    core = engine.engine_core
    executor = core.model_executor
    worker = executor.driver_worker
    runner = worker.model_runner
    return runner.model


def collect_vllm_outputs(model_dir: str, save_path: str):
    # enforce_eager=True \u6267\u884c\u8d70\u539f\u8def\uff08\u4e0d\u8d70 CUDA Graph\uff09\uff0c\u5bf9\u7cbe\u5ea6\u5b89\u5168
    # tensor_parallel_size=1 \u907f\u514d\u5206\u7247\u5f20\u91cf\u95ee\u9898
    # dtype=float32 \u4e0e HuggingFace \u4fa7\u5bf9\u9f50
    llm = LLM(
        model=model_dir,
        dtype="float32",
        enforce_eager=True,
        tensor_parallel_size=1,
    )

    pytorch_model = get_pytorch_model(llm)

    # \u770b\u4e00\u773c vLLM \u4fa7\u7684 module \u540d\u5b57\uff08\u8c03\u8bd5\u65f6\u6253\u5f00\uff09
    # for name, _ in pytorch_model.named_modules():
    #     print(name)

    # vLLM \u5916\u58f3\u7c7b\u662f MLPForCausalLM\uff0c\u5b83\u6709 self.model = MLPModel(...)\u3002
    # \u6240\u4ee5\u5b50\u6a21\u5757\u540d\u4f1a\u591a\u4e00\u5c42 "model." \u524d\u7f00
    targets = {
        "model.embed_tokens": "embed_tokens",
        "model.fc1":          "fc1",
        "model.act":          "relu",        # \u6ce8\u610f\uff1a\u6211\u4eec\u5728 vLLM \u7aef\u53eb act\uff0c\u8981\u6620\u5c04\u6210 HF \u7684 relu
        "model.fc2":          "fc2",
    }

    captured = {}

    def make_hook(canonical_name: str):
        def hook(module, inputs, output):
            # vLLM \u7684 RowParallelLinear forward \u8fd4\u56de tuple (output, bias)
            # \u6240\u4ee5\u8981\u62c6\u4e00\u62c6
            if isinstance(output, tuple):
                output = output[0]
            captured[canonical_name] = output.detach().clone().cpu()
        return hook

    handles = []
    for name, mod in pytorch_model.named_modules():
        if name in targets:
            handles.append(mod.register_forward_hook(make_hook(targets[name])))

    # \u624b\u52a8\u6307\u5b9a token_ids\uff0c\u4e0e HF \u4fa7\u4e00\u81f4
    sampling = SamplingParams(max_tokens=1, temperature=0.0)
    out = llm.generate(prompt_token_ids=[[1, 2, 3, 4, 5, 6, 7, 8]], sampling_params=sampling)

    for h in handles:
        h.remove()

    payload = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long),
        "intermediates": captured,
    }
    torch.save(payload, save_path)
    print(f"[vLLM] \u5df2\u4fdd\u5b58\u4e2d\u95f4\u5f20\u91cf\u5230\uff1a{save_path}")
    for name, t in captured.items():
        print(f"[vLLM]   {name}.output = {tuple(t.shape)}")


if __name__ == "__main__":
    collect_vllm_outputs("./mlp_model", "./vllm_outputs.pt")
```

> **要点详解**：
>
> 1. **`dtype="float32"` + `enforce_eager=True` + `tensor_parallel_size=1`** —— 这三个参数是「对精度套餐」，目的是关掉所有可能引入差异的优化路径。
> 2. **`SamplingParams(max_tokens=1, temperature=0.0)`** —— 只生成 1 个 token、温度 0（贪心采样），这样 forward 只跑一次、采样不引入随机性。
> 3. **「映射名字」**：HF 一侧的层叫 `relu`，vLLM 一侧叫 `act`（在 `mlp.py` 里我们用 `nn.ReLU()` 但变量名是 `self.act`）。比对的时候要靠人去映射。

---

## 5.6 Step 4：比对两份输出

```python
# code/04_alignment/compare_layerwise.py
import torch


def main(hf_path: str, vllm_path: str, atol: float = 1e-5, rtol: float = 1e-5):
    hf = torch.load(hf_path, map_location="cpu")
    vl = torch.load(vllm_path, map_location="cpu")

    # \u9a8c\u8bc1\u8f93\u5165\u662f\u5426\u4e00\u81f4\uff08\u53cc\u8fb9\u4fdd\u9669\uff09
    assert torch.equal(hf["input_ids"], vl["input_ids"]), \
        "\u4e24\u4fa7 input_ids \u4e0d\u4e00\u81f4\uff0c\u65e0\u6cd5\u5bf9\u7cbe\u5ea6\uff01"

    print("=" * 60)
    print(f"{'\u5c42\u540d':<20s} {'max_abs_err':>14s} {'max_rel_err':>14s} {'\u662f\u5426\u5bf9\u9f50':>10s}")
    print("=" * 60)

    failed_layers = []
    for name in ["embed_tokens", "fc1", "relu", "fc2"]:
        if name not in hf["intermediates"] or name not in vl["intermediates"]:
            print(f"{name:<20s} \u7f3a\u5931\uff0c\u8df3\u8fc7")
            continue

        a = hf["intermediates"][name].float()
        b = vl["intermediates"][name].float()

        if a.shape != b.shape:
            print(f"{name:<20s} \u5f62\u72b6\u4e0d\u540c\uff1aHF={tuple(a.shape)} vLLM={tuple(b.shape)}")
            failed_layers.append(name)
            continue

        diff = (a - b).abs()
        max_abs = diff.max().item()
        max_rel = (diff / a.abs().clamp(min=1e-8)).max().item()
        ok = torch.allclose(a, b, atol=atol, rtol=rtol)
        flag = "\u2713" if ok else "\u2717"
        print(f"{name:<20s} {max_abs:>14.4e} {max_rel:>14.4e} {flag:>10s}")
        if not ok:
            failed_layers.append(name)

    print("=" * 60)
    if not failed_layers:
        print("\u2705 \u6240\u6709\u5c42\u90fd\u5728\u9608\u503c\u5185\u5bf9\u9f50\u3002")
    else:
        print(f"\u274c \u8d85\u9608\u503c\u7684\u5c42\uff1a{failed_layers}")
        print(f"   \u7b2c\u4e00\u4e2a\u51fa\u95ee\u9898\u7684\u5c42\u662f\uff1a{failed_layers[0]}\uff08bug \u5e94\u8be5\u5728\u8fd9\u4e00\u5c42\u6216\u5176\u4e0a\u6e38\uff09")


if __name__ == "__main__":
    main("./hf_outputs.pt", "./vllm_outputs.pt", atol=1e-5, rtol=1e-5)
```

跑一下：

```bash
python code/04_alignment/compare_layerwise.py
```

如果一切顺利，你会看到：

```
============================================================
\u5c42\u540d                     max_abs_err    max_rel_err   \u662f\u5426\u5bf9\u9f50
============================================================
embed_tokens             0.0000e+00     0.0000e+00          \u2713
fc1                      0.0000e+00     0.0000e+00          \u2713
relu                     0.0000e+00     0.0000e+00          \u2713
fc2                      0.0000e+00     0.0000e+00          \u2713
============================================================
\u2705 \u6240\u6709\u5c42\u90fd\u5728\u9608\u503c\u5185\u5bf9\u9f50\u3002
```

> 在我们这个 MLP 例子里，因为算子都是最朴素的 fp32 矩阵乘，**两边数学上完全等价**，所以差异确实是 0。
>
> 真实场景下（比如对齐 Qwen3）你会看到 1e-6 ~ 1e-3 不等的差异，这是正常的——只要能通过你设的阈值就行。

---

## 5.7 实战中你**真的会**遇到的几个 bug，以及对精度怎么发现它们

下面我们模拟几个常见 bug，让你看看「逐层对齐」是怎么发现它们的。

### Bug 1：权重映射错位（最常见）

假设你在 `MLPForCausalLM.load_weights` 里写错了一行：

```python
# \u9519\u8bef\u5b9e\u73b0\uff1a\u628a fc1 \u548c fc2 \u7684\u6743\u91cd\u88ab\u4e92\u6362\u4e86
for name, loaded_weight in weights:
    if name == "fc1.weight":
        target_name = "model.fc2.weight"      # \u26a0\ufe0f \u5e94\u8be5\u662f model.fc1.weight
    elif name == "fc2.weight":
        target_name = "model.fc1.weight"      # \u26a0\ufe0f
    else:
        target_name = "model." + name
    ...
```

跑对精度，输出会是：

```
embed_tokens             0.0000e+00     0.0000e+00          \u2713
fc1                      3.4567e+00     5.1234e+02          \u2717   \u2190 \u4ece\u8fd9\u91cc\u5f00\u59cb\u574f
relu                     3.4567e+00     5.1234e+02          \u2717
fc2                      9.8765e+00     1.2345e+03          \u2717
```

**结论**：第一个出问题的层是 `fc1`，所以 bug 发生在 `fc1` 的输入端到输出端之间——也就是 `fc1` 的权重或者 `embed_tokens → fc1` 的映射。

### Bug 2：Bias 漏掉了

```python
# vLLM \u4fa7 mlp.py \u91cc\u9519\u8bef\u5730\u5199\u6210\u4e86 bias=False
self.fc1 = RowParallelLinear(cfg.input_dim, cfg.hidden_dim, bias=False)   # \u26a0\ufe0f
```

对精度结果：

```
embed_tokens             0.0000e+00     0.0000e+00          \u2713
fc1                      4.5678e-01     1.2345e+02          \u2717
relu                     4.5678e-01     1.2345e+02          \u2717
fc2                      1.2345e+00     6.7890e+02          \u2717
```

观察：`fc1` 的 max_abs_err 量级在 ~1e-1（和 bias 的典型大小一致）。**症状**：和 bug 1 看起来类似，区别在于 max_abs 的量级和具体的张量元素分布。

排查方法：直接打印 `vllm_outputs["intermediates"]["fc1"][0,0]` 和 `hf_outputs["intermediates"]["fc1"][0,0]`，看差值是不是某个常数（一个 bias 行）。

### Bug 3：dtype 不一致

```python
# vLLM \u4fa7\u4e0d\u5c0f\u5fc3\u7528\u4e86 bf16
llm = LLM(model=model_dir, dtype="bfloat16", enforce_eager=True, ...)
```

对精度结果：

```
embed_tokens             0.0000e+00     0.0000e+00          \u2713
fc1                      1.5625e-02     2.4123e-04          \u2717   \u2190 \u4ee5\u4e3a\u662f bug\uff0c\u5176\u5b9e\u4e0d\u662f
relu                     1.5625e-02     2.4123e-04          \u2717
fc2                      8.7891e-03     1.2345e-04          \u2717
```

关键观察：误差量级在 **1e-2**，和 bf16 的固有精度一致（参考第 2 节 2.7 节的阈值表）。

**排查诀窍**：如果误差正好落在「bf16 的合理量级」，先查 dtype。

### Bug 4：模型权重对应不上 vLLM 算子的「形状期望」

如果 `RowParallelLinear` 期望权重形状是 `[out_features, in_features]`，但你加载的是 `[in_features, out_features]`（转置了）——这种 bug 一般在加载阶段就会报错（shape mismatch），但有时也会通过却给出错误结果。

对精度症状：第一层之后所有层全错，max_abs 极大。

---

## 5.8 实操练习：自己制造一个 bug 然后用对精度发现它

> 本章的「**练习**」要求：动手在 `vllm/model_executor/models/mlp.py` 里**故意引入一个 bug**，然后用上面的脚本把它定位出来。

### 练习步骤

1. 跑通「正常版」流程（5.3 ~ 5.6），确保所有层都对齐。
2. 选下面任意一个 bug 改到 `mlp.py`：
   - **bug A**：把 `self.fc1 = RowParallelLinear(..., bias=True)` 改成 `bias=False`
   - **bug B**：在 `MLPModel.forward` 里把 `x = self.act(x)` 改成 `x = -self.act(x)`
   - **bug C**：在 `load_weights` 里把 `target_name = "model." + name` 改成 `target_name = name`（漏加前缀，导致权重根本没加载）
3. 重跑 `vllm_layerwise.py` + `compare_layerwise.py`
4. **写一段简短的诊断**：
   - 第一个出问题的层是什么？
   - max_abs_err 大概是多少量级？
   - 你能从「症状」推断出是哪种 bug 吗？

### 进阶练习（选做）

- 把 dtype 改成 bf16，把阈值 atol 从 1e-5 放宽到 1e-2，看看是否能通过。
- 把 `enforce_eager=True` 改成 `False`（启用 CUDA Graph），看看是否能通过。如果不能，说明 CUDA Graph 路径会引入额外差异。

---

## 5.9 实战中的几个工程小技巧

### 技巧 1：先比 logits，再逐层

整个对精度脚本第一次跑完，**最先看的不是逐层报告，而是 logits 的 max_abs**：

- 如果 logits 的 max_abs 已经在阈值以内，**直接通过**，不用看逐层（虽然个别层可能数值上略偏，但综合下来没问题）。
- 如果 logits 完全错（max_abs > 1），**直接看逐层**，定位到第一个出问题的层。

### 技巧 2：把对精度脚本放进 CI

把 `mlp_model/` 目录、`reference_outputs.pt` 一起 commit 进仓库（注意大小，必要时用 LFS）。在 CI 上加一个 step：

```bash
python code/04_alignment/vllm_layerwise.py && python code/04_alignment/compare_layerwise.py
```

这样**任何一次代码改动如果引入了精度回归（regression）**，都会在 CI 里被发现。

### 技巧 3：对齐脚本的 prompt 不要太长

prompt 长 → forward 慢 → 调试一次要等很久。**对精度阶段**用 4 ~ 16 个 token 就够了，能跑通逻辑就行。等对齐之后再用长 prompt 做 sanity check。

### 技巧 4：单卡先对齐，再上 TP

TP 引入的「分片张量 + all-reduce 顺序」会让对精度复杂得多。**永远先单卡（tensor_parallel_size=1）跑通**，再做多卡。

---

## 5.10 本节小结

- 完整的对精度流程：**统一权重 → 统一输入 → 两侧分别跑并 hook → 比对**。
- 实战中第一个出问题的层往往就是 bug 所在层，逐层对齐是最高效的定位方式。
- 不同类型的 bug 在「症状」上有特征：dtype 问题误差量级在 1e-2、bias 漏掉是常数级偏差、权重错位会让所有后续层全错。
- **`enforce_eager=True` + `dtype=float32` + `tensor_parallel_size=1`** 是单卡对精度的最稳套餐。
- 对精度可以放进 CI 做精度回归测试。

下一节是本章的最后一节：总结所有要点 + 一份「常见错误 + 调试 checklist」 + QA 题。

## 配套代码

```bash
# \u4f9d\u6b21\u8fd0\u884c\uff08\u5fc5\u987b\u6309\u987a\u5e8f\uff01\uff09
python code/04_alignment/build_mlp_model.py
python code/04_alignment/hf_layerwise.py
python code/04_alignment/vllm_layerwise.py
python code/04_alignment/compare_layerwise.py
```
