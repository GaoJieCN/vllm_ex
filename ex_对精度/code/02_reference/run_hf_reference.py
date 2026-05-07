"""与第 3 节《搭建参考实现》配套的示例脚本。

本脚本演示"如何用 HuggingFace transformers 给一个真实的因果语言模型
（Causal Language Model）跑出参考输出，并把 logits 与每层 hidden states 保存
到磁盘"。

使用方式:
    MODEL_DIR=/path/to/Qwen2.5-0.5B python code/02_reference/run_hf_reference.py

如果你只想跑通流程而没有真实模型，本章实战更推荐用第 5 节里基于 MLP 的
端到端例子（code/04_alignment/）；这个文件作为"未来你接入真实大模型时"的
模板使用。
"""
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def setup_determinism(seed: int = 0) -> None:
    """设置随机种子与 cudnn 选项，让多次运行结果可复现。"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_reference_model(model_dir: str, device: str):
    """加载 HuggingFace 参考实现，统一用 fp32 跑。

    fp32 是"最干净的对齐基线":
      - 精度最高，几乎没有 dtype 引入的舍入误差
      - 与 vLLM 的 dtype="float32" 完全对齐
    """
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float32,
        trust_remote_code=False,
    ).to(device).eval()                          # eval 模式关掉 dropout
    return model


def fixed_input(tokenizer, device: str) -> dict:
    """构造一个固定的小输入，避免随机采样。

    注意: 在大模型对精度场景下，更稳的做法是手动写出 input_ids 张量
    （绕开两侧 tokenizer 可能的差异）。这里保留 tokenizer 路径主要是为了
    更直观地展示"从 prompt 到 token"的整条链路。
    """
    text = "Hello, world!"                       # 你可以换 prompt，但两侧要完全一致
    encoded = tokenizer(text, return_tensors="pt")
    return {k: v.to(device) for k, v in encoded.items()}


def run_reference(
    model_dir: str,
    save_path: str = "reference_outputs.pt",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> None:
    setup_determinism()

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = load_reference_model(model_dir, device=device)

    inputs = fixed_input(tokenizer, device=device)

    # output_hidden_states=True 让 transformers 把每个 Transformer block 的
    # 输出收集起来；len = num_layers + 1 (含 embedding 输出)
    with torch.no_grad():
        outputs = model(
            **inputs,
            output_hidden_states=True,
            return_dict=True,
        )

    # 保存到磁盘前必须 cpu()，否则跨机器加载会报错
    payload = {
        "input_ids":      inputs["input_ids"].cpu(),
        "attention_mask": inputs["attention_mask"].cpu(),
        "logits":         outputs.logits.cpu(),
        "hidden_states":  [h.cpu() for h in outputs.hidden_states],
    }
    torch.save(payload, save_path)

    print(f"已保存参考输出到: {save_path}")
    print(f"  input_ids  shape    = {tuple(payload['input_ids'].shape)}")
    print(f"  logits     shape    = {tuple(payload['logits'].shape)}")
    print(f"  hidden_states layers = {len(payload['hidden_states'])}  (= num_layers + 1)")
    print()
    print(f"用法: 这个 .pt 文件就是后续 vLLM 一侧反复对齐用的『金标』。")
    print(f"     建议把它和 input_ids 一起 commit 到 CI 里做精度回归测试。")


if __name__ == "__main__":
    model_dir = os.environ.get("MODEL_DIR")
    if model_dir is None or not os.path.isdir(model_dir):
        raise SystemExit(
            "请设置 MODEL_DIR 环境变量指向一个 HuggingFace 模型目录，"
            "例如:\n"
            "    MODEL_DIR=/path/to/Qwen2.5-0.5B python code/02_reference/run_hf_reference.py"
        )
    run_reference(model_dir, save_path="reference_outputs.pt")
