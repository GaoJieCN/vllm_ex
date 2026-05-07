"""与第 5 节《实战 —— 把 MLP 模型对到 HuggingFace 一致》Step 1 配套。

本脚本: 用纯 PyTorch / HuggingFace 构造一个最简 MLP 模型，并保存为 HF 标准
格式（config.json + model.safetensors），供后续 hf_layerwise.py 与
vllm_layerwise.py 复用同一份权重。

直接运行:
    python build_mlp_model.py

执行后会在当前目录生成:
    mlp_model/
        config.json
        model.safetensors
        tokenizer.json    ← 这里偷懒用了 gpt2 tokenizer，本章不依赖它
        ...
"""
import os

import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer,
    PretrainedConfig,
    PreTrainedModel,
)


class MLPConfig(PretrainedConfig):
    """MLP 的 HuggingFace 配置类。

    transformers 用 model_type 来匹配自动加载，但本章不会让 transformers 用
    AutoModel 加载这个模型，model_type 随便填一个已知的（比如 "llama"）即可。
    真正的类型识别在 vLLM 端通过 architectures 字段进行。
    """
    model_type = "llama"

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
    """HuggingFace 侧的 MLP 参考实现。

    结构: Embedding -> Linear -> ReLU -> Linear
    输出维度 = output_dim (10)，本质上不能做有意义的语言建模，
    但对于学习"接入 + 对精度"的流程已经足够。
    """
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


def build_and_save(save_dir: str, seed: int = 0) -> None:
    """构造 MLP 模型，固定随机种子初始化权重，保存到 save_dir。"""
    torch.manual_seed(seed)

    config = MLPConfig()
    # vLLM 一侧期望 architectures = ["MLPForCausalLM"]
    # 我们手动覆盖一下，确保保存出来的 config.json 也是这个值
    config.architectures = ["MLPForCausalLM"]

    model = MLPModel(config)
    model.config.architectures = ["MLPForCausalLM"]

    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)

    # 顺手存一个 tokenizer，方便用 AutoTokenizer 加载
    # 本章对精度并不依赖 tokenizer (我们直接传 input_ids 张量)
    try:
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        tokenizer.save_pretrained(save_dir)
    except Exception as e:
        print(f"[警告] 跳过 tokenizer 保存（可能没网络）: {e}")

    print(f"已保存 MLP 模型到: {save_dir}")
    print(f"  权重 dtype = {next(model.parameters()).dtype}")
    print(f"  参数量     = {sum(p.numel() for p in model.parameters())}")
    print()
    print(f"接下来:")
    print(f"  1. python hf_layerwise.py        # HuggingFace 侧 forward 并存中间张量")
    print(f"  2. python vllm_layerwise.py      # vLLM 侧 forward 并存中间张量 (需 GPU + 已装 vLLM)")
    print(f"  3. python compare_layerwise.py   # 比对两份输出，输出对齐报告")


if __name__ == "__main__":
    build_and_save(save_dir="./mlp_model", seed=0)
