"""与第 5 节 Step 3a 配套。

本脚本: 用 HuggingFace 侧的纯 PyTorch MLP 跑一次 forward，对 embed_tokens /
fc1 / relu / fc2 这 4 个子模块挂 forward hook，把中间张量保存到 hf_outputs.pt。

直接运行（在 build_mlp_model.py 之后）:
    python hf_layerwise.py
"""
import os

import torch
from safetensors.torch import load_file

from build_mlp_model import MLPConfig, MLPModel


def collect_hf_outputs(model_dir: str, save_path: str) -> None:
    """加载 MLP 权重，跑 forward 并通过 hook 收集每层输出。"""

    if not os.path.isdir(model_dir):
        raise FileNotFoundError(
            f"找不到 {model_dir}，请先运行 python build_mlp_model.py"
        )

    # 1) 加载配置和权重
    config = MLPConfig.from_pretrained(model_dir)
    model = MLPModel(config).eval()                     # eval 模式关 dropout

    state_dict = load_file(os.path.join(model_dir, "model.safetensors"))
    model.load_state_dict(state_dict)
    print(f"[HF] 已从 {model_dir} 加载权重")

    # 2) 固定 input_ids: 手写出具体数字，避免 tokenizer 在两边不一致带来的混乱
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)

    # 3) 注册 forward hook 收集中间张量
    captured: dict[str, torch.Tensor] = {}

    def make_hook(name: str):
        def hook(module, inputs, output):
            # MLP 这个例子里所有子模块输出都是 Tensor
            captured[name] = output.detach().clone()
        return hook

    # 我们关心这 4 个模块的输出，名字与 MLPModel 里的属性对应
    targets = ["embed_tokens", "fc1", "relu", "fc2"]
    handles = []
    for name, mod in model.named_modules():
        if name in targets:
            handles.append(mod.register_forward_hook(make_hook(name)))

    # 4) 执行 forward
    with torch.no_grad():
        logits = model(input_ids)

    # 5) 清理 hook，避免残留
    for h in handles:
        h.remove()

    # 6) 保存
    payload = {
        "input_ids":     input_ids,
        "logits":        logits.detach().clone(),
        "intermediates": captured,
    }
    torch.save(payload, save_path)
    print(f"[HF] 已保存到 {save_path}")
    print(f"[HF] logits shape = {tuple(logits.shape)}")
    for name in targets:
        if name in captured:
            print(f"[HF]   {name:<14s}.output shape = {tuple(captured[name].shape)}")


if __name__ == "__main__":
    collect_hf_outputs("./mlp_model", "./hf_outputs.pt")
