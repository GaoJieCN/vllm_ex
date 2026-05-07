"""与第 5 节 Step 4 配套。

本脚本: 加载 hf_outputs.pt 和 vllm_outputs.pt，逐层比对中间张量，输出对齐
报告。如果发现差异，提示"第一个出问题的层"。

直接运行 (在 hf_layerwise.py 与 vllm_layerwise.py 都跑过之后):
    python compare_layerwise.py
"""
import torch


# 我们关心的层及其顺序（决定了"第一个出问题的层"是哪个）
LAYERS_IN_ORDER = ["embed_tokens", "fc1", "relu", "fc2"]


def compute_metrics(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    """计算两个张量的 max_abs_error 和 max_rel_error。"""
    a32 = a.float()
    b32 = b.float()
    diff = (a32 - b32).abs()
    max_abs = diff.max().item()
    max_rel = (diff / a32.abs().clamp(min=1e-8)).max().item()
    return max_abs, max_rel


def main(
    hf_path: str = "./hf_outputs.pt",
    vllm_path: str = "./vllm_outputs.pt",
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> None:
    hf = torch.load(hf_path, map_location="cpu")
    vl = torch.load(vllm_path, map_location="cpu")

    # 双保险: 输入 token 必须一致，否则比对没意义
    assert torch.equal(hf["input_ids"], vl["input_ids"]), \
        "两侧 input_ids 不一致，无法对精度！"

    print("=" * 70)
    print(f"对精度报告 (atol={atol:.0e}, rtol={rtol:.0e})")
    print("=" * 70)
    print(f"  {'层名':<14s} {'max_abs_err':>14s} {'max_rel_err':>14s} {'通过?':>10s}")
    print("  " + "-" * 56)

    failed_layers: list[str] = []
    for name in LAYERS_IN_ORDER:
        if name not in hf["intermediates"] or name not in vl["intermediates"]:
            print(f"  {name:<14s}  (该层在某一侧缺失，跳过)")
            continue

        a = hf["intermediates"][name]
        b = vl["intermediates"][name]

        if a.shape != b.shape:
            print(f"  {name:<14s}  形状不同: HF={tuple(a.shape)} vLLM={tuple(b.shape)}")
            failed_layers.append(name)
            continue

        max_abs, max_rel = compute_metrics(a, b)
        ok = torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol)
        flag = "✓" if ok else "✗"
        print(f"  {name:<14s} {max_abs:>14.4e} {max_rel:>14.4e} {flag:>10s}")
        if not ok:
            failed_layers.append(name)

    print("=" * 70)
    if not failed_layers:
        print("✅ 所有层都在阈值内对齐。可以认为 vLLM 实现与 HuggingFace 一致。")
    else:
        first = failed_layers[0]
        print(f"❌ 超出阈值的层: {failed_layers}")
        print(f"   第一个出问题的层是: {first}")
        print(f"   → bug 应该在 [{first}] 这一层 或 它之前的输入端。")
        print(f"   → 排查方向:")
        print(f"       1. 该层的权重是否正确加载（看 load_weights 名字映射）")
        print(f"       2. 该层的算子选择是否正确（如 bias、激活函数）")
        print(f"       3. dtype 是否一致")


if __name__ == "__main__":
    main()
