"""与第 2 节《数值精度的衡量指标》配套的示例脚本。

本文件实现了一个工程上常用的"误差指标工具函数"compute_error_metrics，并用
4 个具体的"被微小破坏"的张量，演示这些指标分别擅长抓出什么样的 bug。

直接运行:
    python code/01_metrics/error_metrics.py
"""
import torch
import torch.nn.functional as F


def compute_error_metrics(
    test: torch.Tensor,
    ref: torch.Tensor,
    eps: float = 1e-8,
) -> dict:
    """计算所有常用的数值差异指标，返回一个字典。

    Args:
        test: 待测张量（你写的实现的输出）
        ref:  参考张量（HuggingFace 等"金标"）
        eps:  防止除零的小量

    Returns:
        一个含多个指标的字典，可直接 print。
    """
    assert test.shape == ref.shape, f"形状不一致: {test.shape} vs {ref.shape}"

    # 用 fp32 计算指标，避免低精度下指标本身也不准
    test_f32 = test.detach().float()
    ref_f32 = ref.detach().float()

    diff = (test_f32 - ref_f32).abs()
    max_abs = diff.max().item()
    mean_abs = diff.mean().item()

    rel_err = diff / ref_f32.abs().clamp(min=eps)
    max_rel = rel_err.max().item()
    mean_rel = rel_err.mean().item()

    cos_sim = F.cosine_similarity(
        test_f32.flatten(), ref_f32.flatten(), dim=0
    ).item()

    return {
        "max_abs_error":  max_abs,
        "mean_abs_error": mean_abs,
        "max_rel_error":  max_rel,
        "mean_rel_error": mean_rel,
        "cosine_sim":     cos_sim,
    }


def print_metrics(name: str, metrics: dict) -> None:
    """漂亮地打印一行指标。"""
    print(
        f"  {name:<20s} "
        f"max_abs={metrics['max_abs_error']:.3e}  "
        f"mean_abs={metrics['mean_abs_error']:.3e}  "
        f"max_rel={metrics['max_rel_error']:.3e}  "
        f"cos={metrics['cosine_sim']:.6f}"
    )


def demo_perturbation_zoo():
    """4 种典型的"轻微破坏"，看指标分别能抓到什么。"""
    torch.manual_seed(0)
    a = torch.randn(1000)             # 参考值（reference）

    # 破坏 1: 加微小高斯噪声（模拟 dtype 引入的差异）
    b_noise = a + 1e-3 * torch.randn(1000)

    # 破坏 2: 整体缩放（模拟漏乘了 LayerNorm 的 weight）
    b_scale = a * 1.001

    # 破坏 3: 单点尖刺（模拟 mask 错了一位）
    b_spike = a.clone()
    b_spike[42] = a[42] + 5.0

    # 破坏 4: 整体偏移（模拟漏加了一个 bias）
    b_shift = a + 0.01

    print("=" * 90)
    print("各种『轻微破坏』在不同指标下的表现:")
    print("=" * 90)
    print_metrics("noise (+微噪声)",   compute_error_metrics(b_noise, a))
    print_metrics("scale (× 1.001)", compute_error_metrics(b_scale, a))
    print_metrics("spike (1 个尖刺)", compute_error_metrics(b_spike, a))
    print_metrics("shift (+0.01)",   compute_error_metrics(b_shift, a))
    print("=" * 90)
    print()
    print("观察:")
    print("  - spike 的 max_abs 远大于其他三个: max_abs 善于抓『个别位置错』")
    print("  - scale 的 cosine_sim = 1.000000:  cosine 对『整体缩放』完全不敏感")
    print("  - noise 的 mean_abs 与 cosine 几乎完美:  这是合理的 dtype 误差范畴")
    print("  - shift 的 cosine 也接近 1，但 mean_abs 稳定较大: 整体偏移漏加")


def demo_compare_with_allclose():
    """演示 compute_error_metrics 与 torch.allclose 的对应关系。"""
    print()
    print("=" * 90)
    print("compute_error_metrics 与 torch.allclose 的对应关系:")
    print("=" * 90)

    torch.manual_seed(1)
    ref = torch.randn(100)
    test = ref + 1e-4 * torch.randn(100)

    m = compute_error_metrics(test, ref)
    print_metrics("test vs ref", m)

    for atol in [1e-5, 1e-4, 1e-3]:
        ok = torch.allclose(test, ref, atol=atol, rtol=0)
        # 简单直觉: 如果 max_abs <= atol，allclose 应该 True
        print(f"  allclose(atol={atol:.0e}, rtol=0) -> {ok}    "
              f"(因为 max_abs={m['max_abs_error']:.3e} {'<=' if m['max_abs_error'] <= atol else '>'} {atol:.0e})")


if __name__ == "__main__":
    demo_perturbation_zoo()
    demo_compare_with_allclose()
