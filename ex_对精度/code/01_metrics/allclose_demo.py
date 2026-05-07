"""与第 2 节《数值精度的衡量指标》配套的示例脚本。

本文件用一系列最小可运行的例子，把 torch.allclose 的判定式
    |a - b| <= atol + rtol * |b|
讲清楚，并把 fp32 / fp16 / bf16 几个 dtype 下的「典型误差量级」直观呈现出来。

直接运行：
    python code/01_metrics/allclose_demo.py
"""
import torch


def demo_allclose_basic():
    """演示 1：allclose 默认参数下的判定行为。"""
    print("=" * 60)
    print("演示 1: torch.allclose 的判定式 |a - b| <= atol + rtol * |b|")
    print("=" * 60)

    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([1.0, 2.0, 3.001])    # 第三个元素差 1e-3

    # 情况 1: 用一个偏严的绝对阈值
    case1 = torch.allclose(a, b, atol=1e-4, rtol=0.0)
    # 阈值 = 1e-4 + 0 * |b| = 1e-4。差 1e-3 > 1e-4 → False
    print(f"  atol=1e-4, rtol=0    -> {case1}     (差 1e-3 > 阈值 1e-4)")

    # 情况 2: 用一个偏松的绝对阈值
    case2 = torch.allclose(a, b, atol=1e-3, rtol=0.0)
    # 阈值 = 1e-3。差 1e-3 == 1e-3 → True
    print(f"  atol=1e-3, rtol=0    -> {case2}     (差 1e-3 = 阈值 1e-3)")

    # 情况 3: 用相对阈值代替绝对阈值
    case3 = torch.allclose(a, b, atol=0.0, rtol=1e-3)
    # 阈值 = 0 + 1e-3 * |b|。第三个元素 b=3.001, 阈值 = 3.001e-3。差 1e-3 < 3.001e-3 → True
    print(f"  atol=0,    rtol=1e-3 -> {case3}     (差 1e-3 < 阈值 ≈ 3e-3)")


def demo_allclose_default_pitfall():
    """演示 2: 默认参数 atol=1e-8, rtol=1e-5 是为 fp64 设计的，对 fp32/bf16 太严。"""
    print()
    print("=" * 60)
    print("演示 2: 默认 atol=1e-8 在 fp32 下经常不通过")
    print("=" * 60)

    torch.manual_seed(0)
    x = torch.randn(64, 64, dtype=torch.float32)
    y1 = x @ x.T
    # 数学等价但加法顺序略有不同（fp32 加法不满足结合律）
    y2 = (x[:, :32] @ x.T[:32, :]) + (x[:, 32:] @ x.T[32:, :])

    diff_max = (y1 - y2).abs().max().item()
    print(f"  fp32 矩阵乘两种写法 max_abs_error = {diff_max:.3e}")
    print(f"  默认 allclose(atol=1e-8, rtol=1e-5)? -> {torch.allclose(y1, y2)}")
    # 真实工程里，规模越大的矩阵乘 max_abs 越大，atol 要随之放宽。
    # 这里用 1e-4 是 64×64 矩阵下的合适阈值；更大的矩阵可能要用 1e-3 ~ 1e-2
    print(f"  推荐 allclose(atol=1e-4, rtol=1e-4)?     -> {torch.allclose(y1, y2, atol=1e-4, rtol=1e-4)}")


def demo_dtype_precision_floor():
    """演示 3: fp16 / bf16 的"精度下限"——同一份计算在不同精度下的差异。"""
    print()
    print("=" * 60)
    print("演示 3: 不同 dtype 的精度下限")
    print("=" * 60)

    torch.manual_seed(0)
    a_fp32 = torch.randn(512, 512, dtype=torch.float32)
    b_fp32 = torch.randn(512, 512, dtype=torch.float32)
    y_fp32 = a_fp32 @ b_fp32                                            # fp32 真值

    # 把数据转成 fp16/bf16 再算，结果再转回 fp32 比较
    y_fp16 = (a_fp32.half() @ b_fp32.half()).float()
    y_bf16 = (a_fp32.bfloat16() @ b_fp32.bfloat16()).float()

    err_fp16 = (y_fp16 - y_fp32).abs().max().item()
    err_bf16 = (y_bf16 - y_fp32).abs().max().item()

    print(f"  fp16 vs fp32 max_abs_error = {err_fp16:.3e}    (典型范围 1e-3 ~ 1e-2)")
    print(f"  bf16 vs fp32 max_abs_error = {err_bf16:.3e}    (典型范围 1e-2 ~ 1e-1)")
    print()
    print(f"  这就是为什么对精度时:")
    print(f"    - fp32 vs fp32: atol 取 1e-5 量级")
    print(f"    - bf16 vs bf16 / bf16 vs fp32: atol 取 1e-2 量级")


if __name__ == "__main__":
    demo_allclose_basic()
    demo_allclose_default_pitfall()
    demo_dtype_precision_floor()
