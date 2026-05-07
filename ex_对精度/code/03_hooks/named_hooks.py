"""与第 4 节配套。LayerwiseRecorder 工具类的实现 + 一个端到端 demo。

LayerwiseRecorder 把"挂 hook、收集张量、清理 hook"三件事封装成上下文管理器，
是后续在 vLLM 模型上做对齐的核心工具（vllm_layerwise.py 会复用它）。

直接运行:
    python code/03_hooks/named_hooks.py
"""
from __future__ import annotations

import re
from typing import Optional

import torch
import torch.nn as nn


class LayerwiseRecorder:
    """逐层张量记录器。

    给定任意 nn.Module 根节点，可以:
      - 按名字过滤需要记录哪些层（正则表达式）
      - 在 with 语句里使用，结束后自动取下所有 hook
      - 中间张量保存在 self.outputs[name] 里

    使用示例:
        with LayerwiseRecorder(model, include_pattern=r"layers\\.\\d+$") as rec:
            y = model(x)
        # rec.outputs 是 {"layers.0": tensor, "layers.1": tensor, ...}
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
        self._handles: list = []

    def _should_record(self, name: str) -> bool:
        """根据 include/exclude 正则判断这一层要不要记录。"""
        if self.include_pattern and not re.search(self.include_pattern, name):
            return False
        if self.exclude_pattern and re.search(self.exclude_pattern, name):
            return False
        return True

    def _make_hook(self, name: str):
        """给定层名构造对应的 hook 闭包。"""
        def hook(module, inputs, output):
            # 有的算子（比如 vLLM 的 RowParallelLinear）forward 返回 tuple
            # 我们只取第一项作为"主输出"
            if isinstance(output, tuple):
                output = output[0]
            if not isinstance(output, torch.Tensor):
                return                             # 跳过非张量输出
            # 必须 detach + clone，理由见 basic_hook.py 例 3
            self.outputs[name] = output.detach().clone().cpu()
        return hook

    def __enter__(self) -> "LayerwiseRecorder":
        for name, module in self.root.named_modules():
            if name == "":
                continue                           # 跳过根模块
            if not self._should_record(name):
                continue
            self._handles.append(
                module.register_forward_hook(self._make_hook(name))
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles.clear()


# -----------------------------------------------------------------------------
# 下面是一个完整的"逐层对齐"小例子: 故意制造一个 bug，再用 LayerwiseRecorder 抓出它
# -----------------------------------------------------------------------------


class _ToyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def demo_align_two_models():
    """例: ref 与 test 共享权重，但 test 的 fc1.bias 被人为乘了 1.05，要把它揪出来。"""
    print("=" * 70)
    print("Demo: 用 LayerwiseRecorder 抓出『第一个出问题的层』")
    print("=" * 70)

    torch.manual_seed(0)

    ref = _ToyMLP().eval()
    test = _ToyMLP().eval()

    # test 完全复制 ref 的权重
    test.load_state_dict(ref.state_dict())

    # 故意制造一个 bug: 在 test 上把 fc1.bias 乘 1.05
    with torch.no_grad():
        test.fc1.bias.mul_(1.05)

    # 同样的输入
    x = torch.randn(2, 8)

    with LayerwiseRecorder(ref, include_pattern=r"^(fc1|act|fc2)$") as rec_ref:
        with torch.no_grad():
            _ = ref(x)
    with LayerwiseRecorder(test, include_pattern=r"^(fc1|act|fc2)$") as rec_test:
        with torch.no_grad():
            _ = test(x)

    # 逐层比较
    print(f"  {'层名':<8s} {'max_abs_error':>16s} {'是否对齐 (atol=1e-5)':>22s}")
    print("  " + "-" * 50)
    first_bad = None
    for name in rec_ref.outputs:
        diff = (rec_ref.outputs[name] - rec_test.outputs[name]).abs().max().item()
        ok = diff < 1e-5
        flag = "✓" if ok else "✗"
        print(f"  {name:<8s} {diff:>16.4e} {flag:>22s}")
        if not ok and first_bad is None:
            first_bad = name

    print()
    if first_bad:
        print(f"  → 第一个出问题的层是: {first_bad}")
        print(f"    bug 应该在 {first_bad} 这一层（或它之前的输入端）")
    else:
        print(f"  → 所有层都在阈值内对齐 ✅")


if __name__ == "__main__":
    demo_align_two_models()
