"""与第 4 节《用 PyTorch forward hook 做逐层对齐》配套。

最小可运行的 forward hook 例子。读完本文件你应该能解释:
  - hook 函数的 signature 是 (module, inputs, output)
  - 注册返回的 handle 如何 .remove()
  - 为什么 hook 里要 .detach().clone()

直接运行:
    python code/03_hooks/basic_hook.py
"""
import torch
import torch.nn as nn


def demo_minimal_hook():
    """例 1: 给一个 nn.Linear 挂 hook，打印输入输出形状。"""
    print("=" * 60)
    print("例 1: 最小 forward hook")
    print("=" * 60)

    linear = nn.Linear(in_features=4, out_features=8)

    # hook 函数的 signature 必须是 (module, inputs, output)
    # inputs 是 tuple，对应 forward 的 *args；单输入也包成 (x,)
    def my_hook(module, inputs, output):
        print(f"  module class      : {module.__class__.__name__}")
        print(f"  inputs[0] shape   : {tuple(inputs[0].shape)}")
        print(f"  output    shape   : {tuple(output.shape)}")

    # register_forward_hook 返回一个 handle，未来用它来 remove
    handle = linear.register_forward_hook(my_hook)

    # 跑一次 forward，hook 会被自动调用
    _ = linear(torch.randn(2, 4))

    # 用完一定要 remove，不然下次 forward 会再次触发
    handle.remove()
    print("  hook 已移除")


def demo_capture_to_dict():
    """例 2: 用闭包把每层输出收集到一个字典，而不是只 print。"""
    print()
    print("=" * 60)
    print("例 2: 把中间张量收集到字典")
    print("=" * 60)

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(8, 16)
            self.act = nn.ReLU()
            self.fc2 = nn.Linear(16, 4)

        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))

    model = TinyModel().eval()
    captured: dict[str, torch.Tensor] = {}

    # 工厂函数: 给定层名生成对应的 hook
    def make_hook(name: str):
        def hook(module, inputs, output):
            # 关键: detach() 切断梯度，clone() 防止后续算子原地修改
            captured[name] = output.detach().clone()
        return hook

    handles = []
    for name, mod in model.named_modules():
        if name == "":                       # 跳过根模块自身
            continue
        handles.append(mod.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        _ = model(torch.randn(2, 8))

    for h in handles:
        h.remove()

    print(f"  收集到 {len(captured)} 个中间张量:")
    for name, t in captured.items():
        print(f"    {name:<10s} shape = {tuple(t.shape)}")


def demo_why_clone():
    """例 3: 演示为什么必须 clone() —— 否则被外层后续 in-place 操作覆盖。"""
    print()
    print("=" * 60)
    print("例 3: 为什么 hook 里必须 detach + clone")
    print("=" * 60)

    # 我们模拟一个常见场景: 第一层输出被记录下来，但调用方在 hook 跑完
    # 之后又对这个张量做了原地操作（比如下游一层做 in-place activation）
    class IdentityLayer(nn.Module):
        def forward(self, x):
            return x

    layer = IdentityLayer()
    not_cloned: dict = {}
    cloned: dict = {}

    def hook_no_clone(module, inputs, output):
        not_cloned["x"] = output             # 拿到的是同一个 tensor 引用

    def hook_clone(module, inputs, output):
        cloned["x"] = output.detach().clone()

    h1 = layer.register_forward_hook(hook_no_clone)
    h2 = layer.register_forward_hook(hook_clone)

    x = torch.tensor([-1.0, 2.0, -3.0])
    out = layer(x)

    print(f"  hook 触发后立即查看:")
    print(f"    not_cloned['x'] = {not_cloned['x'].tolist()}")
    print(f"    cloned['x']     = {cloned['x'].tolist()}")

    # 现在外层对这个张量做 in-place 操作（模拟下游网络层 / 优化）
    out.relu_()                              # 原地 ReLU，把负值改成 0

    print(f"  对 out 做 out.relu_() 之后再查看:")
    print(f"    not_cloned['x'] = {not_cloned['x'].tolist()}    ← 也跟着变了！(共享引用)")
    print(f"    cloned['x']     = {cloned['x'].tolist()}    ← 仍是原值 ✓")
    print()
    print("  结论: hook 里必须 .detach().clone()，否则你以为收到的是『中间状态』，")
    print("        实际上可能在你比对前已被后续算子修改。")

    h1.remove()
    h2.remove()


if __name__ == "__main__":
    demo_minimal_hook()
    demo_capture_to_dict()
    demo_why_clone()
