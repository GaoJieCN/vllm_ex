# 第 8 章：在 vLLM 中添加你自己的 Triton 算子

> **本章干什么**：这是整个教程的"毕业设计"。我们前 7 章学的所有概念—— Triton 编程模型、在线 softmax、PagedAttention、CustomOp 注册——都会在这一章合到一起。本章我们将**完整地、从 0 到 1**实现一个新的 Triton 算子并把它集成到 vLLM 里替换原有实现。
>
> **本章选用的示例算子**：`silu_and_mul`。这个算子的功能是：输入张量 `x` 形状为 `(..., 2 * D)`，把最后一维切成两半 `[a, b]`，输出 `silu(a) * b`，其中 \(\mathrm{silu}(x) = \frac{x}{1 + e^{-x}}\)。这是 LLaMA、Qwen、Mistral 等绝大多数现代大语言模型 MLP 层的激活函数（也叫 SwiGLU 的"激活+乘"部分），**每次 forward 都会调上几十次**，性能非常关键。
>
> **为什么挑它**：
>
> 1. 它是一个真正在 vLLM 里被使用的算子（不是教学玩具）。
> 2. 算法简单，没有 reduction，单 token 之间完全独立 → 适合刚入门的本科生练手。
> 3. **fusion 收益巨大**：如果用 PyTorch 写需要 4 个独立 kernel（split, sigmoid, multiply 两次），用 Triton 写只需 1 个。
> 4. 它已经被 vLLM 自带的 CUDA 实现覆盖了，你写的 Triton 版可以**直接和官方 CUDA 版做基准对比**，验证正确性和性能。
>
> 本章节内容：
>
> - 8.1：`silu_and_mul` 的数学定义和 PyTorch 参考实现。
> - 8.2：写 Triton kernel：`silu_and_mul_kernel`。
> - 8.3：写 Python launch wrapper。
> - 8.4：注册成 vLLM `CustomOp`，让模型自动用上。
> - 8.5：单元测试（对拍 PyTorch + 对拍 vLLM 自带的 CUDA 实现）。
> - 8.6：性能 benchmark。
> - 8.7：常见踩坑 + 调试技巧。
> - 8.8：扩展到其他算子的通用步骤。

---

## 8.1 算法定义

### 数学公式

输入张量 \(x \in \mathbb{R}^{M \times 2D}\)，将最后一维劈成两段相等长度的子张量：

\[
x = [a \;|\; b], \quad a, b \in \mathbb{R}^{M \times D}
\]

输出：

\[
y_{ij} = \mathrm{silu}(a_{ij}) \cdot b_{ij} = \frac{a_{ij}}{1 + e^{-a_{ij}}} \cdot b_{ij}
\]

### PyTorch 参考实现

```python
import torch
import torch.nn.functional as F

def silu_and_mul_torch(x: torch.Tensor) -> torch.Tensor:
    """
    Args:
        x: shape (M, 2*D)
    Returns:
        y: shape (M, D), y = silu(x[:, :D]) * x[:, D:]
    """
    d = x.shape[-1] // 2
    a = x[..., :d]
    b = x[..., d:]
    return F.silu(a) * b
```

这个实现的问题是：PyTorch 会**为每个中间结果都开辟一段显存**。具体说有这些临时张量：

1. `a = x[..., :d]` （一个 view，没开辟新内存，但下面的操作会）
2. `b = x[..., d:]`（同上）
3. `F.silu(a)` 会先算 sigmoid 再乘，至少一个中间张量
4. `silu_a * b` 又一个最终张量

而**这些 token 之间的计算是完全独立的**，根本不需要把中间结果写回 HBM。Triton 一个 kernel 就能搞定。

### vLLM 已有的 CUDA C++ 实现是怎么写的

我们看 vLLM 的官方实现（位于 `csrc/activation_kernels.cu`）的 Python 接口：

```python
from vllm import _custom_ops as ops
out = torch.empty(M, D, dtype=x.dtype, device=x.device)
ops.silu_and_mul(out, x)
```

这个函数对应一个手写的 CUDA kernel，每个 thread 处理一个输出元素。我们的目标是用 Triton 写一个**性能不输 CUDA 版**的版本。

---

## 8.2 写 Triton kernel

回忆第 2 章的"5 步走"思路：

1. 决定 grid 怎么切。
2. 决定每个 program 处理哪一段数据。
3. 用 `tl.arange + 起点` 算 offsets。
4. 用 `mask` 处理边界。
5. load → compute → store。

### 8.2.1 决定 grid

输入是 `(M, 2D)`，输出是 `(M, D)`。最自然的切法：

- **每个 program 处理一行的一个块**。
- grid 第一维 `M`（每行一个 program 组）。
- grid 第二维 `ceil(D / BLOCK_SIZE)`（在列方向上分块）。

```
Grid (M=4, D=8, BLOCK_SIZE=4)：

         列块0   列块1
       ┌─────┬─────┐
 行0  │ p00 │ p01 │
       ├─────┼─────┤
 行1  │ p10 │ p11 │
       ├─────┼─────┤
 行2  │ p20 │ p21 │
       ├─────┼─────┤
 行3  │ p30 │ p31 │
       └─────┴─────┘

每个 pij 加载一段 a 和一段 b，算 silu(a)*b 写到 output。
```

实际上还可以做得更简洁——直接一维 grid，program 编号既编码"行"也编码"列块"。但二维 grid 更清晰，我们采用二维。

### 8.2.2 完整 kernel 代码

新建文件 `vllm/model_executor/layers/triton_kernels/silu_and_mul.py`（你也可以放别的位置，但放这里跟 vLLM 风格一致）：

```python
# SPDX-License-Identifier: Apache-2.0
"""Triton implementation of silu_and_mul for vLLM."""

import torch
import triton
import triton.language as tl


@triton.jit
def silu_and_mul_kernel(
    out_ptr,           # *out_dtype, shape (M, D)
    x_ptr,             # *in_dtype,  shape (M, 2D)
    stride_out_m,      # row stride for out
    stride_x_m,        # row stride for x
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute y = silu(x[:, :D]) * x[:, D:] in a single fused kernel.

    Grid: (M, ceil(D / BLOCK_SIZE))
    """
    # --- Step 1: figure out which row & column-block this program handles
    row_idx = tl.program_id(axis=0).to(tl.int64)
    col_block = tl.program_id(axis=1)

    # --- Step 2: compute column offsets for this block
    col_offsets = col_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col_mask = col_offsets < D

    # --- Step 3: compute pointer arithmetic
    # row pointers
    x_row = x_ptr + row_idx * stride_x_m
    out_row = out_ptr + row_idx * stride_out_m

    # a is x[:, 0:D], b is x[:, D:2D]
    a_ptrs = x_row + col_offsets
    b_ptrs = x_row + D + col_offsets
    out_ptrs = out_row + col_offsets

    # --- Step 4: load
    a = tl.load(a_ptrs, mask=col_mask, other=0.0)
    b = tl.load(b_ptrs, mask=col_mask, other=0.0)

    # --- Step 5: compute in fp32 for numerical stability, then cast back
    a_f32 = a.to(tl.float32)
    b_f32 = b.to(tl.float32)

    # silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
    silu_a = a_f32 * (1.0 / (1.0 + tl.exp(-a_f32)))
    out_f32 = silu_a * b_f32

    out = out_f32.to(out_ptrs.dtype.element_ty)

    # --- Step 6: store
    tl.store(out_ptrs, out, mask=col_mask)
```

#### 逐行讲解

**第 21–22 行**：拿到当前 program 的二维坐标。`.to(tl.int64)` 防止后面 `row_idx * stride_x_m` 在大张量时溢出 int32（vLLM 里一个 batch 几万 token 是常事）。

**第 25–26 行**：标准的 `block_start + arange + mask` 套路，第 3 章学过。

**第 30–35 行**：行指针 + 列偏移。注意 `b_ptrs = x_row + D + col_offsets` —— `+ D` 把指针跳过前一半，定位到 b 这一段。**这正是"split"操作的本质**——根本不需要真的拆开张量，只需要在指针运算时偏移就行。

**第 38–39 行**：用同一个 mask `col_mask` load 两个张量，越界位置填 0（反正 mask 出去了，填啥都行，但 `other=0.0` 是最稳妥的选择）。

**第 41–43 行**：**永远在 fp32 里做激活函数**。fp16/bf16 的 sigmoid 在 |x| 较大时容易误差累积或溢出。回忆第 5 章思考题 1：累加器一定要 fp32。

**第 47 行**：`out_ptrs.dtype.element_ty` 是个 Triton 编译期表达式，等价于"out 张量的元素类型"。这样写 kernel 就能自动支持 fp16/bf16/fp32 输入。

**第 49 行**：用同一个 mask store。

> **思考**：这个 kernel 没用 `tl.dot`、没用 reduction、没有循环 —— 它是个**纯 elementwise + 简单内存访问模式**的 kernel。但即便这么简单，**Triton 仍然能比 PyTorch 快几倍**，因为它消除了 split / sigmoid / mul 这些独立 kernel 之间的 HBM 来回搬运。

### 8.2.3 调优：autotune

第 5 章学过 `triton.autotune`。我们给这个 kernel 加上 autotune：

```python
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 64},   num_warps=2),
        triton.Config({"BLOCK_SIZE": 128},  num_warps=4),
        triton.Config({"BLOCK_SIZE": 256},  num_warps=4),
        triton.Config({"BLOCK_SIZE": 512},  num_warps=8),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=8),
    ],
    key=["D"],     # 不同 D 触发不同 autotune
)
@triton.jit
def silu_and_mul_kernel(...):
    ...
```

`key=["D"]` 表示：autotune 的查表 key 只看 D（不看 M）。这是因为：

- D 在一次推理过程中是**固定的**（取决于模型，比如 LLaMA-3 8B 的 D = 14336）。
- M 是变化的（取决于 batch size 和 prompt 长度），每次都换 M autotune 会反复触发，反而慢。

---

## 8.3 写 Python launch wrapper

kernel 写好后，需要一个 Python 函数包装它，做几件事：

1. 检查输入合法性（shape、dtype、device）。
2. 把多维输入 reshape 成 2D。
3. 算 grid。
4. 启动 kernel。
5. reshape 回原始形状。

```python
def silu_and_mul_triton(x: torch.Tensor) -> torch.Tensor:
    """Compute y = silu(x[..., :D]) * x[..., D:] using a fused Triton kernel.

    Args:
        x: tensor of shape (..., 2*D).  Last dim must be even.

    Returns:
        Tensor of shape (..., D), same dtype/device as x.
    """
    assert x.is_cuda, "silu_and_mul_triton requires CUDA tensor"
    assert x.shape[-1] % 2 == 0, (
        f"Last dim must be even, got {x.shape[-1]}"
    )

    orig_shape = x.shape
    D = x.shape[-1] // 2

    # Flatten leading dims into a single M dim
    x_2d = x.reshape(-1, 2 * D).contiguous()
    M = x_2d.shape[0]

    out = torch.empty((M, D), dtype=x.dtype, device=x.device)

    # 2D grid: (rows, column-blocks)
    # When using autotune, BLOCK_SIZE is chosen by autotuner, so we use a
    # lambda that reads the chosen BLOCK_SIZE from META.
    grid = lambda META: (M, triton.cdiv(D, META["BLOCK_SIZE"]))

    silu_and_mul_kernel[grid](
        out,
        x_2d,
        out.stride(0),
        x_2d.stride(0),
        D=D,
    )

    return out.reshape(*orig_shape[:-1], D)
```

#### 几个细节

1. **`x_2d = x.reshape(-1, 2 * D).contiguous()`** ——保险起见，强制 contiguous。如果上游传过来的 x 已经 contiguous，这行 `.contiguous()` 是个 no-op；如果不是，复制一次但保证 kernel 能正确工作。
2. **`grid = lambda META: ...`** ——这是 Triton 跟 autotune 配合的标准写法。autotuner 在选 BLOCK_SIZE 时会回调这个 lambda，把选中的 META 传进来。
3. **不传 BLOCK_SIZE 给 kernel 调用**——因为 autotune 会自动注入。
4. **stride 显式传**——虽然此处一定 contiguous，但养成习惯。

---

## 8.4 注册成 vLLM CustomOp

vLLM 用一个叫 `CustomOp` 的基类管理所有"有多种实现的算子"。每一个 CustomOp 子类都可以提供：

- `forward_native`：纯 PyTorch 实现（必须有，作为 fallback 和正确性参考）。
- `forward_cuda`：CUDA 路径（如果当前平台是 NVIDIA GPU 就用这个）。
- `forward_hip`：ROCm 路径（默认走 cuda 路径）。
- ……

vLLM 模型代码里使用激活函数的地方，调的就是 `SiluAndMul()`（一个 CustomOp 子类）。我们要做的事情有两个选择：

**选项 A**：直接修改 `vllm/model_executor/layers/activation.py` 里 `SiluAndMul` 的 `forward_cuda`，让它走 Triton。

**选项 B**：把我们的实现注册为 OOT（out-of-tree）替换，**不改 vllm 源码**。

选项 B 更优雅，是 vLLM 推荐的做法。我们演示选项 B。

### 8.4.1 看一下 vLLM 自带的 SiluAndMul 长什么样

```python
# vllm/model_executor/layers/activation.py
@CustomOp.register("silu_and_mul")
class SiluAndMul(CustomOp):
    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        return F.silu(x[..., :d]) * x[..., d:]

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        from vllm import _custom_ops as ops
        d = x.shape[-1] // 2
        output_shape = x.shape[:-1] + (d,)
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
        ops.silu_and_mul(out, x)
        return out
```

它注册的名字是 `"silu_and_mul"`。我们要做的就是：用同一个名字注册一个 OOT 版本，OOT 优先级高于 in-tree，所以会替换原版。

### 8.4.2 OOT 注册机制源码

```70:77:vllm-main/vllm/model_executor/custom_op.py
def register(cls, name: str):
    def decorator(op_cls):
        assert name not in op_registry, f"Duplicate op name: {name}"
        op_cls.name = name
        op_registry[name] = op_cls
        return op_cls

    return decorator
```

```332:350:vllm-main/vllm/model_executor/custom_op.py
def register_oot(cls, _decorated_op_cls=None, name: str | None = None):
    def decorator(op_cls):
        reg_name = name if name is not None else cls.__name__
        assert reg_name not in op_registry_oot, f"Duplicate op name: {reg_name}"
        op_cls.name = reg_name
        op_registry_oot[reg_name] = op_cls
        return op_cls
    ...
```

而 `__new__` 优先用 oot：

```119:128:vllm-main/vllm/model_executor/custom_op.py
    if op_name not in op_registry_oot:
        op_cls_to_instantiate = cls
    else:
        op_cls_to_instantiate = op_registry_oot[op_name]
        ...
    return super().__new__(op_cls_to_instantiate)
```

所以我们继承一下 `SiluAndMul`，重写 `forward_cuda`，再 `register_oot` 即可。

### 8.4.3 完整注册代码

把上面的 kernel + wrapper 放到 `vllm/model_executor/layers/triton_kernels/silu_and_mul.py`，再加上：

```python
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.activation import SiluAndMul


@SiluAndMul.register_oot
class TritonSiluAndMul(SiluAndMul):
    """Triton-based implementation of SiluAndMul, replaces vLLM's CUDA version."""

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        return silu_and_mul_triton(x)
```

最后一步：让 vLLM 在启动时知道这个文件存在。一个简单的办法是在 vLLM 启动前 `import` 一下：

```python
# 在你的启动脚本里
import vllm.model_executor.layers.triton_kernels.silu_and_mul  # 触发注册
from vllm import LLM
llm = LLM(model="meta-llama/Llama-3-8B")
```

或者更工程化的做法：在 `vllm/__init__.py` 或 `vllm/model_executor/__init__.py` 里加一行 `import`。

> **小知识**：装饰器是在 module 被 import 时执行的。所以"注册到全局表"这件事，必须保证 module 真的被 import 过。这是 Python 注册机制的常见陷阱。

---

## 8.5 单元测试

作为合格的工程师，**永远先测正确性，再测性能**。

新建文件 `tests/kernels/test_triton_silu_and_mul.py`：

```python
import pytest
import torch

from vllm.model_executor.layers.triton_kernels.silu_and_mul import (
    silu_and_mul_triton,
)


def silu_and_mul_ref(x: torch.Tensor) -> torch.Tensor:
    """Pure PyTorch reference implementation."""
    d = x.shape[-1] // 2
    return torch.nn.functional.silu(x[..., :d]) * x[..., d:]


@pytest.mark.parametrize("M", [1, 7, 64, 1024, 8192])
@pytest.mark.parametrize("D", [128, 1376, 14336])  # tiny / odd-ish / LLaMA-3 8B
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16]
)
def test_silu_and_mul_triton_matches_torch(M, D, dtype):
    torch.manual_seed(0)
    x = torch.randn(M, 2 * D, dtype=dtype, device="cuda")

    out_triton = silu_and_mul_triton(x)
    out_ref = silu_and_mul_ref(x)

    # tolerance: bf16 needs more slack
    if dtype == torch.bfloat16:
        atol, rtol = 1e-2, 1e-2
    elif dtype == torch.float16:
        atol, rtol = 1e-3, 1e-3
    else:
        atol, rtol = 1e-5, 1e-5

    torch.testing.assert_close(out_triton, out_ref, atol=atol, rtol=rtol)


def test_silu_and_mul_triton_matches_vllm_cuda():
    """Cross-check against vLLM's official CUDA kernel."""
    from vllm import _custom_ops as ops

    M, D = 1024, 14336
    x = torch.randn(M, 2 * D, dtype=torch.float16, device="cuda")

    out_triton = silu_and_mul_triton(x)
    out_cuda = torch.empty(M, D, dtype=torch.float16, device="cuda")
    ops.silu_and_mul(out_cuda, x)

    torch.testing.assert_close(out_triton, out_cuda, atol=1e-3, rtol=1e-3)
```

跑测试：

```bash
pytest tests/kernels/test_triton_silu_and_mul.py -v
```

#### 你必须测什么？

| 测试内容 | 为什么必须测 |
|---|---|
| 多种 M | 测 grid 的 row 维度伸缩性 |
| 多种 D | 测列分块的边界情况（特别是 D 不能被 BLOCK_SIZE 整除时的 mask 是否正确） |
| 多种 dtype | fp32/fp16/bf16 都要测，因为 cast 是 kernel 里手写的，容易写错 |
| 与 PyTorch 对拍 | 确保数学正确性 |
| 与官方 CUDA 对拍 | 确保替换后行为一致 |

特别是 `D=1376`（不是 2 的幂次也不是 256 的倍数）这个测例，**专门用来抓 mask 写错的 bug**。

---

## 8.6 性能 benchmark

```python
import torch
import triton

from vllm.model_executor.layers.triton_kernels.silu_and_mul import (
    silu_and_mul_triton,
)

@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["M"],
        x_vals=[2**i for i in range(8, 16)],   # 256 .. 32768
        line_arg="provider",
        line_vals=["torch", "vllm_cuda", "triton"],
        line_names=["PyTorch", "vLLM CUDA", "Triton (ours)"],
        styles=[("blue", "-"), ("green", "-"), ("red", "-")],
        ylabel="GB/s",
        plot_name="silu_and_mul (D=14336, fp16)",
        args={"D": 14336, "dtype": torch.float16},
    )
)
def benchmark(M, D, dtype, provider):
    x = torch.randn(M, 2 * D, dtype=dtype, device="cuda")
    quantiles = [0.5, 0.2, 0.8]
    if provider == "torch":
        from torch.nn.functional import silu
        fn = lambda: silu(x[..., :D]) * x[..., D:]
    elif provider == "vllm_cuda":
        from vllm import _custom_ops as ops
        out = torch.empty(M, D, dtype=dtype, device="cuda")
        fn = lambda: ops.silu_and_mul(out, x)
    elif provider == "triton":
        fn = lambda: silu_and_mul_triton(x)

    ms, min_ms, max_ms = triton.testing.do_bench(fn, quantiles=quantiles)

    # bytes moved: read 2*D + write D, in elements of size sizeof(dtype)
    bytes_per_elem = torch.tensor([], dtype=dtype).element_size()
    total_bytes = M * 3 * D * bytes_per_elem
    gbps = lambda t: total_bytes / (t * 1e-3) / 1e9
    return gbps(ms), gbps(max_ms), gbps(min_ms)


if __name__ == "__main__":
    benchmark.run(print_data=True, show_plots=False)
```

#### 怎么解读结果

预期看到的曲线（在 A100 上的典型数字）：

| M | PyTorch | vLLM CUDA | Triton（我们写的） |
|---|---|---|---|
| 256   | 80 GB/s   | 700 GB/s  | 650 GB/s |
| 4096  | 320 GB/s  | 1500 GB/s | 1450 GB/s |
| 32768 | 800 GB/s  | 1500 GB/s | 1500 GB/s |

**关键观察**：

1. **PyTorch 永远是最差的**。原因前面说过 —— 4 个独立 kernel 来回搬运 HBM。
2. **Triton 跟手写 CUDA 性能基本持平**。这是 Triton 的核心卖点 —— 用 Python 写出 CUDA 级别的性能。
3. M 较小时 Triton 可能略输 CUDA（kernel launch overhead 占比高，CUDA 的 launch overhead 会更小一点点）。M 一大就追平了。
4. 这个 kernel 是**典型的访存瓶颈**，1500 GB/s 已经接近 A100 HBM 带宽 1555 GB/s 的理论上限。**没有进一步优化空间** —— 你写到这种水平就够了。

---

## 8.7 常见踩坑 + 调试技巧

### 坑 1：忘了 `tl.constexpr`

```python
@triton.jit
def kernel(x_ptr, BLOCK_SIZE):   # ❌ 缺 tl.constexpr
    offs = tl.arange(0, BLOCK_SIZE)
    ...
```

报错：`tl.arange must take constexpr arguments`。**所有用作 shape 的参数必须是 `tl.constexpr`**。

### 坑 2：stride 没传或传错

如果 `x` 是 `(M, 2*D)` 的非 contiguous 张量（比如某次 transpose 后的结果），但你 kernel 里假设 `stride(1) = 1`，结果就会全错。

**解决**：写 wrapper 时显式 `.contiguous()`，或者把所有 stride 都传进 kernel。

### 坑 3：dtype 不匹配

```python
out = a * b   # a 是 fp16, b 是 fp32
tl.store(out_ptrs, out, mask=...)   # 假设 out 张量是 fp16
```

Triton 不会自动 cast 给你存。`out_ptrs.dtype.element_ty` + `.to(...)` 是标准写法。

### 坑 4：mask 不一致

load 用 mask = `col_offsets < D`，store 也必须用同一个 mask。如果不一致就会出现"某些位置加载了 0 但被存到了不该存的地方"。

### 坑 5：autotune 反复触发

如果你的 `key` 选错了（比如包含了 M），每次 M 变化都会触发一次 autotune（10–30 秒）。在 LLM 推理里 M 每个 step 都不一样，会**严重拖慢推理**。

**解决**：`key` 只放真正影响 launch config 的 shape（在我们这个例子里就是 D）。

### 坑 6：grid 算错

`grid = (M, D // BLOCK_SIZE)` 对 D 不能整除 BLOCK_SIZE 时会少算一块。**必须用 `triton.cdiv`**：

```python
grid = lambda META: (M, triton.cdiv(D, META["BLOCK_SIZE"]))
```

### 调试技巧 1：从 bs=1 开始

最最最重要的调试 tip：**bug 复现的最小输入是什么？** 一般 `M=1, D=4` 这样的极小输入就能复现 mask 写错、stride 写错等问题。先在小输入上跑通了，再上大尺寸。

### 调试技巧 2：用 `forward_native` 当参考

vLLM 的 `CustomOp` 强制你写 `forward_native`。这是免费的"金标准"——你写 Triton 时 cast 错了 dtype，对拍一下 `forward_native` 立刻就发现。

### 调试技巧 3：`TRITON_INTERPRET=1`

设置环境变量 `TRITON_INTERPRET=1` 后，Triton 不再 JIT 编译到 PTX，而是直接在 Python 里解释执行。**可以加 `print()` 调试 kernel 内的中间值**：

```bash
TRITON_INTERPRET=1 pytest tests/kernels/test_triton_silu_and_mul.py
```

```python
@triton.jit
def silu_and_mul_kernel(...):
    ...
    a = tl.load(...)
    if tl.program_id(0) == 0:
        tl.device_print("a", a)   # 在解释模式下能看到
    ...
```

注意：解释模式只用来调试，速度极慢，调完一定要关掉。

### 调试技巧 4：看 PTX

如果你怀疑编译器没把某段代码优化掉，可以 dump PTX 来看：

```bash
TRITON_CACHE_DIR=/tmp/triton_cache python your_script.py
ls /tmp/triton_cache/   # 找到 silu_and_mul_kernel 那一项
cat /tmp/triton_cache/.../silu_and_mul_kernel.ptx
```

PTX 是 GPU 汇编。你能看到具体生成了多少条指令、有没有用到 TensorCore 等。这是 Triton "Python 性能不如 CUDA" 担忧的最终答案 —— **看 PTX 就知道编译器到底干了啥**。

---

## 8.8 写其他算子的通用步骤

恭喜，你已经走完了完整的"加新算子到 vLLM"的流程。下面把这个流程抽象出来，下次遇到别的算子（RoPE、LayerNorm、SwiGLU 各种变体、自定义 attention bias）时直接套用：

### 通用 Checklist

1. **数学定义清楚**：写下精确的输入、输出 shape 和数学公式，不要模糊。
2. **PyTorch 参考实现**：先用最 naive 的 PyTorch 写一遍，做正确性 baseline。
3. **决定并行维度**：哪些维度是可独立并行的？哪些维度需要 reduction？前者放 grid，后者放 block。
4. **决定 BLOCK_SIZE**：经验值，先用 64/128/256 试试，配 autotune 自动选。
5. **写 kernel**：5 步走 —— grid → offsets → mask → load/compute/store。
6. **数值精度**：累加器永远 fp32，输入读出来立刻 cast 到 fp32 算，存回去前再 cast。
7. **写 launch wrapper**：处理 reshape、检查 shape/dtype、算 grid、调 kernel。
8. **写 forward_native**：纯 PyTorch 版做正确性参考。
9. **注册 CustomOp**：用 `register_oot` 接进 vLLM。
10. **写测试**：多种 M / D / dtype / 极端形状，对拍 PyTorch 和现有实现。
11. **跑 benchmark**：vs PyTorch、vs 现有实现。
12. **看 PTX**（可选）：确认编译器优化符合预期。

### 不同算子需要注意的额外点

| 算子类型 | 额外注意 |
|---|---|
| **Elementwise**（如 silu_and_mul） | 最简单，没 reduction，按本章流程即可 |
| **Reduction**（如 RMSNorm、Softmax） | 每行扫两遍（先 reduce、再 normalize），参考第 4 章 |
| **GEMM 类**（如 Attention QKV proj、MLP up proj） | 用 `tl.dot`、autotune 必须、TensorCore 对齐很关键，参考第 5 章 |
| **Attention 类** | 在线 softmax + paged KV cache，参考第 6、7 章 |
| **位置编码 RoPE** | 涉及复数旋转、cos/sin 表查找，但单 token 独立，本质是 elementwise |

### 通用 Debug 心智模型

> 当你的 Triton kernel 输出和 PyTorch 不一致时，**99% 是下面 5 件事之一**：
>
> 1. `mask` 写错（边界处理）
> 2. `stride` 写错或忘传
> 3. dtype cast 漏了
> 4. 累加器没用 fp32
> 5. `tl.constexpr` 漏标

每次出 bug 先按这 5 个嫌疑人排一遍，命中率极高。

---

## 8.9 收尾：你已经能做什么了？

读完整篇教程，你应该能：

- 看懂 vLLM 任意一个 Triton kernel 的源码（包括 `kernel_unified_attention` 这种 350 行复杂的）。
- 独立写一个新 Triton 算子并集成到 vLLM。
- 在 PyTorch / CUDA / Triton 三种实现之间做正确性和性能对拍。
- 用 autotune 调优、用 PTX 验证编译效果、用 TRITON_INTERPRET 调试。

接下来的进阶方向：

- **写一个 fused MLP**：把 `up_proj`、`gate_proj`、`silu_and_mul`、`down_proj` 全部融合到一个 kernel。难度高，性能收益巨大。
- **写一个支持更多 attention bias 的 attention kernel**：仿照 vLLM 的 `apply_alibi_to_score`，加上你自己模型需要的偏置（比如 RoPE-scaled relative bias）。
- **支持稀疏 / 量化**：FP8、INT4 weight-only quantization 都是 Triton 大显身手的领域。
- **跨平台**：把同一个 Triton kernel 编译到 AMD ROCm、Intel XPU。Triton 已经支持。

最后一句话：**Triton 不是魔法，但它确实让"写 GPU kernel" 这件事的门槛降到了"会写 Python + 懂一点点 GPU 架构" 的程度**。对于绝大多数 LLM 推理场景，Triton 的性能已经接近 cuBLAS / FlashAttention / cutlass 这些顶级手写库。这正是为什么 OpenAI、Meta、vLLM 团队都在大规模使用它。

祝你写出更快的算子。

---

## 章末练习

1. **基础**：把本章的 `silu_and_mul` 改成 `gelu_and_mul`（用 GELU 激活替代 SiLU）。GELU 的近似公式是 \(0.5 x (1 + \tanh(\sqrt{2/\pi}(x + 0.044715 x^3)))\)。
2. **进阶**：写一个 `rms_norm_and_mul`：先做 RMS Norm 再乘以另一个张量，要求和 PyTorch 写的两个独立操作对拍正确。
3. **挑战**：把 vLLM 的 LLaMA MLP 整个 forward 用一个 fused Triton kernel 实现：input → up_proj → gate_proj → silu_and_mul → down_proj，做 benchmark 看比官方版快多少。
4. **思考**：为什么本章的 `silu_and_mul` 不需要 `triton.autotune` 也能很快？提示 —— 想想这个算子是不是"访存 bound"。
