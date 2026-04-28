# 第 4 章：第二个 Triton 算子 —— 行级 Softmax

> **本章干什么**：第 3 章的向量加法只看了"一维数据"，本章把维度提升到二维（`(M, N)` 矩阵），并第一次见到"对一行做归约"的操作（求最大值、求和）。读完本章你会理解 Triton 的"内核融合"为什么能比 PyTorch 快 4 倍，并第一次接触到 `triton.next_power_of_2` 和 `num_warps` 这两个**调参旋钮**（"旋钮"是一种形象的说法：就像收音机上的旋钮一样，你不需要改动算法逻辑，只要把它们的取值"拧一拧"，kernel 的性能就会发生明显变化——`next_power_of_2` 决定一个 program 一次处理多大的数据块，`num_warps` 决定用多少个 warp / 线程去并行处理这块数据，是 Triton 里最常用的两个性能调节参数）。
>
> 本章节内容：
>
> - 4.1：什么是 Softmax，为什么要"减最大值"。
> - 4.2：PyTorch 朴素实现以及它的访存代价分析。
> - 4.3：Triton 实现：让一个 program 负责一整行 → kernel 融合。
> - 4.4：源码逐行讲解。
> - 4.5：`num_warps` 旋钮 + `next_power_of_2` 的作用。
> - 4.6：性能对比与思考题。

---

## 4.1 Softmax 是什么、为什么要减最大值

Softmax 是分类、注意力机制等场景里的核心算子。它把一个任意实数向量转换为"和为 1 的概率分布"：

$$
\mathrm{Softmax}(x_i) = \frac{e^{x_i}}{\sum_{j=1}^{n} e^{x_j}}
$$

但是 **"直接对原始 $x_i$ 求 $e^{x_i}$"会出问题**：

- 如果 $x_i$ 很大（比如 100），$e^{100} \approx 2.7\times10^{43}$，超出 float32 / float16 的最大值，会变成 `inf`。
- 一旦分子或分母里出现 `inf`，整个结果就坏了。

**数值稳定的 Softmax**（也叫 "Safe Softmax"）：

> 利用恒等变换 $\mathrm{Softmax}(x) = \mathrm{Softmax}(x - c)$，对任意常数 c 都成立。我们选 $c = \max_j(x_j)$，这样减完最大值后，所有 $x_i - c$ 都是非正数，$e^{x_i - c}$ 都落在 $[0, 1]$，绝不会溢出。

$$
\mathrm{SafeSoftmax}(x_i) = \frac{e^{x_i - m}}{\sum_{j=1}^{n} e^{x_j - m}}, \quad m = \max_j x_j
$$

后面整个 LLM 推理 / FlashAttention 的所有数值技巧都建立在这个 trick 之上。

---

## 4.2 PyTorch 朴素实现与它的代价

回顾一下第 1 章给过的代码：

```python
def naive_softmax(x):
    """
    输入：x，shape = (M, N)
    输出：y，对每一行做 softmax
    """
    x_max = x.max(dim=1)[0]                        # 读 MN，写 M；x_max 的 shape 是 (M,)
    # 解释 [:, None]：
    #   None 在 numpy/torch 里等价于 np.newaxis，作用是"在这一维上插入一个长度为 1 的新轴"。
    #   x_max 原本是一维向量 (M,)，写成 x_max[:, None] 后变成二维列向量 (M, 1)。
    #   这样它就能和 x 的 (M, N) 做广播减法：(M, 1) 会被自动复制成 (M, N)，
    #   于是每一行 x[i, :] 都减掉自己那一行的最大值 x_max[i]。
    #   如果直接写 x - x_max（形状是 (M, N) - (M,)），PyTorch 会按"右对齐"广播规则
    #   把 (M,) 当成 (1, M) 去匹配最后一维 N，结果要么报错要么算错，所以必须显式补一个轴。
    z = x - x_max[:, None]                         # 读 MN+M，写 MN
    numerator = torch.exp(z)                       # 读 MN，写 MN
    denominator = numerator.sum(dim=1)             # 读 MN，写 M；denominator shape = (M,)
    # 同样的道理，denominator[:, None] 把 (M,) 变成 (M, 1)，
    # 才能和 numerator 的 (M, N) 做逐元素除法（每行除以该行的归一化常数）。
    ret = numerator / denominator[:, None]         # 读 MN+M，写 MN
    return ret
```

合计访存：**8MN + 4M**。

**问题**：每一行 `x[i, :]` 实际上**只需要读一次**就够了 —— 中间所有"减去最大值"、"求 exp"、"求和"、"做除法"的中间结果完全可以保留在片上寄存器里。理论最少访存就是 **2MN**（读一次 x、写一次 y）。

PyTorch 的"组合式算子"做不到这一点，因为每条 `torch.xxx(...)` 都是一个独立的 kernel，**每个 kernel 之间的中间结果必须落回 HBM**。这就是为什么我们要写 Triton。

---

## 4.3 Triton 实现：核心思路

策略一句话：

> **让一个 Triton program 负责输入矩阵的一整行 Softmax 计算。**

```
输入矩阵 X（M 行 N 列）
┌─────────────────────────────┐
│ row 0                       │ ← program 0 处理这一行
├─────────────────────────────┤
│ row 1                       │ ← program 1 处理这一行
├─────────────────────────────┤
│ row 2                       │ ← program 2 处理这一行
├─────────────────────────────┤
│ ...                         │
├─────────────────────────────┤
│ row M-1                     │ ← program M-1 处理这一行
└─────────────────────────────┘

启动 grid = (M,)，一共 M 个并行的 program
每个 program 内部：
  ① load 自己那一整行（N 个元素）到片上寄存器
  ② 算 max
  ③ 算 (x - max)
  ④ 算 exp
  ⑤ 算 sum
  ⑥ 算 exp / sum
  ⑦ store 写回 HBM
```

由于每个 program 内部从 ② 到 ⑥ 全部在片上寄存器里，对 HBM 的访问只有 ① 一次读 + ⑦ 一次写，**正好达到理论下限的 2MN 访存量**。

但有一个限制：**Triton 要求一个 program 处理的数据块必须是 2 的幂次大小**。如果 N 不是 2 的幂次（比如 N = 1000），我们怎么办？

> **解决方案**：把 BLOCK_SIZE 设成 **大于等于 N 的最小 2 的幂次**（比如 N=1000 就用 BLOCK_SIZE=1024），然后用 mask 把 [N, BLOCK_SIZE) 这部分越界位置遮蔽掉。这就是为什么 4.5 节会用 `triton.next_power_of_2(N)`。

---

## 4.4 源码与逐行讲解

### 4.4.1 Kernel 实现

```python
import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(
    input_ptr,                      # 输入矩阵起始指针
    output_ptr,                     # 输出矩阵起始指针
    input_row_stride,               # 输入矩阵每行的 stride（一般等于 N）
    output_row_stride,              # 输出矩阵每行的 stride
    n_cols,                         # 矩阵的列数（运行时变量）
    BLOCK_SIZE: tl.constexpr,       # ≥ n_cols 的最小 2 的幂次
):
    # ① 这是哪一行？─────────────────────────────────────────────
    row_idx = tl.program_id(axis=0)

    # ② 算这一行在输入和输出矩阵中的起始指针 ──────────────────
    row_start_ptr = input_ptr + row_idx * input_row_stride
    out_row_ptr = output_ptr + row_idx * output_row_stride

    # ③ 算列偏移并加载整行 ─────────────────────────────────────
    col_offsets = tl.arange(0, BLOCK_SIZE)         # [0, 1, ..., BLOCK_SIZE-1]
    mask = col_offsets < n_cols
    row = tl.load(row_start_ptr + col_offsets,
                  mask=mask,
                  other=-float("inf"))             # ★ 越界位置填 -inf

    # ④ 数值稳定的 softmax 计算（全部在片上寄存器） ─────────────
    row_minus_max = row - tl.max(row, axis=0)       # 减最大值
    numerator = tl.exp(row_minus_max)               # exp
    denominator = tl.sum(numerator, axis=0)         # 求分母
    softmax_output = numerator / denominator        # 除

    # ⑤ 写回 HBM ──────────────────────────────────────────────
    tl.store(out_row_ptr + col_offsets,
             softmax_output,
             mask=mask)
```

### 4.4.2 一行一行讲

```python
row_idx = tl.program_id(axis=0)
```

跟向量加法一样，`grid = (M,)`，所以 `program_id(0)` 是当前 program 的行号。

---

```python
row_start_ptr = input_ptr + row_idx * input_row_stride
out_row_ptr = output_ptr + row_idx * output_row_stride
```

把"我要处理第 row_idx 行"这件事翻译成指针算术：从矩阵起点跳过 `row_idx * stride(0)` 个元素就是这一行的开头。

注意我们用的是 `input_row_stride` 这个**运行时参数**，不是硬编码的 N。这样如果上游传给我们的张量是经过 `transpose` / `view` 等变换的、stride 跟 shape 不一致也能正确处理。

---

```python
col_offsets = tl.arange(0, BLOCK_SIZE)
mask = col_offsets < n_cols
row = tl.load(row_start_ptr + col_offsets, mask=mask, other=-float("inf"))
```

加载整行。**`other=-float("inf")` 是关键技巧**：

- 越界位置加载出来是 `-inf`。
- 后面 `tl.max(row, axis=0)` 求最大值时，这些 `-inf` 不会影响真正的最大值。
- 后面 `tl.exp(row - max)` 时，`exp(-inf - max) = 0`，对求和和分母都没有贡献。

这就在不引入额外 if-else 的前提下，让"BLOCK_SIZE 比真实 N 大"这件事自然不影响计算结果。

---

```python
row_minus_max = row - tl.max(row, axis=0)
numerator = tl.exp(row_minus_max)
denominator = tl.sum(numerator, axis=0)
softmax_output = numerator / denominator
```

四行就是数值稳定的 Softmax。

`tl.max(row, axis=0)` 和 `tl.sum(numerator, axis=0)` 是 Triton 内置的归约操作。它们看上去像 NumPy 的 `np.max(arr, axis=0)`，但底层会被编译成一系列 warp shuffle 指令，自动完成 warp 内 → warp 间的归约 —— 不需要你写 `__shfl_xor_sync` 那些 CUDA 原语。

---

```python
tl.store(out_row_ptr + col_offsets, softmax_output, mask=mask)
```

写回。mask 保证我们不会在越界位置写脏数据。

---

### 4.4.3 Host 端

```python
def softmax(x: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = x.shape
    y = torch.empty_like(x)

    # ① BLOCK_SIZE 必须是 2 的幂次，且 ≥ n_cols
    BLOCK_SIZE = triton.next_power_of_2(n_cols)

    # ② num_warps 调参：BLOCK_SIZE 越大、需要的并行度越高
    num_warps = 4
    if BLOCK_SIZE >= 2048:
        num_warps = 8
    if BLOCK_SIZE >= 4096:
        num_warps = 16

    # ③ grid = (n_rows,)：一个 program 处理一行
    softmax_kernel[(n_rows,)](
        x, y,
        x.stride(0), y.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return y
```

三个关键点：

1. **`triton.next_power_of_2(n_cols)`**：取大于等于 n_cols 的最小 2 的幂次。比如 n_cols=1000 → BLOCK_SIZE=1024，n_cols=4096 → BLOCK_SIZE=4096。
2. **`num_warps`**：每个 program 用多少个 warp（每个 warp = 32 个 thread）。BLOCK_SIZE 越大，意味着这个 program 内部要算的工作越多、用更多 warp 一起干就越合理。这里用一个简单的启发式规则；实际工程中通常用 `triton.autotune` 自动搜索最优值（见第 5 章）。
3. **`x.stride(0)`、`y.stride(0)`**：把张量的实际行 stride 显式传进去。

---

## 4.5 `num_warps` 这个旋钮要怎么理解

> **类比**：把一个 program 想象成"一个工作小组"。BLOCK_SIZE 是这个小组要搬的箱子数。num_warps 是"小组里有多少个 warp 工人"。
>
> - 箱子少（BLOCK_SIZE 小），人多了反而互相挤、效率不一定高。
> - 箱子多（BLOCK_SIZE 大），人少了搬不动、跑不满硬件并行度。

经验值（先记住、不必死扣）：

| BLOCK_SIZE | 推荐 num_warps |
|---|---|
| ≤ 512 | 4（128 个 thread） |
| 1024 ~ 2048 | 8（256 个 thread） |
| ≥ 4096 | 16（512 个 thread） |

后面学了 `triton.autotune`（第 5 章）就不用自己调，让框架来搜。

---

## 4.6 完整可运行版本 + 跟 PyTorch 对拍

```python
import torch
import triton
import triton.language as tl
import time


@triton.jit
def softmax_kernel(
    input_ptr, output_ptr,
    input_row_stride, output_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(axis=0)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    out_row_ptr = output_ptr + row_idx * output_row_stride

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols
    row = tl.load(row_start_ptr + col_offsets, mask=mask,
                  other=-float("inf"))

    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_output = numerator / denominator

    tl.store(out_row_ptr + col_offsets, softmax_output, mask=mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = x.shape
    y = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    num_warps = 4
    if BLOCK_SIZE >= 2048: num_warps = 8
    if BLOCK_SIZE >= 4096: num_warps = 16
    softmax_kernel[(n_rows,)](x, y, x.stride(0), y.stride(0),
                              n_cols, BLOCK_SIZE=BLOCK_SIZE,
                              num_warps=num_warps)
    return y


if __name__ == "__main__":
    torch.manual_seed(0)
    M, N = 1024, 1024

    x = torch.randn(M, N, device="cuda")

    y_triton = softmax(x)
    y_torch = torch.softmax(x, dim=1)
    assert torch.allclose(y_triton, y_torch, atol=1e-5)
    print("✅ 结果正确")

    # 预热
    for _ in range(10):
        softmax(x)
        torch.softmax(x, dim=1)
    torch.cuda.synchronize()

    repeats = 100
    t0 = time.time()
    for _ in range(repeats):
        torch.softmax(x, dim=1)
    torch.cuda.synchronize()
    t_torch = (time.time() - t0) / repeats * 1000

    t0 = time.time()
    for _ in range(repeats):
        softmax(x)
    torch.cuda.synchronize()
    t_triton = (time.time() - t0) / repeats * 1000

    print(f"PyTorch:  {t_torch:.3f} ms")
    print(f"Triton:   {t_triton:.3f} ms")
    print(f"Speedup:  {t_torch / t_triton:.2f}x")
```

参考输出（数据来自 ref.txt 在某 GPU 上的实测）：

```
✅ 结果正确
PyTorch:  0.672 ms
Triton:   0.163 ms
Speedup:  4.11x
```

**4 倍加速**。这个数字不是算力上来了 4 倍，而是 4.2 节那个表 "8MN 访存 vs 2MN 访存" 的直接体现 —— 我们把"每行的中间结果"全部留在了寄存器里，HBM 的来回搬运直接被砍掉了。

---

## 4.7 一个注意事项：BLOCK_SIZE 太大怎么办？

我们这里 "一个 program 装下一整行" 的策略有一个隐含假设：**这一整行能装进一个 program 的寄存器 + 共享显存**。

- 通常 N（列数）在 LLM 场景下就是 hidden_size 或 vocab_size。
- hidden_size 比如 4096、8192 这种规模，没问题。
- 但如果 N = 100000 这种巨大（比如 LLM 的 logits 输出做 softmax，vocab_size 可能上 10w），单 program 装不下。

这时候有几种应对：

1. **online softmax**：分多次扫描，每次更新 running max 和 running sum（这正是 FlashAttention 的核心 trick，第 6 章细讲）。
2. **多 program 协作处理一行**：先各自算 partial max / partial sum，再额外开一个归约 kernel 把它们合并起来。这种被称为 "split-K" 风格。

对 vocab_size 类的 softmax，PyTorch 的 `cross_entropy` 就用了类似的优化。本教程不展开，但你心里要有数：本章这种"一行一个 program"的写法只适用于 N 不太大的场景。

---

## 4.8 本章小结 + 思考题

**本章你学到了：**

- Softmax 为什么要减最大值（Safe Softmax）。
- 让一个 program 负责一整行：把所有中间结果留在片上寄存器，HBM 访存量从 8MN 降到 2MN。
- `triton.next_power_of_2`：用来选 BLOCK_SIZE。
- `num_warps`：调每个 program 用多少 warp 的旋钮。
- 越界位置用 `other=-float("inf")` 加载，对 max / sum / exp 都没影响。

**思考题：**

1. 如果想做按"列"的 Softmax（`dim=0` 而不是 `dim=1`），代码要怎么改？分析它的访存友好程度。
2. 如果输入 N 超大（比如 100000），把"一个 program 处理一整行"改成"一个 program 处理一行的 1024 列"，需要做哪些修改？为什么需要两阶段（先 partial、再 reduce）？
3. 把 `other=-float("inf")` 改成 `other=0.0` 会发生什么？（提示：会让 `tl.max` 算错）
4. 用 `triton.autotune` 自动搜 `num_warps`，看看跟手写启发式比哪个更快。

下一章我们正式上手"二维 grid + 二维 block + 共享维度归约"的真大件：分块矩阵乘法。
