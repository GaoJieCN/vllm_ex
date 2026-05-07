# 第 2 节：数值精度的衡量指标

## 这一节要讲什么？

上一节我们说「对精度 = 在容忍阈值内一致」。这一节我们要把「容忍阈值」「一致」讲清楚——也就是**怎么定量地衡量两个张量的差异**。

读完本节，你应能：

- 解释绝对误差、相对误差、最大误差、余弦相似度这 4 个指标的定义、用途、坑
- 看懂 PyTorch 的 `torch.allclose(a, b, atol, rtol)` 到底在算什么
- 给出 fp32 / bf16 / fp16 不同 dtype 下的合理阈值参考
- 自己用 PyTorch 实现一个 `compute_error_metrics(a, b)` 工具函数

---

## 2.1 一些基本的数学符号

为了方便讨论，我们先约定：

- 参考实现的输出张量记为 \(y^{\text{ref}}\)
- 待测实现的输出张量记为 \(y^{\text{test}}\)
- 两个张量形状相同、元素个数为 \(N\)
- 把它们都拉平（flatten）成一维向量后，第 \(i\) 个元素分别是 \(y^{\text{ref}}_i\) 和 \(y^{\text{test}}_i\)

---

## 2.2 指标 1：绝对误差（Absolute Error）

### 定义

> 对两个张量逐元素相减再取绝对值，得到一个误差张量；最常用的「单标量」总结是「最大绝对误差（max absolute error）」：
>
> \[ \text{max\_abs\_err} = \max_i \left| y^{\text{test}}_i - y^{\text{ref}}_i \right| \]

PyTorch 实现：

```python
def max_abs_error(test: torch.Tensor, ref: torch.Tensor) -> float:
    return (test - ref).abs().max().item()
```

### 直观含义

「我的实现的输出，和参考实现的输出，**最差的那个元素**差了多少」。

### 适用场景

- 当 reference 的数值范围不太大也不太小（比如 `[-10, 10]`）时，绝对误差很直观。
- 但如果 reference 的元素本身就很大（比如 logits，可能到 ±100），那么 `max_abs_err = 1.0` 看起来「很大」，其实只是相对差了 1%。

### 一个常见误解

很多新人会算「平均绝对误差（mean absolute error，MAE）」：

```python
mae = (test - ref).abs().mean().item()
```

这个值在「找 bug」场景下**没什么用**：你想象一下，如果 100 万个元素里有 1 个错得离谱、999999 个完全正确，MAE 会非常小，看起来「对齐了」。但实际上你已经错了。

> **结论**：在精度对齐场景下，**优先看「最大绝对误差」**而不是「平均绝对误差」。后者只在「评估整体偏差」时有意义。

---

## 2.3 指标 2：相对误差（Relative Error）

### 定义

> 把绝对误差除以参考值的绝对值，得到「相对差几倍」：
>
> \[ \text{rel\_err}_i = \frac{\left| y^{\text{test}}_i - y^{\text{ref}}_i \right|}{\left| y^{\text{ref}}_i \right| + \epsilon} \]
>
> 其中 \(\epsilon\) 是一个很小的常数（比如 1e-12），防止除零。

### 直观含义

「相对参考值，我的输出错了百分之几」。

### 适用场景

- 当 reference 的数值范围跨度很大时（比如有的元素 1e-3、有的 1e3）。
- 比 atol 更「scale-invariant（与数量级无关）」。

### 坑：分母接近零时不稳定

如果 \(y^{\text{ref}}_i \approx 0\)，分母接近零，相对误差会爆炸。比如 ref = 1e-9，test = 1e-7，绝对误差只有 1e-7，但相对误差是 99！

所以工程上一般这么处理：

```python
def safe_relative_error(test: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    abs_err = (test - ref).abs()
    denom = ref.abs().clamp(min=eps)         # \u9632\u6b62\u9664\u96f6
    return abs_err / denom
```

---

## 2.4 指标 3：`torch.allclose` —— atol 与 rtol 的混合判定

PyTorch 提供了一个综合判定函数：

```python
torch.allclose(test, ref, atol=1e-8, rtol=1e-5)
```

它的判定规则**不是单纯的绝对误差或相对误差**，而是两者的混合：

> 对每个元素 \(i\)：
>
> \[ \left| y^{\text{test}}_i - y^{\text{ref}}_i \right| \le \text{atol} + \text{rtol} \cdot \left| y^{\text{ref}}_i \right| \]
>
> 所有元素都满足这个不等式，才算 `allclose = True`。

注意里面的 `+` 号：**绝对阈值（atol）和「相对阈值乘以 ref 大小」是相加的**，不是「满足任意一个就行」，而是「左边必须小于等于这个总和」。

我们用具体数字理解一下：

| `ref` 的值 | atol | rtol | 阈值 = atol + rtol × |ref| |
|------------|------|------|-----------------------------|
| 1.0        | 1e-5 | 1e-5 | 1e-5 + 1e-5 = 2e-5          |
| 100.0      | 1e-5 | 1e-5 | 1e-5 + 1e-3 = ≈1e-3         |
| 1e-6       | 1e-5 | 1e-5 | 1e-5 + 1e-11 ≈ 1e-5         |

可以看出：

- **当 ref 很大时**，rtol 起主导（误差容忍度跟着 ref 一起放大）
- **当 ref 很小时**，atol 起主导（防止小数除零问题）

这就是 PyTorch 选择「相加」而不是「取大」「取小」的原因——既能照顾大值（用相对），又能照顾小值（用绝对）。

### 默认值的坑

`torch.allclose` 的默认 `atol=1e-8, rtol=1e-5`。这是为「fp64（双精度，64-bit floating point）」设计的，对 fp32 就已经偏严，对 bf16 完全不可能通过。

> **重要**：在精度对齐脚本里**永远显式传 atol/rtol**，不要用默认值。下文 2.7 节给参考阈值。

---

## 2.5 指标 4：余弦相似度（Cosine Similarity）

### 定义

> 把两个张量都拉平成向量，计算它们的余弦夹角：
>
> \[ \text{cos\_sim} = \frac{\mathbf{y}^{\text{test}} \cdot \mathbf{y}^{\text{ref}}}{\|\mathbf{y}^{\text{test}}\|_2 \cdot \|\mathbf{y}^{\text{ref}}\|_2} \]

PyTorch 实现：

```python
import torch.nn.functional as F

def cosine_similarity(test: torch.Tensor, ref: torch.Tensor) -> float:
    return F.cosine_similarity(test.flatten(), ref.flatten(), dim=0).item()
```

### 直观含义

「我的输出方向和参考方向有多接近」。完全一致 → 1.0，完全反向 → -1.0，正交 → 0。

### 适用场景

- 当两个张量的「方向」比「大小」更重要时，比如 logits、embedding。
- 余弦相似度天然 scale-invariant：如果 test = 2 × ref（整个张量被放大 2 倍），余弦相似度仍然是 1，但绝对误差会很大。
- 在低精度对齐（fp16 / bf16）场景下，余弦相似度往往比绝对/相对误差更「鲁棒」——因为 dtype 引入的差异更多是大小上的微调，而不是方向上的偏移。

### 坑：余弦相似度对「常数偏移」不敏感

如果 test = ref + 1.0（每个元素都加 1），余弦相似度可能仍然很接近 1，但你的实现明显是错的。所以**余弦相似度不能单用，要和绝对/相对误差配合**。

---

## 2.6 一个完整的「错差指标」工具函数

我们建议在自己的对精度脚本里写一个 utility，**同时输出 4 个指标**，让你看一眼就有全貌：

```python
import torch
import torch.nn.functional as F


def compute_error_metrics(
    test: torch.Tensor,
    ref: torch.Tensor,
    eps: float = 1e-8,
) -> dict:
    """\u8ba1\u7b97\u6240\u6709\u5e38\u7528\u7684\u6570\u503c\u5dee\u5f02\u6307\u6807\u3002

    Args:
        test: \u5f85\u6d4b\u5f20\u91cf\uff08\u4f60\u7684\u5b9e\u73b0\uff09
        ref:  \u53c2\u8003\u5f20\u91cf\uff08HuggingFace\u3001\u539f\u7248\u7b49\uff09
        eps:  \u9632\u6b62\u9664\u96f6\u7684\u5c0f\u91cf

    Returns:
        \u4e00\u4e2a\u542b\u591a\u4e2a\u6307\u6807\u7684\u5b57\u5178\uff0c\u53ef\u76f4\u63a5 print\u3002
    """
    assert test.shape == ref.shape, f"\u5f62\u72b6\u4e0d\u4e00\u81f4: {test.shape} vs {ref.shape}"

    # \u7528 fp32 \u8ba1\u7b97\u6307\u6807\uff0c\u907f\u514d\u4f4e\u7cbe\u5ea6\u4e0b\u3001\u8fd9\u4e9b\u6307\u6807\u672c\u8eab\u4e5f\u4e0d\u51c6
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
```

> 完整可运行的版本在 `code/01_metrics/error_metrics.py`，里面还包含了几个测试用例。

---

## 2.7 不同 dtype 下的合理阈值（经验值）

| 比对场景 | 推荐 `atol` | 推荐 `rtol` | 备注 |
|----------|-------------|-------------|------|
| fp32 vs fp32（同实现） | 0           | 0           | 应该完全一致 |
| fp32 vs fp32（不同实现，比如 fused vs unfused） | 1e-5 | 1e-5 | |
| fp16 vs fp16（同实现） | 1e-3 | 1e-3 | |
| bf16 vs bf16（同实现） | 1e-2 | 1e-2 | bf16 尾数只有 7 位 |
| fp32 vs bf16（cross-dtype） | 5e-2 | 5e-2 | 通常先 cast 到 fp32 再比 |
| fp32 vs fp8 | 1e-1 | 1e-1 | fp8 精度极低，往往要看余弦相似度 |
| logits 比对 | 见下 | 见下 | logits 通常较大且 sparse，先 softmax 比 logprobs 更稳 |

> **重要补充**：上面是「逐元素」的阈值。如果你比的是**层间累计的 hidden state**，每往后一层差异都会放大，所以越靠后的层阈值要越宽松（详见第 4 节的「误差累积」分析）。

### 怎么选阈值？工程上的「校准（calibration）」流程

1. 先用 fp32 vs fp32 比一遍，看 max_abs_error 大概是多少（一般在 1e-5 量级）。
2. 把这个数值乘以 10 作为初步阈值。
3. 如果有的层超出了，调查是不是 bug；如果不是 bug，再逐步放宽。

**永远不要先定一个很宽松的阈值（比如 atol=1）然后说「我对齐了」**——那等于没对。

---

## 2.8 一个动手练习：用「错差指标工具」找出哪个张量被破坏了

下面是一个练习场景，你可以**自己先想答案再看后面的解析**。

我有 4 个张量 `a, b, c, d`，已知 `a` 是参考，其他三个分别是某种「微小破坏后的 a」：

```python
import torch
torch.manual_seed(0)

a = torch.randn(1000)

# \u5404\u79cd"\u8f7b\u5fae\u7834\u574f"
b = a + 1e-3 * torch.randn(1000)         # \u52a0\u4e86\u5fae\u91cf\u9ad8\u65af\u566a\u58f0
c = a * 1.001                            # \u4e58\u4e86 1.001
d = a.clone()
d[42] = a[42] + 5.0                      # \u53ea\u628a\u4e00\u4e2a\u4f4d\u7f6e\u52a0\u4e86 5
```

对每个张量分别和 `a` 比，思考下面这些问题：

**问题 1**：哪个张量的 `max_abs_error` 最大？
**问题 2**：哪个张量的 `mean_abs_error` 最大？
**问题 3**：哪个张量的 `cosine_similarity` 最低？
**问题 4**：如果你只看到 `max_abs_error`，你会怎么判断哪个最像「真 bug」？

---

**解析**（动手跑过再看）：

| 张量 | max_abs | mean_abs | cosine_sim |
|------|---------|----------|-------------|
| b（噪声）   | ~3e-3 | ~8e-4 | ≈1.0 |
| c（缩放）   | ~3e-3 | ~8e-4 | =1.0（方向不变） |
| d（一个尖刺） | 5.0   | 5e-3 | ≈0.99 |

观察：

- **d** 的 `max_abs` 远大于其他两个——「一个位置错得离谱」就是 max_abs 抓到的典型 bug。
- **c**（整体缩放）的余弦相似度恰好是 1.0：方向完全一致，但大小不对。这种 bug 用余弦相似度查不出来，必须看绝对/相对误差。
- **b** 的 mean_abs 和 c 接近，但**真实场景下噪声往往是「合理差异」**（比如 dtype 引起），而 c 那种「整体缩放」常常是 bug（比如 LayerNorm 的 weight 没乘上）。

**结论**：单一指标永远不够，**多指标联合分析**才能定位 bug 的类型：

| 现象 | 可能的 bug |
|------|------------|
| max_abs 大、mean_abs 小、cos≈1 | 个别位置错（比如 mask 写错了一位） |
| max_abs 中等、mean_abs 也中等、cos≈1 | 整体缩放（比如 LayerNorm 漏乘 weight） |
| 所有指标都很大 | 完全错了（权重映射错位） |
| max_abs 小、cos = 1.0 但 mean_abs 大 | dtype 问题（比如 fp16 → bf16） |

---

## 2.9 本节小结

- **绝对误差**：差多少。最常用，但对大值不敏感。
- **相对误差**：相对差多少。注意分母防零。
- **`torch.allclose`**：`atol + rtol × |ref|` 的混合判定，**默认值不要用**。
- **余弦相似度**：方向相似度。对「整体缩放」不敏感，要配合其他指标。
- **多指标联合**才能定位 bug 类型。
- **阈值要根据 dtype 和层位置调整**，fp32 严、bf16 松；越靠后的层要越宽。

下一节我们就用这些指标，搭建一个完整的「HuggingFace 参考实现」环境，让你能拿到对齐用的「金标输出」。

## 配套代码

跑完下面的脚本，再回来读本节会有更深的体会：

```bash
python code/01_metrics/allclose_demo.py        # \u624b\u628a\u624b\u8d70\u4e00\u904d allclose
python code/01_metrics/error_metrics.py        # \u5b9e\u73b0\u5e76\u9a8c\u8bc1 4 \u4e2a\u6307\u6807
```
