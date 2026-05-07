# 第 1 节：精度对齐的整体概念

## 这一节要讲什么？

这一节解决三个问题：

1. **「对精度」到底是什么？**——给一个明确的、工程上可执行的定义。
2. **为什么必须做？**——结合 vLLM 的真实场景，说明跳过这一步会引入什么风险。
3. **数值差异从哪里来？**——把「为什么会有误差」的所有常见来源列清楚，这样你看到差异时不会慌。

读完本节，你不需要会写一行代码，但应该建立起「对精度的全景观」。后续每一节都会回到这一节定义的概念上。

---

## 1.1 什么是精度对齐（Numerical Alignment）

我们先给一个**工程上可执行的**定义：

> **精度对齐**是指：选定一个「参考实现（reference implementation）」和一个「待测实现（implementation under test）」，给两者**完全相同**的输入，按事先约定的「数值误差度量（error metric）」和「容忍阈值（tolerance threshold）」比对它们的输出，确认所有差异都在阈值之内。

这个定义里的几个要点都不能少：

| 要素 | 含义 | 反例 |
|------|------|------|
| **参考实现** | 已知正确的版本，作为「金标（ground truth）」 | 没有参考实现，自己和自己比，毫无意义 |
| **待测实现** | 你要验证的版本 | —— |
| **完全相同的输入** | 同样的 token 序列、同样的 dtype、同样的 padding | 「我用了不同的 prompt 但都是英文」——不算 |
| **误差度量** | 一个把「两个张量的差异」映射到「一个标量」的函数（详见第 2 节） | 用肉眼看「数字接近吗」 |
| **容忍阈值** | 一个标量，所有差异都要小于它 | 没有阈值就不能下结论「对齐了」 |

### 关键点：为什么需要「容忍阈值」而不是「完全相等」？

因为浮点数（floating point number）运算**几乎不可能完全相等**。哪怕你只是把同一个矩阵乘法换成了另一种实现方式，浮点数的舍入误差也会让结果在最低几位上出现差异。比如：

```python
import torch
a = torch.randn(1000, 1000)
b = torch.randn(1000, 1000)

# 方法 1：直接矩阵乘
y1 = a @ b

# 方法 2：先把 a 切两半再分别乘再拼接（数学上完全等价）
y2 = torch.cat([a[:500] @ b, a[500:] @ b], dim=0)

print(torch.equal(y1, y2))                # False ！
print((y1 - y2).abs().max().item())       # 大约 1e-5 ~ 1e-4 量级
```

这两个写法在数学上是 100% 等价的，但因为浮点数加法不满足结合律（`(a + b) + c != a + (b + c)`），结果会在最低几位上不一样。这就是为什么我们必须用「阈值」而不是「相等」。

---

## 1.2 为什么 vLLM 必须做精度对齐

设想下面这两个场景：

### 场景 A：你接入了一个新模型

按照本教程「模型加载」一章的方法，你照葫芦画瓢把一个新出的模型 `XxxForCausalLM` 接进了 vLLM。`vllm serve` 启动不报错，`generate()` 也能返回字符串。

**问题**：你怎么知道结果是对的？

可能的 bug：

- `q_proj / k_proj / v_proj` 的权重在拼装到融合算子（fused operator）`qkv_proj` 时**顺序写反了**——qkv 拼成了 kqv
- HuggingFace 的层名 `model.layers.0.input_layernorm` 你映射成了 `output_layernorm`
- 旋转位置编码（Rotary Position Embedding，RoPE）的 base 写错了一个 0
- LayerNorm 的 epsilon 写成了 1e-6 但原模型是 1e-5

这些 bug 都不会让程序崩溃，只会让生成内容**看起来很流畅但意思全错**——因为本质上你在用错误的权重做合法的浮点运算。

**只有跑过对精度才能发现这些 bug。**

### 场景 B：你改了一个底层算子

你想把 vLLM 里某个矩阵乘换成 Triton 自己手写的 kernel（kernel，指 GPU 上的核函数）。代码改完，启动时不报错，性能也变快了 30%。

**问题**：你怎么知道结果还是对的？

可能的 bug：

- 你写的 Triton kernel 在 batch_size=1 时正确，但 batch_size>1 时某个 stride 算错了
- 累加（reduction）顺序变了，结果在数值上有几个量级的偏差
- Mask 写错了一位，但只影响极少数情况

**只有跑过对精度才能发现这些 bug。**

---

## 1.3 数值差异从哪里来？

很多新人第一次跑对精度，看到差异不为零就以为「我写错了」。其实**完全合规的实现也会有差异**。下面这些是常见的「合理差异来源」，你要先识别出它们，剩下不能解释的差异才是真正的 bug。

### 来源 1：浮点数本身的非结合性

如前面例子所示，加法顺序不同就会有差异。具体到神经网络里，最常见的有：

- 注意力（attention）的归一化常数计算顺序
- 张量并行（Tensor Parallelism，TP）下的 all-reduce 顺序
- Kernel 的 tiling 策略（每个 thread block 处理多大块）

这种差异**通常在 1e-6 ~ 1e-4 数量级**（fp32），属于完全可接受。

### 来源 2：dtype 不同

参考实现往往用单精度（fp32, 32-bit floating point），但 vLLM 为了性能默认用半精度。常见 dtype：

| 名称 | 全称 | 位宽 | 有效精度（约） |
|------|------|------|----------------|
| fp32 | IEEE 754 single precision | 32 位 | 7 位十进制 |
| fp16 | IEEE 754 half precision | 16 位 | 3 位十进制 |
| bf16 | bfloat16（Brain Float 16） | 16 位 | 2~3 位十进制 |
| fp8 | 8-bit floating point | 8 位 | 1~2 位十进制 |

bf16 和 fp16 都是 16 位，但**指数位（exponent）和尾数位（mantissa）的分配不同**：

- fp16：1 sign + 5 exp + 10 mantissa（数值范围窄但精度高）
- bf16：1 sign + 8 exp + 7 mantissa（数值范围和 fp32 一样大但精度更低）

对深度学习而言，bf16 因为「不容易溢出」更受欢迎，但**它的尾数精度只有 7 位，比 fp16 还低**。所以同样跑一个 LLM，bf16 比 fp32 的输出在最后几位差几个数量级是完全正常的。

> **可接受阈值参考表**（经验值，下一节会更详细）：
>
> | 比对场景 | 推荐 atol |
> |----------|-----------|
> | fp32 vs fp32（同实现） | 1e-7 |
> | fp32 vs fp32（不同实现） | 1e-5 |
> | bf16 vs bf16 | 1e-2 |
> | fp32 vs bf16 | 5e-2 ~ 1e-1（先 cast 到 fp32 再比） |

### 来源 3：算子融合（operator fusion）

vLLM 把 `q_proj / k_proj / v_proj` 三个矩阵乘融合成一个 `qkv_proj`。数学上等价，但因为：

- 三个矩阵乘的累加顺序变了
- GPU kernel 的 launch 时机变了
- 中间结果的精度（intermediate precision）可能不同

会引入约 1e-4 ~ 1e-3（bf16 下）的差异。

### 来源 4：实现 bug（这才是我们要抓的）

剩下的——超过合理阈值的差异——就是真正的 bug。常见的：

- 权重映射搞错了名字（比如把 `q_proj` 的权重塞进了 `k_proj`）
- 层数搞错了（比如循环 `for i in range(num_layers - 1)` 少跑了一层）
- LayerNorm 的 epsilon 配错
- RoPE 的 base / theta 配错
- Causal mask 写反了

**对精度的目标，就是把「合理差异」和「实现 bug」分离开。**

---

## 1.4 一张图看懂对精度的工作流

```
                 ┌──────────────────────────────────────────────┐
                 │ Step 1：定参考实现                            │
                 │   - 一般是 HuggingFace transformers 原版     │
                 │   - 用 fp32 跑（精度最高，作为金标）         │
                 └──────────────────────────────────────────────┘
                                      │
                                      ▼
                 ┌──────────────────────────────────────────────┐
                 │ Step 2：定输入                                │
                 │   - 固定 token_ids（如 [1, 2, 3, ..., 16]）  │
                 │   - 固定 attention_mask                      │
                 │   - 固定随机种子（torch.manual_seed(0)）     │
                 └──────────────────────────────────────────────┘
                                      │
                                      ▼
                 ┌──────────────────────────────────────────────┐
                 │ Step 3：在两侧都注册 forward hook            │
                 │   - 在每个 nn.Module 上挂钩子                │
                 │   - 把每层的输入/输出张量保存到字典           │
                 └──────────────────────────────────────────────┘
                                      │
                                      ▼
                 ┌──────────────────────────────────────────────┐
                 │ Step 4：跑 forward，收集所有中间张量          │
                 │   - reference_states[i] = ...                │
                 │   - test_states[i] = ...                     │
                 └──────────────────────────────────────────────┘
                                      │
                                      ▼
                 ┌──────────────────────────────────────────────┐
                 │ Step 5：按层比对                              │
                 │   - 计算 max_abs_error / max_rel_error       │
                 │   - 找到第一个超过阈值的层                    │
                 │   - 如果所有层都通过 → ✅ 对齐成功            │
                 └──────────────────────────────────────────────┘
                                      │
                          ┌───────────┴───────────┐
                          │                       │
                       超阈值                   全通过
                          │                       │
                          ▼                       ▼
                 ┌────────────────┐      ┌────────────────────┐
                 │ Step 6：debug  │      │ 写 PR、提 commit   │
                 │   - 看哪一层   │      └────────────────────┘
                 │     先出问题   │
                 │   - 检查权重   │
                 │     映射       │
                 │   - 检查算子   │
                 │     实现       │
                 │   - 修完重跑   │
                 └────────────────┘
                          │
                          └─── 回到 Step 4
```

> **一个关键观察**：哪一层「**先**出问题」往往就是 bug 所在。因为如果第 5 层错了，第 6 层的输入就已经是错的了，第 6 层的输出当然也错——但**第 5 层之前**所有层都对，第 5 层突然不对，那 bug 就在第 5 层（或者它的输入端、即第 4 层和第 5 层之间）。
>
> 这是「逐层对齐」最大的价值：把搜索范围从「整个模型」缩小到「一层」。

---

## 1.5 一个最小但完整的对精度例子

为了让你立刻能体会这个流程，下面是一个最小可运行的例子（完整可运行版本在 `code/01_metrics/allclose_demo.py`）：

```python
import torch
import torch.nn as nn

torch.manual_seed(0)

class TinyModel(nn.Module):
    """\u53c2\u8003\u5b9e\u73b0\uff1a\u6700\u539f\u59cb\u7684 Linear -> ReLU -> Linear\u3002"""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

class TinyModelOptimized(nn.Module):
    """\u5f85\u6d4b\u5b9e\u73b0\uff1a\u628a\u4e24\u5c42 Linear \u62fc\u6210\u4e00\u4e2a\u5927 Linear \u540e\u518d split\uff0c\u6570\u5b66\u4e0a\u7b49\u4ef7\u3002"""
    def __init__(self, ref: TinyModel):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 4)
        with torch.no_grad():
            self.fc1.weight.copy_(ref.fc1.weight)
            self.fc1.bias.copy_(ref.fc1.bias)
            self.fc2.weight.copy_(ref.fc2.weight)
            self.fc2.bias.copy_(ref.fc2.bias)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        return self.fc2(h)

ref = TinyModel().eval()
opt = TinyModelOptimized(ref).eval()

x = torch.randn(2, 8)

with torch.no_grad():
    y_ref = ref(x)
    y_opt = opt(x)

max_abs_err = (y_ref - y_opt).abs().max().item()
print(f"max_abs_error = {max_abs_err:.3e}")
print("\u662f\u5426\u5bf9\u9f50\uff1a", torch.allclose(y_ref, y_opt, atol=1e-6))
```

运行结果通常是：

```
max_abs_error = 0.000e+00
是否对齐： True
```

因为这个例子里两个实现**真的完全相同**（连参数都从 `ref` 复制过来），所以差异是 0。但真实场景下你看到的会是 `1e-7` ~ `1e-2` 不等的差异——读完下一节你就知道哪个数字算「正常」、哪个是「bug」。

---

## 1.6 本节小结

- 「对精度」 = 给同样的输入，让待测实现和参考实现的输出在容忍阈值之内一致。
- 浮点数运算几乎不可能完全相等，所以**必须有阈值**，不能用 `==`。
- 数值差异有四类来源：浮点非结合 / dtype 不同 / 算子融合 / 真实 bug，前三类合理，第四类才是要修的。
- 工作流：定参考 → 定输入 → 注册 hook → 收集中间张量 → 按层比对 → 修第一个出问题的层。

下一节我们会把「数值衡量指标」彻底讲清楚——什么是绝对误差、相对误差、`atol`、`rtol`、余弦相似度。这是后面所有比对脚本的数学基础。
