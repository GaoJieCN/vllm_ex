# 第 6.1 章：从零学懂 FlashAttention

> **本章干啥**：从 0 把 FlashAttention 讲透。**目标读者**：只学过 transformer 里 self-attention 公式的本科生。不需要你懂 GPU、CUDA、Triton、各种缩写。
>
> **读完这章你能**：
> - 自己讲清楚为什么朴素 attention 在 GPU 上慢得离谱
> - 自己推导出 online softmax 的修正因子（不查公式）
> - 看懂 FlashAttention 论文里的 Algorithm 1
> - 评估 FA 在 A100 / H100 上的性能上限
>
> **学习时长**：60~90 分钟一遍读透。

---

## 0. 阅读路线图

下面 11 节是一条线，从你已知的 attention 公式一路推到 FlashAttention 内核：

```
你会的 attention（第 1 节）
    │
    ▼
朴素实现在 GPU 上有多慢？（第 2 节）
    │
    ▼ 为啥慢？需要先了解 GPU 一点
GPU 性能速通：仓库 vs 厨房（第 3 节）
    │
    ▼ 那能不能分块？
第一直觉：直接分块行不行？（第 4 节）
    │  ⚠️ softmax 卡住了
    ▼
关键创新：online softmax（第 5 节）★ 核心
    │
    ▼ 把零件拼起来
完整 FlashAttention 算法（第 6 节）
    │
    ▼ 工业上还在迭代
v1 → v2 → v3 演进（第 7 节）
    │
    ▼ 训练怎么反传？
Backward Pass 简介（第 8 节）
    │
    ▼ 写代码时要避坑
实战陷阱（第 9 节）
    │
    ▼ 拿来即用
调参速查（第 10 节）
    │
    ▼
总结（第 11 节）
```

加 ★ 的第 5 节是本章数学高潮，建议搭配纸笔。其他节都是直接读。

---

## 1. 你已经知道的 Attention

为了对齐起点，30 秒回顾。

输入三个矩阵：

- **Q**（query）：形状 $(N, d)$，N 个 token，每个 token 一个 d 维查询向量
- **K**（key）：形状 $(N, d)$
- **V**（value）：形状 $(N, d)$

输出：

$$
O = \text{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right) V
$$

形状 $(N, d)$，跟 Q 同形。

PyTorch 三行代码就实现了：

```python
S = Q @ K.transpose(-2, -1) / math.sqrt(d)   # (N, N)，叫 "logits" 或 "scores"
P = torch.softmax(S, dim=-1)                 # (N, N)，叫 "attention weights"
O = P @ V                                    # (N, d)
```

中间会出现一个 $N \times N$ 的矩阵 `S`（也叫 `P`，同形）。**这个 N×N 就是后面所有故事的源头**——序列变长时它呈平方爆炸。

---

## 2. 朴素 Attention 在 GPU 上多慢？—— 用具体数字感受

抽象地说"O(N²) 慢"很难有体感。我们用一个**真实尺寸**算个账。

设 N = 8192（4K 上下文的双向）、d = 128（典型 head 维度）、用 fp16（半精度）：

| 中间矩阵 | 形状 | 元素数 | 存储 | 备注 |
|---|---|---|---|---|
| `Q`、`K`、`V` 各 | (N, d) | 1M | 2 MB | 输入 |
| **`S`** = QK^T | (N, N) | **64M** | **128 MB** | ⚠️ 平方级 |
| **`P`** = softmax(S) | (N, N) | **64M** | **128 MB** | ⚠️ 平方级 |
| `O` | (N, d) | 1M | 2 MB | 输出 |

看到没？真正大的是 `S` 和 `P`，128 MB 一份。

PyTorch 的三行代码会被编译成 **三个独立的 GPU kernel**（QK^T 一个、softmax 一个、PV 一个），每个 kernel 之间的中间结果**必须经过显存（HBM）来回**。所以：

| 步骤 | 读 | 写 | 流量 |
|---|---|---|---|
| ① S = Q @ K^T | Q + K = 4 MB | **S = 128 MB** | 132 MB |
| ② P = softmax(S) | S = 128 MB | **P = 128 MB** | 256 MB |
| ③ O = P @ V | P + V = 130 MB | O = 2 MB | 132 MB |

**单个 head 的总显存流量 ≈ 520 MB**。再算上 GPT-2 / Llama 这种几十个 head 同时跑：单层 attention 一次 forward 就要搬几十个 GB。

更糟的是 **N=32K 长上下文**时：S 大小变成 $32768^2 \times 2 = 2$ **GB** 一份。直接爆显存。

---

## 3. 为啥慢？GPU 速通：仓库 vs 厨房

要理解 FlashAttention，必须先建立 **GPU 性能模型** 的两个关键事实。这一节用最少的篇幅讲清楚，没有任何术语门槛。

### 3.1 GPU 不只是"算得快"——它有存储金字塔

把 GPU 想象成一个**厨师做菜**：

| GPU 里的东西 | 比喻 | 容量 | 速度 |
|---|---|---|---|
| 主显存（HBM）| **仓库** | 巨大（80 GB）| 远、慢——跑一趟要等很久 |
| 片上 SRAM（也叫 shared memory） | **厨房台面** | 小（每个台面 ~100 KB）| 近、快——伸手就拿 |
| 寄存器 | **厨师手中的刀** | 极小（每人 ~256 个数）| 即时——已在手上 |
| 仓库到厨房的搬运 | **小推车** | — | 1.5 TB/s（A100）|
| 切菜的速度 | **厨师手快** | — | **312 万亿次/秒**（A100 fp16 + TensorCore）|

**关键事实 1**：仓库（HBM）很大，但跑一趟取数据非常慢；厨房（SRAM）很快，但很小。

### 3.2 关键事实 2：GPU 想跑满算力，必须满足 "算 / 搬比"

GPU 算得快，是相对于"它能搬多快"而言的。算个比例：

- A100 fp16 + TensorCore 算力：**312 TFLOPS**（每秒 312 万亿次浮点运算）
- A100 HBM 带宽：**1.5 TB/s**（每秒 1.5 万亿 byte）

意味着 GPU 想"吃饱算力"，**每搬 1 byte 数据至少要做 ~200 次浮点运算**。

> 这个数字（200）就叫 GPU 的 **"门槛"**。低于它，你的瓶颈是搬运（HBM 带宽）；高于它，瓶颈是算力。

### 3.3 朴素 attention 的"算 / 搬比"是多少？

回到第 2 节算的：

- 总搬运 = 520 MB ≈ 5 × 10⁸ byte
- 总计算量 = $2 N^2 d$ ≈ $1.7 \times 10^{10}$ FLOP
- **算 / 搬比 = 17 G / 0.5 G ≈ 34 FLOP/byte**

**34 远低于门槛 200 → 严重的 HBM 带宽受限**。

实测：朴素 attention 在 A100 上只能用到 **3% 的 TensorCore 算力**——97% 时间 GPU 在等仓库送数据。

### 3.4 直觉总结

> **慢的原因不是算得不够快，是搬得太多了**。每读 1 byte 数据，朴素 attention 只算 34 次乘加，但 GPU 能算 200 次。所以 GPU 大部分时间处于"等数据"状态，只跑出 3% 的算力。

要变快，必须想办法**让算 / 搬比变大**——要么搬得少，要么算得多。

---

## 4. 第一直觉：能分块吗？

学过的人马上想：矩阵乘法可以分块（把大矩阵切成小块，块对块乘）。attention 不就是两次矩阵乘 + 一个 softmax 吗？分块不就完了？

部分对，部分卡住了。

### 4.1 两个矩阵乘可以分块

`S = Q @ K^T` 和 `O = P @ V` 都是标准矩阵乘，可以切块算。这部分没问题。

### 4.2 卡在中间的 softmax

但中间夹着 `softmax(S, dim=-1)`——**对每一行做归约**：

$$
P_{i,j} = \frac{e^{S_{i,j} - m_i}}{\sum_k e^{S_{i,k} - m_i}}, \quad m_i = \max_k S_{i,k}
$$

要算 $P_{i,j}$，分母需要这一行**所有 N 个元素**的和、分子的修正项需要这一行**所有 N 个元素**的最大值。

也就是说：**这一行 N 个 S 元素必须先全算完**，才能算 softmax。这就强制把 S 整个写到显存里。**回到了朴素方案的老路**。

### 4.3 出路只有一个：让 softmax 也变成"流式"

如果 softmax 能像求和一样"边来边累加"——每来一段就把它的贡献加到一个**运行中的状态**上，最后统一收尾——那 attention 三步就能融合成**一个 kernel**：算到哪、累加到哪，**全程不写 N×N 的 S 到显存**。

这件事真的能做到。下一节讲它的数学。

---

## 5. 关键创新：online softmax（核心 ★）

这一节是本章数学高潮。建议**拿张纸边看边写**。读完这一节，FlashAttention 的所有"为什么对"就都通了。

### 5.1 起点：safe softmax（减最大值）

直接照公式 $y_i = e^{x_i} / \sum_j e^{x_j}$ 写代码会爆。原因：

| 类型 | $\log(\max)$ | x 超过这个值 $e^x$ 就溢出 |
|---|---|---|
| fp32 | ~88 | x > 88 |
| fp16 | ~11.1 | x > 11.1 |

LLM 的 attention logits 经常 \|x\| > 20，fp16 直接 inf → NaN。

**修法**：减去最大值。利用恒等式 $\text{softmax}(x) = \text{softmax}(x - c)$ 对任意常数 c 成立，选 $c = m = \max_j x_j$：

$$
y_i = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}
$$

减完所有 $x_i - m \le 0$，$e^{x_i - m} \in (0, 1]$ —— **绝对不溢出**。这叫 **safe softmax**，是后面所有变体的基础。

### 5.2 关键问题：能不能分两段算 softmax？

把数据切两段：$x = [x^{(1)} \;|\; x^{(2)}]$。各自算块内的 max 和归一化常数：

$$
\begin{aligned}
m^{(1)} &= \max_j x^{(1)}_j, \quad l^{(1)} = \sum_j e^{x^{(1)}_j - m^{(1)}} \\
m^{(2)} &= \max_j x^{(2)}_j, \quad l^{(2)} = \sum_j e^{x^{(2)}_j - m^{(2)}}
\end{aligned}
$$

**目标**：用 $m^{(1)}, l^{(1)}, m^{(2)}, l^{(2)}$ 这四个量，反算出"全局 softmax"该有的 $m$ 和 $l$。

### 5.3 推导：合并两段的 m 和 l

**全局 max** 显然：

$$
m = \max(m^{(1)}, m^{(2)})
$$

**全局 l** 怎么算？我们要的是 $l = \sum_j e^{x_j - m}$（所有 j 加起来，用全局 m）：

$$
l = \sum_{j \in 1} e^{x_j - m} + \sum_{j \in 2} e^{x_j - m}
$$

**关键技巧**：把每一项配凑出对应的块内 $m^{(k)}$。利用 $e^{x_j - m} = e^{x_j - m^{(k)}} \cdot e^{m^{(k)} - m}$：

$$
l = e^{m^{(1)} - m} \underbrace{\sum_{j \in 1} e^{x_j - m^{(1)}}}_{= l^{(1)}} + e^{m^{(2)} - m} \underbrace{\sum_{j \in 2} e^{x_j - m^{(2)}}}_{= l^{(2)}}
$$

所以：

$$
\boxed{\;l = \underbrace{e^{m^{(1)} - m}}_{\alpha} \cdot l^{(1)} \;+\; \underbrace{e^{m^{(2)} - m}}_{\beta} \cdot l^{(2)}\;}
$$

**这就是 FA 论文里的"修正因子" α 和 β！**

直观理解：$l^{(1)}$ 是用块内 $m^{(1)}$ 算的，比真实的（用 $m$ 算的）要"大"一点（因为减得不够），所以要乘个 $e^{m^{(1)} - m} \le 1$ 修正回来。

### 5.4 推广到 N 段：online softmax

把"两段"推广到"N 段流式来"。维护两个**运行中**的状态：

```
m  ← 迄今所有 x 的最大值（运行 max）
l  ← 迄今所有 e^{x - m} 之和（运行 normalizer）
```

来一个新段 j（它内部已经算好了 $m^{(j)}, l^{(j)}$）：

$$
\begin{aligned}
m_\text{new} &= \max(m_\text{old}, m^{(j)}) \\
l_\text{new} &= e^{m_\text{old} - m_\text{new}} \cdot l_\text{old} + e^{m^{(j)} - m_\text{new}} \cdot l^{(j)}
\end{aligned}
$$

**就这两行**。每来一段更新一次。

### 5.5 严格证明这等价于一次性算

数学归纳法。

- **基础**（N=1）：显然。
- **归纳**：假设处理完前 j 段后 $l_\text{old} = \sum_{k=1}^{j} e^{x_k - m_\text{old}}$，$m_\text{old} = \max_{k=1}^{j} x_k$。来第 j+1 段后用上面公式更新：
  $$
  l_\text{new} = e^{m_\text{old} - m_\text{new}} l_\text{old} + e^{m^{(j+1)} - m_\text{new}} l^{(j+1)}
  $$
  把 $l_\text{old}$、$l^{(j+1)}$ 展开（每一项乘进去）：
  $$
  = \sum_{k=1}^{j} e^{x_k - m_\text{new}} + \sum_{k \in j+1} e^{x_k - m_\text{new}} = \sum_{k=1}^{j+1} e^{x_k - m_\text{new}}
  $$
  正是定义。✓

**所以 online 版与一次性算严格相等**，跟切几段、什么时候碰到全局最大值都无关。

### 5.6 加上 V 累加：完整的 online attention

attention 不只算 softmax，还要把 P 跟 V 加权。我们要的最终量：

$$
O = \sum_j P_j V_j = \frac{1}{l} \sum_j e^{x_j - m} V_j
$$

定义 **acc**：

$$
\text{acc} \;=\; \sum_j e^{x_j - m} V_j
$$

它叫 **"未归一化的加权 V 之和"**——意思就是"用还没除以 l 的权重，把 V 们加起来"。最终 $O = \text{acc} / l$。

acc 的递推（推导和 l 一模一样，都是修正因子）：

$$
\boxed{\;\text{acc}_\text{new} = e^{m_\text{old} - m_\text{new}} \cdot \text{acc}_\text{old} + e^{m^{(j)} - m_\text{new}} \cdot (P^{(j)} V^{(j)})\;}
$$

其中 $P^{(j)} V^{(j)}$ 是用块内 m^(j) 算的局部加权和。

### 5.7 三个状态量速查

| 状态量 | 含义 | 来一新段的更新 |
|---|---|---|
| `m` | 运行最大值 | $m \leftarrow \max(m, m^{(j)})$ |
| `l` | 运行归一化常数 | $l \leftarrow \alpha l + \beta l^{(j)}$ |
| `acc` | 未归一化加权 V 和 | $\text{acc} \leftarrow \alpha \text{acc} + \beta (P^{(j)} V^{(j)})$ |
| **最终** | $O = \text{acc} / l$ | |

α 和 β 都是 $e^{m_? - m_\text{new}}$ 的形式，**前提保证 ≤ 1**，数值稳定。

### 5.8 为什么 acc 选"未归一化"而不是直接维护 O？

直觉：acc 看起来怪怪的，为啥不直接每步维护 $O = \text{acc} / l$？

因为 **l 在循环过程中一直在变**。如果每来一段都做 $O / l_\text{old} \to O \cdot l_\text{old} / l_\text{new}$，操作变多、误差累积；维护未归一化的 acc，**循环里只有加法和乘法、没有除法**，最后一次性除即可。这叫 **延迟归一化（delayed normalization）**。

---

## 6. 完整 FlashAttention 算法

把上面所有零件拼起来。一个 GPU program 处理 Q 的一个块（连续 BLOCK_M 个 token）：

```python
# === 准备 ===
load Q_block  to SRAM            # 1 个 Q 块（BLOCK_M, d）
init m   = -inf  (BLOCK_M,)      # 运行 max
init l   = 0     (BLOCK_M,)      # 运行 normalizer
init acc = 0     (BLOCK_M, d)    # 运行加权 V 和

# === 主循环：扫一遍所有 K/V ===
for kv_block in range(0, N, BLOCK_N):
    load K_j, V_j to SRAM        # 1 对 K/V 块（BLOCK_N, d）

    # 步 1：算 partial scores（在 SRAM 里！）
    S_j = Q_block @ K_j^T / sqrt(d)              # (BLOCK_M, BLOCK_N)

    # 步 2：online softmax 更新
    m_j   = row_max(S_j)                         # (BLOCK_M,)
    m_new = max(m, m_j)                          # (BLOCK_M,)
    α = exp(m   - m_new)
    β = exp(m_j - m_new)
    P_j = exp(S_j - m_j[:, None])                # (BLOCK_M, BLOCK_N)，未归一化
    l   = α * l   + β * sum(P_j, axis=1)         # (BLOCK_M,)
    acc = α * acc + β * (P_j @ V_j)              # (BLOCK_M, d)
    m   = m_new

# === 收尾：归一化、写出 ===
O_block = acc / l[:, None]                       # (BLOCK_M, d)
store O_block to HBM
```

**核心观察**：

1. **S_j 只在 SRAM 里短暂出现**（BLOCK_M × BLOCK_N），算完拿去更新 m/l/acc 就丢弃，**永远不写显存**。
2. **完整的 N×N 矩阵 S 从未在显存里整体存在过**——这就是 "不实例化 S" 的意思。
3. **m、l、acc 三个状态量都很小**，全程在寄存器里跑。

### 6.1 代价分析：算账胜利

回到第 2 节那个朴素方案 520 MB 的例子（N=8192, d=128, fp16）。FlashAttention 现在要搬什么？

| 数据 | 从 HBM 读 | 备注 |
|---|---|---|
| Q | N · d × 2 byte = 2 MB | 每个 Q 块只在外层加载一次 |
| K | 2 MB | 每对 K/V 块在内层加载一次，扫完一遍 |
| V | 2 MB | 同上 |
| O 写回 | 2 MB | 一次写完 |
| **S** | **0** | ← 不存在显存里！ |
| **P** | **0** | ← 同上 |

总 HBM 流量 ≈ **8 MB**，对比朴素的 520 MB → **节省 65 倍**。

**算 / 搬比** 重新计算：

- 计算量 ≈ $2N^2d$ ≈ 17 G FLOP（不变）
- 搬运 ≈ 8 MB
- **算 / 搬比 ≈ 2200 FLOP/byte**

**2200 ≫ 门槛 200 → 算力受限**！TensorCore 终于能吃饱。FlashAttention 论文实测：长序列上比朴素 attention 快 **5~10 倍**，且显存占用从 O(N²) 降到 O(N)。

### 6.2 显存占用从 O(N²) 降到 O(N)

朴素方案要存 N×N 的 S 和 P，1024 长度 batch=32 head=32 已经 130 GB。FA 只需要存：

- O：N × d
- m, l：N × 1（每行一个标量）

总 O(N · d)，跟序列长度成线性。这就是为什么 FA 之后，长上下文模型才变得可行。

---

## 7. 工业演进：v1 → v2 → v3

FlashAttention 已经迭代到第三代，每代解决前一代的痛点。

### 7.1 v1（2022 NeurIPS）

第 6 节描述的就是 v1。**外层循环是 K/V 块（j），内层是 Q 块（i）**。

**问题**：不同 Q 块（i）共享同一个 K/V 块的加载，但**每个 Q 块各自维护一份 (m_i, l_i, acc_i)**。这些状态量需要写回显存（外层循环切到下一个 j 时还要继续累加）。**长序列下状态量的反复读写又成了新瓶颈**。

### 7.2 v2（2023，作者 Tri Dao）：把 outer/inner 反过来

把循环顺序交换：**外层是 Q 块（i），内层是 K/V 块（j）**。一个 program 完整处理一个 Q 块（包括它的全部 K/V 内层循环）。

| 维度 | v1 | v2 |
|---|---|---|
| `m_i, l_i, acc_i` 存哪 | HBM | **寄存器**（program 内自洽）|
| program 间是否要同步 | 要 | **不要**（每个 i 独立）|
| Causal mask（j > i 跳过）| 不容易 | **容易**（一个 program 一个 i）|
| 长序列性能 | 状态量 HBM 流量随 N² 增长 | 线性 |

**还顺手做的工程优化**：

1. **减少非 matmul 操作**：所有除法推迟到循环结束。
2. **causal mask 跳过整块**：j_block > i_block 时整块跳过。
3. **warp 间分工更精细**：softmax 归约用 warp shuffle 代替 shared memory。

**实测**：A100 上比 v1 快约 **2 倍**。

### 7.3 v3（2024，Hopper-only）

H100 GPU 引入了几个新硬件特性，v3 把它们用满：

| H100 新特性 | v3 怎么用 |
|---|---|
| **TMA**（Tensor Memory Accelerator）| 异步搬运 K/V 块，搬运和计算完全并行 |
| **Warp specialization** | warps 分两组：搬运组 + 计算组 |
| **WGMMA**（Warp Group Matrix Multiply Accumulate）| 一条指令做 64x256x16 的 GEMM |
| **fp8 算力** | 端到端 fp8 attention |

**实测**：v3 在 H100 上跑到 ~75% 算力（v2 在 H100 上只到 35%）。

### 7.4 一图对照

| | v1 (2022) | v2 (2023) | v3 (2024) |
|---|---|---|---|
| 主要平台 | A100 | A100 | **H100** |
| 外层循环 | K/V (j) | **Q (i)** | Q (i) |
| 状态量存哪 | HBM | 寄存器 | 寄存器 |
| 异步搬运 | cp.async | cp.async | **TMA** |
| MMA 粒度 | 16x16x16 | 16x16x16 | **64x256x16 (WGMMA)** |
| fp8 | ❌ | ❌ | ✅ |
| 实测算力利用率 | 25%~40% | 50%~70% | 75%~85% |

> **vLLM 用的是哪个？** 主流走第三方库 `flash_attn`，库内部 v2 设计、H100 上自动切到 v3 内核。vLLM 自己写的 Triton 版本是 v2 风格 + 适配 PagedAttention。

---

## 8. Backward Pass 简介：怎么不存 N×N 的 P 还能反传？

训练时还要算梯度 dQ、dK、dV。反向传播是 FA 又一个精巧的设计——**这一节给个直觉**，不写完整公式（公式留到正式做训练 kernel 时再查）。

### 8.1 朴素反传的痛苦

反传需要前向时算的中间矩阵 P（N×N）。如果硬存，又回到 O(N²) 显存爆炸。

### 8.2 FA 的妙招：只存两样东西

前向跑完只在显存留下：

| 量 | shape | 含义 |
|---|---|---|
| `O` | (N, d) | 输出 |
| `L`（logsumexp）| (N,) | $L_i = m_i + \log(l_i)$，每行一个标量 |

`L` 占 N 个 float（几 MB），跟 N² 完全不可同日而语。

### 8.3 反向时通过"重计算"恢复 P

反向也走分块循环。在每个块里：

1. 重新加载 Q 块、K 块（成本可控，跟前向同量级）
2. 重算 $S^{(j)} = Q K^{(j)\top} / \sqrt{d}$
3. **关键**：用前向存的 `L` 直接算回 $P$，不需要再做 softmax：
   $$
   P^{(j)}_i = \exp(S^{(j)}_i - L_i)
   $$
   因为 $L = m + \log l$，所以 $\exp(S - L) = \exp(S - m) / l = P$。

### 8.4 重计算到底亏不亏？

直觉上"多算一遍"很亏，但实测**不亏，反而快 4~6 倍**。原因：

- 多算的算力是 fp16 + TensorCore 的高算力，便宜
- 省下的是 N² 量级的 HBM 访问，昂贵

这就是经典的"用算力换带宽"思路，在 GPU 上几乎永远是对的。

---

## 9. 实战陷阱（避坑清单）

如果你要自己写或改 FA kernel，下面这些坑必踩。按重要性排序。

### 9.1 减最大值是必须的，不是可选

fp16 下 `exp(x)` 在 x > 11.1 就溢出（看 5.1）。LLM logits 经常 |x| > 20。**所有 FA 实现里 m 都用 fp32 算**，减完后 exp 也保证 ≤ 1。

### 9.2 累加（acc, l）必须用 fp32

- 块内的 `Q @ K^T`：fp16 输入 + fp32 累加（TensorCore 原生支持）
- 跨块累加的 acc：BLOCK_N 次累加可达 1e3 量级，fp16 损失精度

实践：所有 Triton FA kernel 里 `acc` 写 `tl.float32`，**只在最后写回时 cast 回 fp16/bf16**。

### 9.3 padding 行的 NaN 陷阱

如果一个 Q 行的所有 K 都被 mask（比如 batch 里这条序列已经结束的 padding），那 m 永远是 -inf、l 永远是 0：

$$
O = \text{acc} / l = 0 / 0 = \text{NaN}
$$

会污染整个 batch 的反向传播。修法：

```python
o = tl.where(l > 0, acc / l, 0.0)
L = tl.where(l > 0, m + tl.log(l), -float('inf'))
```

vLLM 的 `kernel_unified_attention_2d` 专门有这段处理。

### 9.4 mask 写 -inf 还是 -1e4？

| 写法 | 优点 | 缺点 |
|---|---|---|
| `mask = -inf` | 严格归零 | 配合不当会出 NaN |
| `mask = -1e4` | 不出 NaN | 严格说有 1e-4347 量级误差，但 fp16 表示不出，等价 0 |

**推荐**：用 `-inf` + 上面的 `tl.where` 兜底。

### 9.5 BLOCK_K（head_dim 方向）的处理

这个最容易被忽略。head_dim 通常是 64 / 128 / 256，**这个维度通常不切块**——一次性把整个 d 维当成 inner-product 维度。原因：

1. d 不大（≤ 256），全装进 SRAM 没压力
2. 切块会增加循环开销

如果 d 特别大（比如 d=1024 的实验性模型），才会沿 d 切。

---

## 10. 调参速查（直接拿来用）

第 9 章会讲 autotune 自动搜索。本节给"懒人开箱即用"的经验值。

### 10.1 主参数及含义

| 参数 | 含义 | 备选值 |
|---|---|---|
| `BLOCK_M` | 一个 program 处理多少 Q 行 | 16, 32, 64, 128 |
| `BLOCK_N` | 内层一次加载多少 K/V 行 | 16, 32, 64, 128 |
| `num_warps` | 一个 program 用多少 warp（每 warp 32 线程）| 4, 8 |
| `num_stages` | 软件流水深度（异步加载几级缓冲）| 2, 3, 4 |

### 10.2 平台 × head_dim 推荐配置（fp16 inference）

| 平台 | head_dim | BLOCK_M | BLOCK_N | num_warps | num_stages |
|---|---|---|---|---|---|
| A100 | 64 | 128 | 64 | 4 | 3 |
| A100 | 128 | 128 | 64 | 4 | 3 |
| A100 | 256 | 64 | 32 | 4 | 2 |
| H100 | 64 | 128 | 128 | 8 | 3 |
| H100 | 128 | 128 | 128 | 8 | 3 |
| H100 | 256 | 128 | 64 | 8 | 2 |
| RTX 4090 | 128 | 64 | 64 | 4 | 2 |

> 训练（带 backward）时 BLOCK_M、BLOCK_N 各减半（因为反向需要更多寄存器）。

### 10.3 调参三步走

1. **先选 BLOCK_M**：常见 64 或 128，让 BLOCK_M × num_warps × 32 能整除 head_dim。
2. **再试 BLOCK_N**：从 64 起步。如果编译报错（SRAM 不够），降到 32；如果 SM 占用率 < 50%，也降。
3. **`num_warps`**：BLOCK_M × BLOCK_N ≥ 64×64 时用 8，否则 4。
4. **`num_stages`**：head_dim ≤ 128 用 3；≥ 256 用 2。

### 10.4 用 `triton.autotune` 自动选

```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 64,  'BLOCK_N': 64},  num_warps=4, num_stages=3),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64},  num_warps=4, num_stages=3),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 128}, num_warps=8, num_stages=3),
    ],
    key=['N', 'd'],   # 形状不同时分别 cache 最优
)
@triton.jit
def flash_attention_kernel(...): ...
```

第一次跑会把所有 config 都跑一遍挑最快的；之后同形状直接复用。详见第 9 章。

---

## 11. 总结：你现在能做什么

读完这章你应该能：

- ✅ **解释为什么朴素 attention 在 GPU 上慢**：不是算得慢，是 N×N 的 S 反复搬运，算/搬比只有 34，远低于门槛 200。
- ✅ **自己推导 online softmax**：从 safe softmax 开始，两段拆分，发现修正因子 $\alpha = e^{m^{(1)} - m}$ 的来源；推广到 N 段，得到递推公式；用归纳法证明等价。
- ✅ **解释 FlashAttention 怎么省**：三个状态量 m、l、acc 在 SRAM 流式更新，N×N 的 S 不实例化；HBM 流量从 O(N²) 降到 O(N·d)。
- ✅ **看懂 v1 vs v2 vs v3 的演进**：v2 把循环顺序反过来让状态量留寄存器；v3 用 H100 的 TMA 和 WGMMA。
- ✅ **避坑**：fp32 累加、padding NaN 处理、mask 选择。
- ✅ **调参**：知道 BLOCK_M、BLOCK_N、num_warps 大致怎么选。

你现在可以做的事：

1. **看 FlashAttention 论文**：v1 [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)、v2 [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)、v3 [arXiv:2407.08608](https://arxiv.org/abs/2407.08608)。本章建立的概念覆盖了论文 80% 的内容。
2. **看 Triton 实现**：本教程第 6.4 节有简化版 Triton 代码，每行都对应到本章哪个公式。
3. **看 vLLM 真实代码**：第 7 章会逐段拆 vLLM 的 `kernel_unified_attention_2d`（750 行）。读完本章，你会发现里面 95% 是工程外壳，核心算法还是这五个零件：分块加载 K/V、维护 m/l/acc、修正因子 α/β、最后归一化、padding 兜底。

下一章正式打开 vLLM 源码。
