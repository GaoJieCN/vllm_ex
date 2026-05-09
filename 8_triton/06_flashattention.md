# 第 6 章：重头戏 —— FlashAttention 的 Triton 实现

> **本章干什么**：把前面五章学到的工具一次性用上，写出 LLM 推理里最关键的算子之一 —— FlashAttention。这章是整个教程的"高潮"：你会看到 **online softmax（在线 softmax）** 这一关键 trick 是怎么把 attention 的访存量从 O(N²) 砍到 O(N) 的，以及为什么 vLLM 里所有的 attention 后端本质上都是这套 idea 的变种。
>
> 本章节内容：
>
> - 6.1：先回顾自注意力（self-attention）的公式，看清"朴素实现"为什么慢。
> - 6.2：FlashAttention 的核心思想：分块加载 + 在线 softmax。
> - 6.3：在线 softmax 的数学推导（用最朴素的方式写一遍，让你看清"为什么"）。
> - 6.4：Triton 实现：grid 设计、kernel 主体、源码逐段讲解。
> - 6.5：把这章讲的"通用 FlashAttention"和"vLLM 里的 PagedAttention 版"做差异比对，预告第 7 章。

---

## 6.1 自注意力公式与朴素实现的代价

> 自注意力（Self-Attention）一句话回顾：每一个 token 都用自己的"查询向量 Q"去问"序列里所有 token 的键 K"哪个最相关，按相关度对各 token 的"值 V"做加权平均。

公式：

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)\,V
$$

shape：

- $Q \in \mathbb{R}^{N \times d}$（N 个 token，每个 token 一个 d 维 query 向量）
- $K, V \in \mathbb{R}^{N \times d}$
- $QK^\top \in \mathbb{R}^{N \times N}$ ── 这就是 **N×N 的注意力得分矩阵 S**

朴素实现（PyTorch 一行）：

```python
S = Q @ K.transpose(-2, -1) / math.sqrt(d)   # (N, N)
P = torch.softmax(S, dim=-1)                  # (N, N)
O = P @ V                                     # (N, d)
```

**代价分析**：

- 中间矩阵 `S` 的形状是 `N × N`，N = 序列长度。当 N = 8192 时，`S` 是 8192 × 8192 = **64M 个元素**，单个 head 用 fp16 存就要 128 MB。
- 朴素实现得**把 S 写进 HBM、再读出来做 softmax、再读 V 做最后的乘法**。HBM 反复搬运是真正的瓶颈。
- 显存占用是 $O(N^2)$，N 长一点就直接爆显存。

> **FlashAttention 论文的关键观察**：完整的 N×N 矩阵 `S` 我们其实**根本不需要存在 HBM 里**。我们只关心 `P @ V` 这个最终的 O，能不能"边算边累加、不留下完整的 S"？答案是 —— 能，靠 online softmax。

---

## 6.2 FlashAttention 的核心思想

> **本节目标**：让你**不看 6.3 的公式**就能理解"FlashAttention 为什么快、怎么快的"。读完这一节再去看 6.3 的数学推导，就只是"补全细节"。

### 6.2.1 朴素 attention 慢在哪？—— 三趟"HBM 来回马拉松"

回看 6.1 节的 PyTorch 三行代码：

```python
S = Q @ K.transpose(-2, -1) / math.sqrt(d)   # 步骤 ①
P = torch.softmax(S, dim=-1)                 # 步骤 ②
O = P @ V                                    # 步骤 ③
```

PyTorch 的"组合算子"风格意味着这三步**是三个独立的 GPU kernel**，每个 kernel 之间的中间结果**必须经过 HBM 来回**。我们用 N=8192、d=128 的真实尺寸跑一遍流程：

| 步骤 | 干啥 | 从 HBM 读 | 写回 HBM | 实际数据量 (fp16) |
|---|---|---|---|---|
| ① 算 S | Q @ K^T | Q (N·d) + K (N·d) = 4 MB | **S (N·N) = 128 MB** | 写 128 MB |
| ② softmax | 行级 softmax | S (N·N) = 128 MB | **P (N·N) = 128 MB** | 读 128 MB + 写 128 MB |
| ③ 算 O | P @ V | P (N·N) + V (N·d) = 130 MB | O (N·d) = 2 MB | 读 130 MB |

总 HBM 流量 ≈ **520 MB**（一个 head！），其中绝大多数是那个 N×N 的中间矩阵 S 反复被搬来搬去。

回到 5.1 章学到的 **"算 / 搬比"**：

- 总计算量 = $2 N^2 d + 5 N^2$（GEMM + softmax 的指数和归一化）≈ $2 N^2 d$ ≈ **17 G FLOP**
- 总搬运量 = **520 MB ≈ 0.5 G byte**
- 算 / 搬比 = 17 / 0.5 ≈ **34 FLOP/byte**

> 等等？34 看起来不算太低啊？跨过了 A100 fp16 + TC 的门槛了吗？
>
> A100 fp16 + TC(TensorCore) 的算力是 **312 TFLOPS**，HBM 带宽 1.55 TB/s，门槛 = 312 / 1.55 ≈ **200 FLOP/byte**。
>
> **34 ≪ 200 → 严重 HBM 受限**。FlashAttention 论文的实测：朴素 attention 在 A100 上只能用到约 **3% 的 TC 算力**。

更糟的是：

- N=8192 时 S 已经 128 MB，N=32K 时 S 是 **2 GB**——大模型推理碰到长 context 直接爆显存。
- N×N 这一项**随序列长度平方增长**，所以序列越长，朴素 attention 越拉胯。

---

### 6.2.2 第一直觉：能不能直接照搬 5 章 matmul 的分块？

attention 本质上就是 **两次矩阵乘 + 一个 softmax**。第 5 章已经证明矩阵乘分块能从 0.5 干到 32，那直接照搬不就完了？

**两个矩阵乘部分确实可以**：

- 步骤 ① `Q @ K^T`：把 Q、K 都切成块，块对块乘 → 没问题。
- 步骤 ③ `P @ V`：同理。

**但中间夹着的 softmax 是个大麻烦**：

```
S = Q @ K^T          ← 第 5 章方法可以分块算
softmax(S, dim=-1)    ← ⚠️ 在这里卡住了
P @ V                 ← 第 5 章方法可以分块算
```

softmax 是**行级归约**：要算 $P[i, j] = e^{S[i, j] - m_i} / l_i$，必须先知道 **该行所有 N 个元素的最大值 $m_i$ 和归一化常数 $l_i$**。

也就是说：

> 想做 softmax，**这一行 N 个 S 元素必须先全算出来**。这就强迫你把整个 S 写到一个地方（HBM），等行算完再回头读它做 softmax——回到了朴素方案的老路。

**直接套 5 章分块法行不通**。我们需要一个新办法：让 softmax 也能"流式增量"算，不依赖"先看完一整行"。

---

### 6.2.3 FlashAttention 的关键洞察：让 softmax 也变成"流式"的

如果 softmax 能像求和一样"边来边累加"，那 attention 三步就能彻底融合成**一个 kernel**：每读一对 K/V 块，立刻把它的贡献增量地累加到最终的 O 上，**全程不写 N×N 的 S 到 HBM**。

这件事真的能做到，靠的是一个数学技巧叫 **online softmax（在线 softmax）**——它把 softmax 改写成"维护三个状态变量、每来一个新块就更新一下"的形式：

| 状态变量 | 含义（每个 Q 行各持一份） |
|---|---|
| `m` | 迄今为止见过的最大 S 值（"运行最大值"） |
| `l` | 迄今为止 $\sum e^{S - m}$（"运行归一化常数"） |
| `acc` | 迄今为止"未归一化的加权 V 之和"（最后除以 `l` 就是 O） |

#### "未归一化的加权 V 之和" 是什么意思？用一个 3-token 小例子看清楚

attention 的最终输出是 **"对所有 V 做加权平均"**：

$$
O[i] = \sum_j P_{i,j} \cdot V[j], \quad \text{其中} \;\; P_{i,j} = \frac{e^{S_{i,j} - m_i}}{l_i}, \;\; \sum_j P_{i,j} = 1
$$

把 $P$ 写开：

$$
O[i] = \frac{1}{l_i} \cdot \underbrace{\sum_j e^{S_{i,j} - m_i} \cdot V[j]}_{\text{这就是 acc}}
$$

也就是 **$O = \text{acc} / l$**。下面用一个 3 个 token 的小例子直观感受。

设算出来的 $S - m = -1,\; 0,\; -0.5$，则：

**步骤 1：算"未归一化权重"**

$$
e^{-1},\; e^{0},\; e^{-0.5} \;=\; 0.368,\; 1,\; 0.607
$$

这些权重**加起来 = 1.975**，不等于 1。这就是"未归一化"的含义。把这个 1.975 记下来叫它 `l`。

**步骤 2：用"未归一化权重"对 V 求加权和**

$$
\text{acc} = 0.368 \cdot V[0] + 1 \cdot V[1] + 0.607 \cdot V[2]
$$

这就是 **"未归一化的加权 V 之和"**——名字虽长，意思就是：**用还没除以 `l` 的权重，把 V 们加起来。**

**步骤 3：最后除以 `l` 才是真正的 O**

$$
O = \text{acc} / l = \text{acc} / 1.975
$$

展开后 = $0.186 \cdot V[0] + 0.506 \cdot V[1] + 0.307 \cdot V[2]$，权重和 $0.186 + 0.506 + 0.307 = 1$ ——归一化完成。

#### "归一化 / 未归一化" 一图对照

| 状态 | 权重的形式 | 权重和 | 用它算出来叫什么 |
|---|---|---|---|
| **未归一化** | $e^{S-m}$（还没除以 `l`） | = `l`（不等于 1）| **acc**（FlashAttention 内部状态）|
| **归一化** | $P = e^{S-m} / l$（已经除过 `l`） | = 1 | **O**（最终 attention 输出）|

二者只差一个除法 `O = acc / l`。

#### 为什么 FlashAttention 选择维护"未归一化的 acc"，而不是直接维护 O？

因为 `l` 在循环过程中一直在变（每来新块都要更新）：

- 如果你直接维护已归一化的 O（即 `acc / l_old`），新块来时要先**撤销旧除法（乘回 `l_old`）**、累加、**再除新的 `l_new`** —— 操作多、误差也累积。
- 如果维护未归一化的 acc，每次新块来只做 `acc = α * acc + β * exp(S_j - m_j) @ V_j` —— **只有加法和乘法，没有除法**。
- 等所有块跑完了，**最后一次性 `O = acc / l`** 即可。

> 这个技巧叫 **延迟归一化（delayed normalization）**：把那个除法推迟到最后一刻。这是 FlashAttention 减少 SRAM 内除法次数、提高数值稳定性的关键设计。

---

每来一个新 K/V 块：

1. 算这一块的 S 子矩阵（只有 BLOCK_M × BLOCK_N 大）。
2. 看看这一块有没有更大的 max → 如果有，**用一个修正因子把过去累积的 `l`、acc 缩放一下**。
3. 把新块的贡献加到 `l` 和 acc 上。

**关键就在第 2 步那个"修正因子"**——它能让"我之前用旧 max 算的累计值"等价转成"用新 max 重新算"。这就保证了无论分多少块、什么时候碰到全局最大值，最终算出来的都是数学上完全一致的 softmax 结果。

> 数学推导和精确公式留到 6.3 节。这里你只需要相信"这件事能做、且结果跟一次性算 softmax 完全相等"。

---

### 6.2.4 把这个想法画出来：FlashAttention 的伪代码

```
每个 GPU program 处理 Q 的一个 BLOCK_M 行块（一组 query token），干这件事：

  ┌─ 准备 ────────────────────────────────────────────┐
  │ 加载 Q_block 到 SRAM                              │
  │ 初始化 m = -inf, l = 0, acc = 0                   │
  └───────────────────────────────────────────────────┘

  ┌─ 内层循环：扫一遍所有 K/V 块 ────────────────────────┐
  │ for kv_block in range(0, N, BLOCK_N):             │
  │     加载 K_j、V_j 到 SRAM                         │
  │                                                   │
  │     S_j = Q_block @ K_j^T / sqrt(d)               │
  │           ↑ 只是 BLOCK_M × BLOCK_N，全程在 SRAM   │
  │                                                   │
  │     m_j = row_max(S_j)                            │
  │     m_new = max(m, m_j)                           │
  │     用修正因子 αβ 更新 m, l, acc:                 │
  │       l   = α * l   + β * sum(exp(S_j - m_j))     │
  │       acc = α * acc + β * exp(S_j - m_j) @ V_j    │
  │     m = m_new                                     │
  └───────────────────────────────────────────────────┘

  ┌─ 收尾 ────────────────────────────────────────────┐
  │ O_block = acc / l                                 │
  │ 把 O_block 一次性写回 HBM                          │
  └───────────────────────────────────────────────────┘
```

**核心观察**：

- **$S_j$ 只在 SRAM 里短暂出现**（BLOCK_M × BLOCK_N），算完拿去更新 m/l/acc 就丢弃，**永远不写 HBM**。
- **完整的 N×N 矩阵 S 从未在 HBM 里整体存在过**——所谓"不实例化 S"就是这个意思。
- m、l、acc 这三个状态变量很小（每行 1 个 float、acc 是 BLOCK_M × d），**全程驻留在 SRAM/寄存器**。

---

### 6.2.5 算账：HBM 流量从 O(N²) 砍到 O(N·d)

还是 N=8192、d=128 的例子，假设 BLOCK_M=128、BLOCK_N=64：

| 数据 | 从 HBM 读多少 | 备注 |
|---|---|---|
| Q | N · d × 1 = 2 MB | 每个 Q 块只在外层加载一次 |
| K | N · d × 1 = 2 MB | 每对 K/V 块在内层加载一次，扫完一遍 |
| V | N · d × 1 = 2 MB | 同上 |
| O 写回 | N · d = 2 MB | 一次写完 |
| **S** | **0** | ← **不存在 HBM 里！** |
| **P** | **0** | ← 同上 |

总 HBM 流量 ≈ **8 MB**，对比朴素的 **520 MB**：

$$
\frac{520}{8} = 65 \times \;\text{HBM 节省}
$$

**算 / 搬比**重新算：

- 计算量 ≈ $2 N^2 d$ ≈ 17 G FLOP（不变）
- 搬运 ≈ 8 MB
- 算 / 搬比 = 17 G / 8 M ≈ **2200 FLOP/byte**

**2200 ≫ 200（门槛）→ 算力受限**！TC 终于能吃饱了。FlashAttention 论文的实测：在长序列上能达到朴素 attention 的 **5~10×** 加速，并且把 attention 的显存占用从 O(N²) 降到 O(N)。

---

### 6.2.6 与第 5.1 章的对应：同一个思想，换了个场景

回看 5.1 章那句话："分块加速 = 搬一次用很多次"。FlashAttention 把这个思想用在了 attention 上：

| 第 5 章 matmul 分块 | FlashAttention |
|---|---|
| 把 A、B 切块搬到 shared memory | 把 K、V 切块搬到 SRAM |
| 一对块算出 BM×BN 个 C 元素的部分和 | 一对 K/V 块更新一次 m/l/acc |
| 所有 K 块累加完成 → 写 C | 所有 K/V 块累加完成 → 归一化得到 O |
| 中间结果 acc 在寄存器，不进 HBM | 中间结果 m/l/acc + $S_j$/$P_j$ 都不进 HBM |

**FlashAttention 的特殊性**仅在于：它需要"online softmax"这个数学技巧来克服 softmax 行级归约的串行性。一旦这个技巧到位，剩下的就是**第 5 章分块 matmul 的两次套用 + 在线累加**。

---

### 6.2.7 几个术语澄清（防止后面看晕）

| 术语 | 含义 | 关联 |
|---|---|---|
| **SRAM** (Static RAM) | FlashAttention 论文里对 "shared memory + 寄存器"的统称 | = 5.1 章的"自己说了算的台面" + "厨师手里的刀" |
| **on-chip** | 待在 SM 内部不出去 | 与 HBM (off-chip) 相对 |
| **partial S** / **$S_j$** | S 的一个 BLOCK_M × BLOCK_N 子块 | 只在 SRAM 出现，算完即弃 |
| **不实例化 S** | 完整的 N × N S 矩阵从未在 HBM 整体存在 | FlashAttention 的标志性卖点 |
| **online softmax** | 把 softmax 改写成"维护 m/l 状态、增量更新"的形式 | 6.3 节详细推导 |

到这里你应该已经能在直觉上回答："为什么 FlashAttention 比朴素快"——剩下唯一一个问号是 **online softmax 的数学怎么对得上**。下一节专门攻这个。

---

## 6.3 在线 Softmax（Online Softmax）

要算一行长度为 N 的 softmax：

$$
y_i = \frac{e^{x_i - m}}{\sum_{j=1}^{N} e^{x_j - m}}, \quad m = \max_j x_j
$$

我们想做的是"分两段把它算出来"：

```
x = [x[0..B-1] | x[B..N-1]]
        块 1          块 2
```

**朴素分块**会出问题：

```
块 1 算出来:  m1 = max(x[0..B-1])
              l1 = sum_j exp(x[j] - m1) for j in [0, B)
              p1 = exp(x[i] - m1) / l1     for i in [0, B)

块 2 算出来:  m2 = max(x[B..N-1])
              l2 = ...
              p2 = ...
```

但是真正的 softmax 用的是 **全局**最大值 `m = max(m1, m2)`，不是 m1 或 m2。怎么把"用 m1 算的 p1" 和"用 m2 算的 p2" 修正成"用全局 m 算的 p"？

**关键恒等式**：

$$
\frac{e^{x_i - m_1}}{l_1} \cdot \underbrace{\frac{l_1}{l^{\text{new}}}}_{\alpha} \cdot \underbrace{e^{m_1 - m^{\text{new}}}}_{\beta} = \frac{e^{x_i - m^{\text{new}}}}{l^{\text{new}}}
$$

也就是说，**只要把"用旧 m 算的中间结果"乘上一个修正因子，就能等价于"用新 m 算的"**。

具体做法（每来一个新块都做一次更新）：

```
状态：  m   = 历史的运行最大值
        l   = 历史的运行 exp 求和
        acc = 历史的运行加权 V 累加 (这是我们最终要的 O 的 unnormalized 形式)

来一个新块 (S_j, V_j)：
  ① m_j = max(S_j 这一块的 row max)
  ② m_new = max(m, m_j)            ← 全局更新
  ③ alpha = exp(m - m_new)         ← 历史值的修正因子（≤ 1）
  ④ beta  = exp(m_j - m_new)       ← 新块的修正因子（≤ 1）
  ⑤ p = exp(S_j - m_j)             ← 用本块的 m_j 先算出来一个未归一化的 p
  ⑥ l_new = alpha * l + beta * sum(p)
  ⑦ acc   = alpha * acc + beta * (p @ V_j)    ← 这是 O 的更新
  ⑧ m = m_new, l = l_new

所有块跑完后：
  O = acc / l
```

整个过程 acc 一直保留的是 **"未归一化的加权 V 之和"**，最后再除以 l 就得到了正确的 O。**全程从未实例化完整的 S 矩阵**。这就是 FlashAttention 的精髓。

> 你只需要记住"acc 是 O 的未归一化版本，每个块来都做一次缩放与累加，最后归一化"这一句话。后面看代码时配合这句话就够了。

---

## 6.4 Triton 实现

接下来按照 ref.txt 中给的"教学版" FlashAttention 代码思路逐段讲解（**注意：vLLM 实际用的版本在第 7 章；这里是教学版**）。

### 6.4.1 Grid 设计

```
grid = (Q 在序列维度上的分块数, batch_size × num_heads)
        ↑                       ↑
        program_id(0)           program_id(1)
```

第 0 维并行：Q 的不同行块（每块大小 BLOCK_M = B_r）；不同行块的 attention 是互不依赖的。

第 1 维并行：batch 内不同序列、不同 head 的 attention 也互不依赖。

**注意**：K 和 V 是 *不沿 grid 并行*的，而是在 kernel 内部用 for 循环遍历。这是因为：

- 同一个 Q 块要跟所有的 K 块相互作用，所以 K 块的遍历必须由"同一个 program"内部完成（这样 acc / m / l 这些状态才能在该 program 内累计更新）。

### 6.4.2 Kernel 骨架

```python
@triton.jit
def flash_attention_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr,
    sm_scale,                                   # = 1/sqrt(d_k)
    # 各种 stride（略）
    n_size,                                     # = N（序列长度）
    BLOCK_M_SIZE: tl.constexpr,                 # = B_r：Q 的块大小
    BLOCK_N_SIZE: tl.constexpr,                 # = B_c：K/V 的块大小
    BLOCK_DMODEL: tl.constexpr,                 # = head_dim
):
    # ── ① 算 program 索引 ──────────────────────────────────────
    block_m_idx = tl.program_id(0)              # Q 的第几行块
    cur_batch_head_idx = tl.program_id(1)
    cur_batch_idx = cur_batch_head_idx // num_heads
    cur_head_idx = cur_batch_head_idx %  num_heads

    # ── ② 计算地址：Q 是 (batch, head, seq, dim)，要算这一个 Q 块的指针
    m_range_offs = tl.arange(0, BLOCK_M_SIZE)
    n_range_offs = tl.arange(0, BLOCK_N_SIZE)
    dhead_range_offs = tl.arange(0, BLOCK_DMODEL)
    m_offs = block_m_idx * BLOCK_M_SIZE + m_range_offs
    # 算 Q 在 HBM 中的地址（详见 ref.txt）
    q_offs = (cur_batch_idx * q_batch_stride
              + cur_head_idx * q_heads_stride
              + (m_offs[:, None] * q_seq_stride + dhead_range_offs[None, :] * q_dim_stride))
    q_ptrs = q_ptr + q_offs
    # 输出 O 的地址（跟 Q 同形）
    o_offs = (cur_batch_idx * o_batch_stride + cur_head_idx * o_heads_stride
              + m_offs[:, None] * o_seq_stride + dhead_range_offs[None, :] * o_dim_stride)
    o_ptrs = o_ptr + o_offs

    # ── ③ 加载 Q 块 ──────────────────────────────────────────
    q = tl.load(q_ptrs, mask=m_offs[:, None] < n_size, other=0.0)   # (BLOCK_M, D)

    # ── ④ 初始化在线 softmax 状态 ─────────────────────────────
    l_i = tl.zeros([BLOCK_M_SIZE], dtype=tl.float32)                # 运行 exp sum
    m_i = tl.full([BLOCK_M_SIZE], -float("inf"), dtype=tl.float32)  # 运行 max
    acc = tl.zeros([BLOCK_M_SIZE, BLOCK_DMODEL], dtype=tl.float32)  # 运行 加权 V 累加

    # ── ⑤ 沿 K/V 块循环 ─────────────────────────────────────
    for block_n_start_idx in range(0, n_size, BLOCK_N_SIZE):
        block_n_offs = block_n_start_idx + n_range_offs

        # 加载 K 块 (BLOCK_N, D)（注意一会要做转置）
        k = tl.load(k_ptrs + block_n_start_idx * k_seq_stride,
                    mask=block_n_offs[:, None] < n_size, other=0.0)

        # ── ⑥ 算 S = Q @ K^T，shape = (BLOCK_M, BLOCK_N) ─────
        qk = tl.zeros((BLOCK_M_SIZE, BLOCK_N_SIZE), dtype=tl.float32)
        qk += tl.dot(q, tl.trans(k))
        qk *= sm_scale          # 乘 1/sqrt(d_k)

        # ── ⑦ Online softmax 更新（核心！）─────────────────
        m_ij = tl.max(qk, axis=1)               # 这一块各行的 max
        m_new = tl.maximum(m_i, m_ij)           # 历史与本块的最大值
        alpha = tl.exp(m_i - m_new)             # 历史的修正因子
        beta  = tl.exp(m_ij - m_new)            # 本块的修正因子
        p = tl.exp(qk - m_ij[:, None])          # 本块的未归一化 P
        l_ij = tl.sum(p, axis=1)
        l_new = alpha * l_i + beta * l_ij

        # ── ⑧ 加载 V 块并更新 acc ─────────────────────────
        v = tl.load(v_ptrs + block_n_start_idx * v_seq_stride,
                    mask=block_n_offs[:, None] < n_size, other=0.0)
        # 等价于：acc = alpha * acc + (beta * p) @ V
        # 但要把这一切都改写成"acc 实际上是 O × l 的版本"才正确
        p_scaled = (p * beta[:, None] / l_new[:, None]).to(q.dtype)
        acc = acc * (alpha * l_i / l_new)[:, None]
        acc += tl.dot(p_scaled, v)

        # ── ⑨ 更新状态 ──────────────────────────────────
        m_i = m_new
        l_i = l_new

    # ── ⑩ 写回 O ─────────────────────────────────────────
    tl.store(o_ptrs, acc.to(o_ptr.dtype.element_ty),
             mask=m_offs[:, None] < n_size)
```

> 上面的算法实际上有一个数值上更稳的等价写法（vLLM 实际用的写法），见第 7 章。这里这一版直接对应 FlashAttention 论文公式 1 的形式，更适合教学。

### 6.4.3 几个最关键的细节

#### 细节 1：为什么要用 `tl.trans(k)`

`tl.dot(q, k)` 期望两边都是 `(M, K)` 和 `(K, N)`。我们 q 是 `(BLOCK_M, D)`、k 是 `(BLOCK_N, D)`。要想算 `q @ k^T`，得先把 k 转置成 `(D, BLOCK_N)`，所以写 `tl.trans(k)`。

> **这个转置不会真的搬数据**：`tl.trans` 是"逻辑转置"，编译器会把它跟下游的 `tl.dot` 融合成 TensorCore 上原生支持的 "B 转置矩阵乘"指令（GEMM 在 TensorCore 上有专门的 `mma.sync.aligned.m16n8k16.row.col` 这种带转置的变体）。所以 `tl.trans` 几乎免费。

#### 细节 2：`acc` 的精确语义

很多人在这里会卡住。让我们把 acc 在每一轮迭代后到底是什么写清楚。

| 时间点 | acc 的值 |
|---|---|
| 初始 | 0 |
| 处理完块 0 后 | `(beta_0 * p_0) @ V_0 / l_0`，其中 $l_0$、$m_0$ 是块 0 的 |
| 处理完块 1 后 | 等价于"用 $m_\text{new} = \max(m_0, m_1)$ 重新算的"那个累加 |
| ... | ... |
| 处理完最后一块后 | 完整的 O |

关键是：**每来新块时都要把"过去的 acc 也按新最大值重新缩放"**。这就是 `acc = acc * (alpha * l_i / l_new)[:, None]` 这一行干的事 —— 用 alpha 和 l 的比值修正 acc。

> 实际工程版本（vLLM 用的）会更优雅：把"除以 l"放到最后再做，循环里的 acc 是"未归一化的加权 V 之和"，更新规则更简洁。第 7 章你会看到这种写法。

#### 细节 3：因果 mask（causal mask）

LLM 推理是自回归的，第 i 个 token 不能看到第 j 个 token（j > i）。也就是说 `S[i, j] = -inf` 当 j > i。在 kernel 里通常这么实现：

```python
qk = tl.where(m_offs[:, None] >= block_n_offs[None, :], qk, -float("inf"))
```

这一行让所有 (m, n) 中 n > m 的位置变成 -inf，softmax 后就是 0 ── 自然实现了 causal mask。

vLLM 的实际实现里这块叫 `compute_kv_seq_mask`，能同时支持 causal、sliding window、chunked attention 等多种掩码方式（第 7 章会贴源码）。

---

## 6.5 跟 vLLM 实际版本的差异预告

到目前为止，我们的 kernel 假设：

- Q、K、V 都是连续存储的张量。
- 一条序列就是一条序列，不需要支持 batch 内不同长度。
- 没有 KV Cache 的概念。

而 vLLM 在生产环境里要做的事多得多：

| 维度 | 教学版 FlashAttention | vLLM Triton 版（第 7 章） |
|---|---|---|
| 输入布局 | `(batch, head, seq, dim)` 连续 | **变长 packed**：所有 token 拍平成一维，用 `cu_seqlens` 切分；省掉 padding |
| K/V 来源 | 一段连续显存 | **PagedAttention**：K/V 在物理上不连续，按"页"组织，要查 `block_table` |
| 一个 program 处理什么 | 一个 (batch_idx, head_idx, q_block) 三元组 | **(global_q_block_idx, kv_head_idx) 二元组**，里面再用二分查找定位 sequence |
| Causal mask | 简单 `m >= n` | 通用的 `compute_kv_seq_mask`，支持 causal / sliding window / chunked / multi-modal prefix |
| 数值精度 | acc 在 fp32 | 同上 |
| KV 量化 | 没有 | **KV Cache 量化**（FP8 per-tensor / per-token-head、INT8）都内置 |
| Softcap / ALiBi / sinks | 没有 | 都有 |

虽然 vLLM 的 kernel 看起来很吓人（接近 750 行），但**核心算法骨架还是本章的"在线 softmax + 分块加载 KV"**。第 7 章我们会把骨架抽出来，把这些花哨的扩展一一对应到本章学到的"标准动作"。

---

## 6.6 本章小结 + 思考题

**本章你学到了：**

- 朴素 attention 的访存瓶颈：N×N 的 S 矩阵反复落盘 HBM。
- FlashAttention 的核心：**分块加载 K/V + 在线 softmax**，全程不实例化 S。
- 在线 softmax 的修正公式：alpha / beta 两个修正因子让"用块内 m 算出来的中间结果"等价于"用全局 m 算"。
- Triton 实现的 grid 设计：(Q 的 seq 块) × (batch × head)。
- `tl.trans(k)`：跟 `tl.dot` 配合成"B 转置矩阵乘"，几乎零开销。
- causal mask 通过 `tl.where(...)` 注入。

**思考题：**

1. 如果不做在线 softmax，硬把整个 N × N 的 S 矩阵都算出来再做 softmax，访存量是多少？跟 FlashAttention 比慢多少倍？
2. 6.4 的 acc 更新公式 `acc = acc * (alpha * l_i / l_new)[:, None]` 跟 ref.txt 里的"公式版"（先乘 alpha 再加 beta * p @ V，最后除以 l）数学上等价吗？为什么 vLLM 选了后者？
3. 如果序列里出现 padding（即 mask 整行都是 -inf），m_new 会变成什么？会不会出 NaN？需要怎么修补？（提示：`tl.where(m_new > -inf, m_new, 0.0)`）
4. 我能不能让一个 program 处理"多个 Q 行块"以增加它的工作量？什么时候这样做更好？

下一章我们打开 vLLM 源码，把生产级的 `kernel_unified_attention_2d` 一段一段拆出来对照本章的"标准动作"。
