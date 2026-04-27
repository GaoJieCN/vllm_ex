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

\[
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)\,V
\]

shape：

- \(Q \in \mathbb{R}^{N \times d}\)（N 个 token，每个 token 一个 d 维 query 向量）
- \(K, V \in \mathbb{R}^{N \times d}\)
- \(QK^\top \in \mathbb{R}^{N \times N}\) ── 这就是 **N×N 的注意力得分矩阵 S**

朴素实现（PyTorch 一行）：

```python
S = Q @ K.transpose(-2, -1) / math.sqrt(d)   # (N, N)
P = torch.softmax(S, dim=-1)                  # (N, N)
O = P @ V                                     # (N, d)
```

**代价分析**：

- 中间矩阵 `S` 的形状是 `N × N`，N = 序列长度。当 N = 8192 时，`S` 是 8192 × 8192 = **64M 个元素**，单个 head 用 fp16 存就要 128 MB。
- 朴素实现得**把 S 写进 HBM、再读出来做 softmax、再读 V 做最后的乘法**。HBM 反复搬运是真正的瓶颈。
- 显存占用是 \(O(N^2)\)，N 长一点就直接爆显存。

> **FlashAttention 论文的关键观察**：完整的 N×N 矩阵 `S` 我们其实**根本不需要存在 HBM 里**。我们只关心 `P @ V` 这个最终的 O，能不能"边算边累加、不留下完整的 S"？答案是 —— 能，靠 online softmax。

---

## 6.2 FlashAttention 的核心思想

策略一句话：

> **把 K、V 沿 N 维度切成多个块，外层循环遍历这些 K/V 块，内层每次只加载当前 K/V 块到 SRAM（片上缓存）算 partial 结果，然后把 partial 结果合并进运行中的 O。整个过程从来不实例化完整的 S 矩阵。**

```
朴素：
  Q ────────────► QK^T ────► softmax ────► P @ V ────► O
  (N×d)         (N×N)       (N×N)         (N×d)
                  ↑                          ↑
       要把 N×N 的 S 写入 HBM         要再从 HBM 读 P 和 V
       这是访存瓶颈


FlashAttention：
  for j in K/V 的每一块 (大小 B_c):
      在 SRAM 里 算 S_partial = Q @ K_j^T              （局部的 (N × B_c)）
      用 online softmax 更新 m, l, O                    （边算边合并）
  最后一步统一归一化得到 O

  全程 S 不存 HBM，只在 SRAM 里出现 (N × B_c) 这么大的 partial 矩阵
```

代价：HBM 访存量从 \(O(N^2)\) 降到 \(O(N \cdot d)\)，**当 N >> d 时可以快 10× 以上**。

但有个数学难点：**softmax 是非线性的，能"分块算 + 增量合并"吗？**

答案是：**能，但要做正确的"在线归一化"**。这就是 6.3 要讲的 online softmax。

---

## 6.3 在线 Softmax（Online Softmax）

要算一行长度为 N 的 softmax：

\[
y_i = \frac{e^{x_i - m}}{\sum_{j=1}^{N} e^{x_j - m}}, \quad m = \max_j x_j
\]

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

\[
\frac{e^{x_i - m_1}}{l_1} \cdot \underbrace{\frac{l_1}{l^{\text{new}}}}_{\alpha} \cdot \underbrace{e^{m_1 - m^{\text{new}}}}_{\beta} = \frac{e^{x_i - m^{\text{new}}}}{l^{\text{new}}}
\]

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
| 处理完块 0 后 | `(beta_0 * p_0) @ V_0 / l_0`，其中 l_0、m_0 是块 0 的 |
| 处理完块 1 后 | 等价于"用 m_new=max(m_0,m_1) 重新算的"那个累加 |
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
