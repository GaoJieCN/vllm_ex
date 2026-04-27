# 第 10 章：为什么只有 KV cache，而没有 Q cache？

> 这是一个被反复问的"听起来很傻但其实很深"的问题。
> 想清楚它，你对 attention 的理解就上了一个台阶。

## 10.1 先把 attention 的数学摆出来

回到基本公式：

\[
  \text{Attn}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right) V
\]

把它"逐行"展开：

\[
  \text{out}_i = \sum_j \frac{\exp(q_i \cdot k_j / \sqrt{d})}{\sum_{j'} \exp(q_i \cdot k_{j'} / \sqrt{d})} \cdot v_j
\]

每个 output 行（也就是每个 token 的输出）只跟"自己的那个 q_i"和**所有**的 k_j、v_j 有关。

**核心观察**：

- 行 `i` 的输出只用了 `q_i` 一次；
- 但行 `i` 用了**全部** `k_0, k_1, ..., k_{N-1}` 和 `v_0, v_1, ..., v_{N-1}`。

也就是说：

> **Q 是"瞬时消费品"——算完一行就用完；K/V 是"长期资产"——会被未来所有行反复读取。**

这才是"只 cache K/V 不 cache Q"的根。

---

## 10.2 Decoder-only（GPT/LLaMA 系列）：因果性让 Q 用完即丢

decoder-only 模型用的是 **因果 self-attention**（causal self-attention）：token `i` 只能看 token `0..i`。这意味着 attention 矩阵是下三角的：

```
         k_0  k_1  k_2  k_3  k_4 ...
q_0      ●    ·    ·    ·    ·
q_1      ●    ●    ·    ·    ·
q_2      ●    ●    ●    ·    ·
q_3      ●    ●    ●    ●    ·
q_4      ●    ●    ●    ●    ●
```

`●` 是参与计算的位置，`·` 是被 mask 掉的。

### 自回归生成时的访问模式

LLM 推理是一步一步生成 token：
- **prefill 阶段**：拿到 N 个 prompt token，一次性算出 q_0..q_{N-1} 与 k_0..k_{N-1}, v_0..v_{N-1}，得到 prompt 的 output（也用来算 prompt logprobs）；
- **decode 阶段**：每步只生成一个新 token，比如生成第 t 个：
  - 算 q_t（**只算一个**，因为只有当前 token 是新的）；
  - 算 k_t、v_t（同样只一个）；
  - attention：`q_t · [k_0, k_1, ..., k_t]`，softmax，加权 `[v_0, ..., v_t]`；
  - 输出 1 个 token。

> 关键：**生成 token t 用过 q_t 之后，还会再用到它吗？**
>
> 不会。因为 q_{t+1} 在下一步 attention 时，因果性保证它只能看 k_0..k_{t+1} —— 跟 q_t 一点关系都没有。同理 q_{t+2}, q_{t+3}, ... 都不需要 q_t。
>
> 但 k_t, v_t 在生成 token t+1, t+2, ... 时**每一步都要被读**。

### 一图说明：

```
prefill 后：       q_0 q_1 q_2 q_3 q_4   (用完丢)
                    │   │   │   │   │
                    └─→ ┴─→ ┴─→ ┴─→ ┴─→  output_0..4

decode step 1：    q_5  ←  cache 中读取 [k_0..k_4, v_0..v_4]
                    │       (它们还要在 step 2, 3, 4, ... 一直被读)
                    │       同时算 k_5, v_5 加入 cache
                    ▼
                  output_5
                  
decode step 2：    q_6  ←  cache 中读取 [k_0..k_5, v_0..v_5]
                    │       注意：q_5 已经被丢掉了，没人需要它
```

**Q 是 write-once read-once（写一次读一次），K/V 是 write-once read-many（写一次读很多次）。**

只有 read-many 的东西才值得 cache。

---

## 10.3 Encoder-Decoder（T5/BART/Whisper）：两种 attention 各看一遍

encoder-decoder 模型每一层 decoder layer（即"transformer block"，注意这里的 "block" 是模型结构上的"层"，跟前面章节里 vLLM 的 KV block / CUDA 线程块都不是一回事）通常长这样：

```
input ──► self-attn (causal) ──► cross-attn ──► FFN ──► output
                                       │
encoder_output ────────────────────────┘
```

这里**有两种** attention：decoder self-attention 和 cross-attention。我们分开看。

### 10.3.1 Decoder self-attention

和 decoder-only 完全一样：因果 self-attention，q_t 用完即丢，K/V 要 cache。

### 10.3.2 Cross-attention：Q 来自 decoder，K/V 来自 encoder

公式还是一样：

\[
  \text{Cross-Attn}(Q^{dec}, K^{enc}, V^{enc}) = \mathrm{softmax}\!\left(\frac{Q^{dec} (K^{enc})^\top}{\sqrt{d}}\right) V^{enc}
\]

但 Q 的"来源"和 K/V 的"来源"是不同的张量：

| 来源 | 在 decoding 过程中变不变？ |
|------|--------------------------|
| `Q^{dec}` | 每步都不一样（来自当前 decoder hidden state） |
| `K^{enc}, V^{enc}` | **完全不变**（encoder 一次跑完就定了，整个 decoding 过程不再动） |

这就更刺激了：

- Q 不仅是"瞬时消费品"——它在 cross-attn 里同样只用一次；
- K/V 不仅"被未来 decode 步反复读"——而且**永远不会更新**！

所以 cross-attention 的 KV cache 是 **强 cache 候选**：encoder 跑完一次，把 K^{enc}、V^{enc} 算出来，往内存一存，整个 decoding（可能几百步）反复用。

### 10.3.3 Encoder self-attention：连 KV cache 都不需要

encoder 处理输入序列时 **是一次性 forward 完整个序列**（非自回归），不存在"逐 token 生成"的过程。所以：

- 它一次算完所有 q/k/v，做完 attention 直接出结果；
- 没有"下一步"，也就不存在 cache 的必要。

> 唯一的"cache"是把 encoder 的最终输出（已经 projection 过的 K^{enc}、V^{enc}）存下来供 cross-attention 用 —— 但这不是逐 token 增长的 cache，更像是"一份固定的张量"。

### 10.3.4 整理一张表

| 架构 / Attention 类型 | Q 的访问模式 | K, V 的访问模式 | 是否 cache？ |
|-----------------------|--------------|-----------------|--------------|
| Decoder-only self-attn | 每个 token 只用 1 次 | 被未来所有 token 读 | 只 cache K/V |
| Encoder-decoder · decoder self-attn | 同上 | 同上 | 只 cache K/V |
| Encoder-decoder · cross-attn | 每个 decode 步 1 次 | **整个 decoding 过程都不变**，反复读 | 只 cache K/V（且无需更新） |
| Encoder-decoder · encoder self-attn | 一次 forward 完 | 一次 forward 完 | 都不 cache（一次性的） |

**结论**：在所有"自回归"或者"逐步消费"的场景里，Q 都是"算完即弃"，K/V 才是"被反复读取的资产"。

vLLM 的 PagedAttention 关心的就是 KV cache 的内存管理；Q 在每一步是"现算现用"，根本不存在跨步复用的问题。

---

## 10.4 算笔账：如果真的强行加上 Q cache 会怎样？

假设我们头脑发热，决定也 cache Q。先看显存：

LLaMA-7B：`num_layers=32, num_query_heads=32, num_kv_heads=32, head_size=128, fp16`。

| 量 | 每 token 占多少 |
|----|----------------|
| K cache | `num_layers × num_kv_heads × head_size × 2 byte = 32 × 32 × 128 × 2 = 256 KB` |
| V cache | 同上 = 256 KB |
| **KV cache 总** | **512 KB / token** |
| 「Q cache」 | `num_layers × num_query_heads × head_size × 2 = 32 × 32 × 128 × 2 = 256 KB` |

也就是说加上 Q cache 显存要多 **50%**。

而且这 50% 你**完全没用**：

- decode 步 t 的 attention 只需要 q_t，q_{t-1} 不会被读；
- 它写进去就一直闲置，直到请求结束被释放。

更糟糕的是 GQA / MQA 模型（见 10.6 节）下，`num_query_heads >> num_kv_heads`，Q cache 反而比 KV cache 还大！比如 LLaMA-3-70B：`num_query_heads=64, num_kv_heads=8`，Q 是 KV 的 4 倍——**强行 cache Q 会让显存占用 5 倍**，更不可接受。

---

## 10.5 边界情况：什么时候多个 Q 会一起出现？

虽然 Q 不需要"持久 cache"，但一次 forward 中可能同时算多个 q：

### 10.5.1 prefill：一次算 N 个 q

prompt 有 N 个 token，prefill 一次性算出 N 个 query，做下三角 attention，拿到 N 个输出。

但**这 N 个 q 在这一次 forward 里就用完了**——只是临时寄存在寄存器/HBM 里走完一次 attention，再也不会被引用。所以仍然不需要"跨 step 持久化"，不属于 cache。

### 10.5.2 chunked prefill：分块做 prefill

为了平衡 prefill 和 decode 的延迟，vLLM 会把长 prompt 切成几段（chunk），每个 step 处理一段：

- chunk 1 的 token 0..511：算 512 个 q + 512 个 k/v，attention 时只看到自己这 512 个 K/V；
- chunk 2 的 token 512..1023：算 512 个新 q + 512 个新 k/v，attention 时要看 token 0..1023 的 K/V（前 512 个从 cache 来）。

注意：处理 chunk 2 时，**chunk 1 的 q（token 0..511 的 q）用不到了**——因为 chunk 2 自己只关心自己输出的那 512 个 token，而 token 0..511 的输出已经在 chunk 1 那一步算完写出去了。

所以 chunked prefill 同样：**Q 一次性消耗，K/V 跨 chunk 复用**。

### 10.5.3 Speculative decoding：一次提议多个 token

speculative decoding 让一个小 draft 模型一次提议 k 个候选 token，然后 target 模型一次 forward 验证它们：

- target 模型的输入是 k 个 token，会算 k 个 q；
- attention 后得到 k 个 logits 用于验证；
- 接受的就保留，拒绝的就丢掉对应的 K/V。

这里"算 k 个 q"也只是一次 forward 内的事，不需要跨 step cache。

### 10.5.4 Beam search / Best-of-N：多分支共享 prefix

beam search 同时维护多个 hypothesis，它们共享 prompt 的 K/V，但各自走出不同的生成路径。

- 共享的部分：**prompt 的 KV cache** 可以让多个 beam 复用（这正是 PagedAttention 第 4 章里 prefix caching 的能力）；
- 各自的部分：每个 beam 自己的 decode q 仍然是用一次就丢；
- 所以仍然只 cache K/V。

---

## 10.6 顺手再看一眼：为什么会有 MQA / GQA？

理解了"K/V 是 read-many 的资产"之后，再看 MQA（Multi-Query Attention）和 GQA（Grouped-Query Attention）就秒懂：

| 方案 | K/V head 数 | Q head 数 |
|------|------------|-----------|
| 标准 MHA | num_heads | num_heads |
| MQA | 1 | num_heads |
| GQA | num_groups (例如 8) | num_heads (例如 64) |

**思路**：既然 K/V 是"反复读"的，**那就让一组 query head 共享同一组 K/V head**，这样 KV cache 容量直接缩小 `num_heads / num_kv_heads` 倍。

LLaMA-2-70B 用的就是 GQA：`num_heads=64, num_kv_heads=8`，KV cache 直接缩小 8 倍。这进一步印证了"KV cache 才是显存瓶颈"——大家想方设法压缩它，从来不会想着压缩 Q（因为 Q 根本不进 cache）。

---

## 10.7 一句话总结

> **在所有自回归 / 流式 / 多步生成 的 attention 场景里，Q 是当前步的"瞬时输入"，K/V 是过去所有步的"长期上下文"。Cache 的本质是把"被反复读"的东西存起来——只有 K/V 满足这个特征。**

把这条记牢，整个 LLM 推理优化的版图就立刻清晰了：

- vLLM PagedAttention：解决 KV cache 显存碎片；
- Prefix Caching：让相同前缀的 K/V 跨请求共享；
- GQA/MQA：让 K/V 在 head 维度被多 query head 共享；
- KV cache 量化（fp8、int4）：进一步压缩 K/V 占用；
- KV cache offload（CPU/磁盘）：超长上下文时把不常用的 K/V 搬出 HBM；

所有这些工作的对象都是 K/V。Q 不在乎，它生于 forward，死于 forward。

---

## 附：一个常见的反直觉问题

> **Q：那为什么 attention 公式里要写 `softmax(QK^T / sqrt(d))V`，把 Q 也作为矩阵？看起来和 K、V 一样啊。**

答：在「一次 forward 算 N 个 token」的视角下，Q 确实是个 `N × d` 的矩阵。但 **N 个 q 行各自独立** —— `q_i` 的计算只用到行 `i`，不会影响行 `j`。

而 **K、V 在每一行的输出里都被全用一遍**：`output_i = softmax(q_i · K^T) V`，整个 K、V 都被读了。

公式里大家"对称"出现，是因为线性代数表达方便；但 **数据流方向上 Q 是"出口"（一对一映射到 output），K/V 是"全连接的资源"** —— 这种不对称才是实际工程里要不要 cache 的依据。

---

> 看完这章，回到 [README](./README.md) 里那一系列文档，你应该对 PagedAttention 为什么是 PagedAttention 有了完全清晰的认识：
>
> - 因为只有 K/V 需要长期持有 → 才需要这么大的 cache；
> - 因为 cache 太大 → 才需要分页内存管理；
> - 因为分页 → 才能 prefix sharing、零外部碎片、近零内部碎片。
>
> 一切的起点，就是这一条不对称：**K/V 要存，Q 不用**。
