# 第 1 章：为什么需要 PagedAttention

## 1.1 先搞清楚什么是 KV cache

Transformer 的自回归解码（autoregressive decoding）每一步只生成一个 token，但每生成一个新 token 都要让它和"之前所有 token"做一次 attention。

回忆 attention 的计算：

\[
\text{Attn}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right) V
\]

- 你正在生成的那个 token 提供 **`q`**（一个向量，shape = `[head_size]`）
- 之前所有 token 提供它们的 **`K`、`V`**（两个矩阵，shape = `[seq_len, head_size]` 每个 head）

如果不缓存，每生成一个新 token 都要把"之前所有 token"重新过一遍 K/V projection，计算量是 `O(seq_len^2 × d)`。

**KV cache 的做法**：把每个已经处理过的 token 的 `K`、`V` 向量存下来。下一步只需要计算一个新 token 的 K/V 并 append 进去，复杂度降到 `O(seq_len × d)`。

**所以 KV cache 是显存里的一坨张量，按 token 一个个长出来。** 这就是 LLM 推理时显存爆炸的根本来源。

> 举例：LLaMA-7B，`num_layers=32`、`num_kv_heads=32`、`head_size=128`，fp16。
> 每个 token 在 KV cache 里要占：`2 (K和V) × 32 × 32 × 128 × 2 字节 = 524 KB`。
> 一条 2048 长度的序列：约 1 GB；如果你想同时跑 64 条 4K 序列：64 × 4096 × 524KB ≈ **134 GB**——单卡 A100 80GB 都装不下。

KV cache 内存效率，就是 LLM 推理服务的生死线。

---

## 1.2 传统的 KV cache 怎么存？三大痛点

在 vLLM 之前，几乎所有 LLM 推理框架（HuggingFace、FasterTransformer、DeepSpeed-Inference）都是这么干的：

> **为每条序列预先分配一段连续显存**，长度 = `max_seq_len`（推理时允许的最大长度，比如 2048 或 4096）。

像下面这样：

```
              max_seq_len = 2048 个 token 槽位
              ───────────────────────────────────►
seq_0 KV  [■■■■■■■■■■░░░░░░░░░░░░░░░░░░░░░░░░░░░░░]   实际只用了前 250 个 token
seq_1 KV  [■■■■■■■■■■■■■■■■■■■■■■■■■░░░░░░░░░░░░░░]   用了 1000 个
seq_2 KV  [■■■░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░]   只用了 50 个
```

**痛点 ①：内部碎片（internal fragmentation）**

每条序列分配的都是 `max_seq_len`，但实际生成长度往往远小于这个值。上图中那一大堆 `░` 全是浪费的显存。研究表明，业界系统 KV cache 平均利用率只有 **20% ~ 40%**。

**痛点 ②：外部碎片（external fragmentation）**

即使你想动态分配（比如增长到 256 时再扩一倍），也得申请「连续」的一大段显存。当显存被多个序列切得七零八落时，你想要 1GB 连续空间却分不出来，整体内存还剩很多但就是没法用——这就是外部碎片。

**痛点 ③：无法共享公共前缀**

线上常见情况：一个 system prompt 是 500 token，所有用户请求前面都共享这个 prompt。但因为每条序列的 KV cache 各占一段独立的连续显存，**完全相同的 K/V 也得复制 N 份**。

---

## 1.3 PagedAttention 的灵感来源：操作系统的虚拟内存

让我们换个视角看上面三个痛点：

| KV cache 现象 | 操作系统中的对应 |
|---|---|
| 每条序列要"预分配 max_seq_len 长度的连续显存" | 程序要"预分配虚拟地址空间" |
| 实际用不满，造成内部碎片 | 进程也用不满虚拟地址空间 |
| 多个序列分配后没法塞下大块，外部碎片 | 物理内存碎片 |
| 多个序列的相同 prefix 不能共享 | 多个进程的相同代码段不能共享 |

OS 是怎么解决这些问题的？**分页 + 页表 + 写时复制**。

vLLM 的发明者 Woosuk Kwon 等人就是直接把这套思想搬过来了：

- 物理内存 → **物理 KV block**（每个 block 固定容量 = `block_size` 个 token，比如 16）
- 虚拟内存 → 每条序列认为自己有"逻辑上连续"的 KV cache
- 页表 → **`block_table[seq_idx] = [物理 block 编号 0, 物理 block 编号 1, ...]`**
- 缺页分配 → 每写满一个 block 就再申请一个新的（lazy allocation）
- 共享页 → 多个序列的 block_table 里出现同一个物理 block 编号 = prefix caching

这就是 PagedAttention 的全部精髓。论文：[Efficient Memory Management for Large Language Model Serving with PagedAttention (SOSP 2023)](https://arxiv.org/abs/2309.06180)。

---

## 1.4 用一张图看 PagedAttention 解决了什么

```
传统方案：每条序列预分配 max_seq_len 的连续 KV cache
┌────────────────────────────────────────────────────────────┐
│ seq_0:  [K0, K1, K2, K3, _, _, _, _, _, _, _, _, _, _, _, _]│  浪费大量空间
│ seq_1:  [K0, K1, _, _, _, _, _, _, _, _, _, _, _, _, _, _]  │
└────────────────────────────────────────────────────────────┘

PagedAttention：把所有 KV 存进一个全局"物理 block 池"，每条序列只持有一张块表
┌─ 物理 block 池（全部连续显存，每块装 block_size 个 token）────────────┐
│  block 0: [K00 K01 K02 K03]   block 1: [K20 K21 K22 K23] ...     │
│  block 2: [K10 K11 _ _]       block 3: [free]            ...     │
└──────────────────────────────────────────────────────────────────┘

seq_0.block_table = [0, 2]    ← seq_0 的逻辑 token 0..3 在 block 0；token 4..7 在 block 2
seq_1.block_table = [1]       ← seq_1 的逻辑 token 0..3 在 block 1
```

只要"块表"对，**逻辑上连续的 K/V 在物理上完全可以乱放**。结果：

- 每条序列只在最后一个 block 内有「最多 `block_size - 1` 个 token 的浪费」（内部碎片几乎为 0）
- 没有"大段连续显存"的需求，外部碎片消失
- 共享 prefix = 让两条序列的 block_table 头部指向同一个物理 block（prefix caching）

下一章我们就来看 vLLM 是怎么实现这套机制的。
