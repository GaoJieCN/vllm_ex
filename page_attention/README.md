# vLLM 的 PagedAttention 源码级深度解析

> 目标读者：计算机本科生（懂 C/C++、Python、基础线性代数与 GPU 概念即可）
>
> 目标：从「为什么要这么做」一路讲到「每个 GPU kernel（`reshape_and_cache_kernel` / `paged_attention_v1_kernel` / `paged_attention_v2_kernel` / `paged_attention_v2_reduce_kernel` / `_compute_slot_mapping_kernel`）里每一行 CUDA / Triton 在干嘛」。

---

## 这是什么？

PagedAttention 是 vLLM（[github.com/vllm-project/vllm](https://github.com/vllm-project/vllm)）能把 LLM 推理吞吐做到比 HuggingFace Transformers 快 10× 以上的核心技术。它的核心思想极其简单：

> **把"操作系统的虚拟内存分页"搬到 KV cache 上。**

如果你学过 OS 的「分页式内存管理」，这篇分析读起来会非常顺。

---

## 阅读顺序

按下面的顺序读，是从"我为什么需要这个东西"逐步深入到"GPU 上每个 warp 都在算什么"的过程。

| 序号 | 文档 | 主题 |
|------|------|------|
| 1 | [`01_motivation.md`](./01_motivation.md) | 为什么需要 PagedAttention：传统 KV cache 的 3 大痛点 |
| 2 | [`02_principle.md`](./02_principle.md) | 核心原理：把 KV cache 切成"页"，用块表索引 |
| 3 | [`03_data_layout.md`](./03_data_layout.md) | KV cache 在显存中的张量布局（含为什么 K 长这样、V 长那样） |
| 4 | [`04_block_management.md`](./04_block_management.md) | Python 端的"内存管理器"：`BlockPool` / `KVCacheManager` / `FreeKVCacheBlockQueue` |
| 5 | [`05_block_table_slot_mapping.md`](./05_block_table_slot_mapping.md) | Worker 端的"页表"实体：`BlockTable` 与 `slot_mapping` 是怎么算的 |
| 6 | [`06_reshape_and_cache.md`](./06_reshape_and_cache.md) | 写入 KV cache 的 CUDA kernel：`reshape_and_cache_kernel` 行级解读 |
| 7 | [`07_paged_attention_v1_kernel.md`](./07_paged_attention_v1_kernel.md) | 读取 KV cache 计算注意力：`paged_attention_v1_kernel`（单 CUDA kernel 版本） |
| 8 | [`08_paged_attention_v2_kernel.md`](./08_paged_attention_v2_kernel.md) | 长序列优化版：`paged_attention_v2_kernel` + `paged_attention_v2_reduce_kernel`（双 kernel + softmax 在线归约） |
| 9 | [`09_end_to_end.md`](./09_end_to_end.md) | 一条 prompt 的完整旅程：从 `LLM.generate` 到 GPU 取数 |
| 10 | [`10_why_only_kv_cache.md`](./10_why_only_kv_cache.md) | **思想篇**：为什么只 cache K/V 不 cache Q？从 decoder-only 与 encoder-decoder 两种架构讲清楚 |

> 阅读建议：第 1、2、3 章是"必读"；第 4、5 章关心调度/内存的人重点看；第 6、7、8 章是 GPU/CUDA 玩家最爱看的部分；第 9 章给一个端到端的回顾；**第 10 章是一篇独立可读的"思想章"，解释 PagedAttention 为何叫 KV cache 而不是 QKV cache，强烈推荐先读它再回头看 1~9 章**。

---

## 一句话总结整张图

```
请求(Request) ──> KVCacheManager.allocate_slots() ──> 从 BlockPool 分一组物理 KV block
                                                               │
                                                               ▼
                                                     BlockTable[seq_idx] = [4, 17, 9, ...]   ← 逻辑→物理的"页表"
                                                               │
                       prefill 时 reshape_and_cache_kernel 把 K/V 写到这些物理 KV block 里
                                                               │
                                                               ▼
       paged_attention_v1_kernel / paged_attention_v2_kernel 拿 query × 这些 KV block 里的 K/V，做 softmax(QK^T)V
```

整套机制让 KV cache 的内存碎片几乎为 0，并且让多个序列的 **公共前缀（prefix）天然可以共享物理 KV block**（即 prefix caching），这就是 vLLM 高吞吐 + 高显存利用率的根源。

---

## 涉及的 vLLM 源码地图

下面这些文件就是后续章节会反复出现的"主角"，先收藏：

```
vllm/
├── csrc/
│   ├── attention/
│   │   ├── attention_kernels.cuh        ← CUDA: paged_attention_v1_kernel / paged_attention_v2_kernel / paged_attention_v2_reduce_kernel 模板（v1/v2 共用 device 函数）
│   │   ├── paged_attention_v1.cu        ← CUDA: paged_attention_v1_kernel 的 launcher
│   │   └── paged_attention_v2.cu        ← CUDA: paged_attention_v2_kernel + paged_attention_v2_reduce_kernel 的 launcher（带 partition + reduce）
│   └── cache_kernels.cu                 ← CUDA: reshape_and_cache_kernel / reshape_and_cache_flash_kernel（写 K/V 到 paged cache）
└── vllm/
    └── v1/
        ├── core/
        │   ├── kv_cache_utils.py        ← KVCacheBlock / FreeKVCacheBlockQueue 等基础数据结构
        │   ├── block_pool.py            ← BlockPool: 全局物理 KV block 管理 + prefix cache
        │   └── kv_cache_manager.py      ← KVCacheManager: 给 Scheduler 用的上层接口
        ├── attention/
        │   └── ops/paged_attn.py        ← Python 包装：split_kv_cache / write_to_paged_cache
        └── worker/
            └── block_table.py           ← BlockTable: GPU 上的 block_table tensor + slot_mapping（含 Triton kernel _compute_slot_mapping_kernel）
```

> 在 vLLM 中 `v1/` 是新一代调度器代码（V1 engine），是当前主路径。

---

## 阅读完后你应该能回答这些问题

- [ ] 为什么只有 KV cache，没有 Q cache？（decoder-only 与 encoder-decoder 两种架构下分别说说）
- [ ] 为什么传统 KV cache 会有「内部碎片」和「外部碎片」？
- [ ] PagedAttention 中 `block_size`、`block_table`、`slot_mapping` 分别是什么？
- [ ] `key_cache` 的 shape 为什么是 `[num_blocks, num_heads, head_size/x, block_size, x]`？最后那个 `x` 是干嘛的？
- [ ] `reshape_and_cache_kernel` 是怎么把第 `i` 个 token 的 K 写到正确的物理位置的？
- [ ] `paged_attention_v1_kernel` 与 `paged_attention_v2_kernel`(+`paged_attention_v2_reduce_kernel`) 的关键区别是什么？为什么长序列下 v2 更好？
- [ ] 一个 **CUDA 线程块（thread block）** / 一个 warp / 一个 thread group 在 `paged_attention_v1_kernel` 里分别"负责"哪一部分计算？（注意：CUDA 线程块 ≠ KV block）
- [ ] 为什么 vLLM 能很轻松地实现 prefix caching？
- [ ] GQA/MQA 为什么从来没人提过"压缩 Q"的版本？（提示：和 Q 没有 cache 同源）

如果都能答上来，恭喜你已经吃透了 PagedAttention。
