# OpenAI Triton 实现大模型新算子 · 源码级教程

> **目标读者**：计算机本科生（懂 Python、基本线性代数、对 GPU 有"线程并行"这点最朴素的认知就行）。
>
> **结尾要解锁的能力**：自己写一个 Triton kernel，把它接到 vLLM（[github.com/vllm-project/vllm](https://github.com/vllm-project/vllm)）的推理流程里跑起来。

---

## 这个教程是干什么的？

vLLM 是目前业界跑 大语言模型（Large Language Model，简称 LLM）推理最主流的开源框架之一。它的高性能很大程度来源于"为推理时的关键算子重写了 GPU kernel"，而其中相当一部分关键 kernel 是用 **OpenAI Triton**（一种基于 Python 的 GPU 编程语言）写的：注意力（Attention）、写 KV Cache 的 `reshape_and_cache_flash`、RMSNorm、GroupedGEMM……

但当你第一次打开 `vllm/v1/attention/ops/triton_unified_attention.py` 这种文件的时候，扑面而来的 `tl.program_id`、`tl.arange`、`tl.load`、`stride_k_cache_3` 会让人一脸懵。

这份教程要做的就是：

1. **从零讲清 Triton 是什么**：它跟 PyTorch 是什么关系？跟 CUDA C++ 又是什么关系？
2. **手把手写四个由浅入深的算子**：向量加法 → 行级 Softmax → 分块矩阵乘法 → FlashAttention。
3. **回头读 vLLM 真实源码**：把第 7 章选取的 `unified_attention` / `reshape_and_cache_flash` / RMSNorm 三个 Triton kernel **逐行拆开**讲。
4. **动手把自己的 Triton 算子接进 vLLM**：不是只读源码，而是写一个新的算子，注册成 vLLM 的一个后端模块，端到端跑通。

读完这份教程之后，再回头看 vLLM 里任何一个 Triton 算子，你应该都能"啊，我大概看得懂这一行在算什么了"。

---

## 你需要的前置知识

| 是否需要 | 内容 | 不会怎么补 |
|---|---|---|
| 必须 | Python（class、装饰器、numpy 风格的张量操作） | 任何一本入门书 |
| 必须 | PyTorch 基本使用：`torch.Tensor`、`shape`、`stride`、`.to(device)` | PyTorch 官网 60 分钟教程 |
| 必须 | 线性代数：矩阵乘法、向量内积、转置 | 大一上的课就够 |
| 强烈建议 | 自注意力机制（Attention）的公式 \(\mathrm{softmax}(QK^\top/\sqrt{d})V\)、FlashAttention 的"在线 softmax"思想 | 本教程第 6 章会从头推一遍 |
| 不必要 | 会写 CUDA C++ | 我们就是要用 Triton 绕开它 |
| 不必要 | 会改 LLVM 后端 / 写 PTX | 完全不需要 |

---

## 章节阅读顺序

按下表顺序读，是从"为什么要这么做"一路深入到"GPU 上每一行 `tl.dot` 在干嘛"的过程：

| 序号 | 文档 | 核心问题 |
|------|------|------|
| 1 | [`01_为什么需要_triton.md`](./01_为什么需要_triton.md) | PyTorch 已经那么好用了，为什么还要写 Triton？ |
| 2 | [`02_编程模型.md`](./02_编程模型.md) | Block / Program ID / Grid / 指针寻址 —— Triton 看世界的方式 |
| 3 | [`03_向量加法.md`](./03_向量加法.md) | 一个最小可运行 Triton 程序的全部要素 |
| 4 | [`04_softmax.md`](./04_softmax.md) | 第一次见识"内核融合"和"行级归约" |
| 5 | [`05_矩阵乘法.md`](./05_矩阵乘法.md) | 二维网格、共享维度归约、`tl.dot` |
| 5.1 | [`05_1_为什么分块能加速.md`](./05_1_为什么分块能加速.md) | 用"仓库 + 厨房"比喻把"分块为什么快几十倍"讲清楚，没有公式负担 |
| 6 | [`06_flashattention.md`](./06_flashattention.md) | 注意力机制的工程实现：在线 softmax + 分块加载 KV |
| 6.1 | [`06_1_flashattention详解.md`](./06_1_flashattention详解.md) | 自包含的 FlashAttention 教程：从 transformer 公式起步，无 GPU/Triton 前置，60~90 分钟读透 |
| 7 | [`07_vllm_中的_triton_算子.md`](./07_vllm_中的_triton_算子.md) | 直接读 vLLM 真实源码：`unified_attention`、`reshape_and_cache_flash`、`_rms_norm_kernel` |
| 8 | [`08_在_vllm_中添加你自己的_triton_算子.md`](./08_在_vllm_中添加你自己的_triton_算子.md) | **动手实战**：写一个新的 Triton 算子，接进 vLLM 端到端跑通 |
| 9（附录） | [`09_block_size_和_grid_怎么选.md`](./09_block_size_和_grid_怎么选.md) | `BLOCK_SIZE` / `num_warps` / `grid` / `autotune` 的取值经验与速查表 |

> **建议**：1、2、3、4 章是"必读地基"；不打算读底层 GPU 实现的同学第 5、6 章可以略读、抓主干即可；目标是改造 vLLM 的同学第 7、8 章是重点。第 9 章是附录，遇到调参问题随时回来翻。

---

## 全教程涉及的 vLLM 源码地图

下面这些文件就是后续会反复出现的"主角"，先收藏：

```
vllm/
└── v1/
    └── attention/
        ├── ops/
        │   ├── triton_unified_attention.py        ← 第 7 章主菜：vLLM 的 FlashAttention（Triton 版）
        │   ├── triton_reshape_and_cache_flash.py  ← 第 7 章配菜：把新生成 token 的 K/V 写进 KV Cache
        │   └── triton_attention_helpers.py        ← unified_attention 用到的工具函数
        └── backends/
            ├── triton_attn.py                     ← 第 7、8 章主菜：把 Triton kernel 注册成 vLLM 后端
            └── registry.py                        ← 第 8 章主菜：后端注册表
vllm/
└── model_executor/
    └── layers/
        └── batch_invariant.py                     ← 第 7 章范例：用 Triton 写的 RMSNorm kernel
```

---

## 一句话总结整张图

```
你的 .py 文件
   │
   │ 1. 用 @triton.jit 装饰一个普通 Python 函数
   │ 2. 函数里全部用 tl.load / tl.store / tl.dot 之类的"块级操作"写
   │ 3. 在外面用 kernel[grid](*args) 启动
   ▼
Triton JIT 编译器
   │
   │ Python AST → Triton IR (基于 MLIR 的中间表示)
   │           → TritonGPU IR
   │           → LLVM IR
   │           → PTX (NVIDIA GPU 的汇编)
   ▼
NVIDIA 驱动
   │
   ▼
GPU 上 N 个并行的 program 实例同时跑你的 kernel
```

每个 program 实例（也叫 "block" 或 "tile"）只看自己负责的那一小块数据；多少个 program 实例并行跑，是由你启动 kernel 时给的 `grid` 参数决定的。这就是 Triton **"以块（Block）为编程粒度"** 的全部精髓。

---

## 读完这套教程后你应该能回答的问题

- [ ] Triton 跟 CUDA 的关系是什么？跟 PyTorch 又是什么关系？为什么 LLM 推理框架要用 Triton 而不是直接用 PyTorch 算子？
- [ ] `@triton.jit` 装饰器到底干了什么？`kernel[grid](...)` 是怎么把一个 Python 函数变成 GPU 代码的？
- [ ] Triton 里的 "Program ID" 跟 CUDA 里的 "thread ID" 是什么关系？为什么我从来不用关心 thread index？
- [ ] 写一个 Triton kernel 时，`pid`、`offsets`、`mask`、`stride` 这四个东西分别是干嘛的？
- [ ] 为什么"分块"（tiling）能让算子变快？什么是 "在线 softmax"？为什么有了它就能写出 FlashAttention？
- [ ] 在 vLLM 里给 Attention 写后端，需要实现哪几个抽象类？后端是怎么被 `VLLM_ATTENTION_BACKEND` 这个环境变量挑出来的？
- [ ] 如果我想给 vLLM 添加一个新的 RMSNorm/Activation/RoPE 实现，我应该把代码放在哪个文件里、怎么注册它？

如果都能答上来，恭喜你已经吃透了这一整套 Triton + vLLM 的工程链路。

---

## 关于本教程的一些约定

1. **缩写**：所有缩写第一次出现都会写全称，比如"流式多处理器（Streaming Multiprocessor，简称 SM）"、"大语言模型（Large Language Model，简称 LLM）"。文中一旦出现 SM、LLM 这种字眼，都默认你已经看过了第一次出现时的全称。
2. **代码引用**：所有"vLLM 源代码片段"都附了准确文件路径和行号区间（例如 `vllm/v1/attention/ops/triton_unified_attention.py: 38–143`），你可以直接打开本地仓库 `vllm-main/` 文件夹下对应位置去印证。
3. **看不懂某段公式怎么办**：跳过它，先看代码注释，公式只是"为什么要写成这样"的解释，不影响你"如何写出来"。
