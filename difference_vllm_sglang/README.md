# vLLM 与 SGLang 异同对比 · 源码级教程

> **目标读者**：计算机本科生（懂 Python、对深度学习推理有最基本了解，知道大语言模型一次推理大致是「输入 token → 算 attention → 出下一个 token」就行）。
>
> **结尾要解锁的能力**：能独立看懂 vLLM 与 SGLang 这两个主流推理框架在「**进程怎么排布、显存怎么管、请求怎么调度、前缀怎么复用、约束怎么解码**」这些维度上的异同；选型时知道该挑哪个、知道它们各自把哪些工程问题做到了极致。

---

## 这套教程是干什么的？

在大语言模型（Large Language Model，下文不再缩写，直接称「大语言模型」）的推理场景里，最常被工业界采用的两个开源框架是：

- **vLLM**：[github.com/vllm-project/vllm](https://github.com/vllm-project/vllm)。最早在 2023 年由 UC Berkeley 团队提出 PagedAttention（中文常译作「分页注意力」）。它把虚拟内存的思路搬到 KV Cache（键值缓存）上，是「连续批处理（Continuous Batching）+ 分页注意力」这套范式的代表实现。
- **SGLang**：[github.com/sgl-project/sglang](https://github.com/sgl-project/sglang)。同样脱胎于 LMSYS（Vicuna、Chatbot Arena 团队），核心创新是 RadixAttention（中文常译作「基数树注意力」），用一棵基数树（Radix Tree）做 token 级别的前缀复用。它在前端额外提供了一种「带控制流的提示语言（SGLang Language）」，让你能用 Python 写 `gen` / `select` / `fork` 这类原语来组织复杂的多轮、并行采样、约束生成任务。

这两个框架在工程上很多想法是**相似的**——都做连续批处理、都做 PagedAttention 风格的页式显存管理、都支持 Tensor Parallelism（张量并行）、都内置投机解码（Speculative Decoding）、都对 OpenAI API 兼容；但它们在**工程取舍**上又有不少差异——进程模型、调度器、KV 缓存数据结构、前端编程模型、约束解码后端，每一个维度都有各自鲜明的设计选择。

这份教程就是要把这些**异同点**逐章拆开，每一章都附上**真实源代码**：vLLM 的源码引用本仓库里同步好的 `vllm-main/` 目录；SGLang 的源码引用 [github.com/sgl-project/sglang](https://github.com/sgl-project/sglang) 上 `main` 分支的对应文件路径。

---

## 你需要的前置知识

| 是否需要 | 内容 | 不会怎么补 |
|---|---|---|
| 必须 | Python：类、装饰器、生成器、`asyncio` 基本概念 | 任何一本入门书 |
| 必须 | 大语言模型（Large Language Model）的基本推理流程：什么是 prompt（提示词）、prefill（首个 token 之前的「预填充」阶段）、decode（之后逐 token 生成阶段）、KV Cache（键值缓存）| 本教程第 1 章会从头解释 |
| 强烈建议 | 知道 PagedAttention 是什么 | 本仓库 `page_attention/` 目录有专门教程，或直接读第 4 章的预备小节 |
| 强烈建议 | 知道注意力机制（Attention）的公式 \(\mathrm{softmax}(QK^\top/\sqrt{d})V\) | 本仓库 `triton/06_1_flashattention详解.md` 从零讲过 |
| 不必要 | 写过 CUDA / Triton kernel | 本教程不涉及具体算子实现 |
| 不必要 | 看过 vLLM 或 SGLang 的源码 | 本教程会带你逐文件、逐函数读 |

---

## 章节阅读顺序

按下表顺序读，是从「**这两个东西到底定位是什么**」一路深入到「**每一个工程取舍背后的源码长什么样**」的过程：

| 序号 | 文档 | 核心问题 |
|------|------|------|
| 1 | [`01_总体定位与历史背景.md`](./01_总体定位与历史背景.md) | vLLM 和 SGLang 各自从哪里来？想解决什么问题？发展轨迹有什么不同？ |
| 2 | [`02_整体架构对比.md`](./02_整体架构对比.md) | 两个框架的进程怎么排布？关键组件分别叫什么、各自负责什么？请求从「HTTP 请求来了」到「拿到输出」要经过哪些进程？ |
| 3 | [`03_请求调度与连续批处理对比.md`](./03_请求调度与连续批处理对比.md) | 两个框架都做连续批处理（Continuous Batching），具体是怎么做的？预填充和解码混在一起跑（Chunked Prefill / Mixed Batching）这件事谁先做、谁做得更彻底？调度循环（Schedule Loop）的伪代码长什么样？ |
| 4 | [`04_KV缓存与前缀复用对比.md`](./04_KV缓存与前缀复用对比.md) | PagedAttention（分页注意力）和 RadixAttention（基数树注意力）这两种 KV 缓存方案，数据结构上有什么本质区别？前缀复用的命中率为什么差别大？两边的源码长什么样？ |
| 5 | [`05_前端与编程模型对比.md`](./05_前端与编程模型对比.md) | vLLM 和 SGLang 都提供了 OpenAI 兼容 API，那 SGLang 多出来的「SGLang 语言（带 `gen` / `fork` / `select` 等原语）」到底是个什么东西？怎么用？解决了什么 vLLM 解决不了的问题？ |
| 6 | [`06_结构化输出与约束解码对比.md`](./06_结构化输出与约束解码对比.md) | 让模型输出严格的 JSON / 正则 / EBNF（Extended Backus–Naur Form，扩展巴科斯-诺尔范式）格式，两个框架分别用什么后端（XGrammar / Outlines / Guidance / llguidance）？是怎么把「下一个合法 token 集合」灌给采样器的？ |
| 7 | [`07_选型建议与共同未来方向.md`](./07_选型建议与共同未来方向.md) | 我现在要做一个工程项目，应该选 vLLM 还是 SGLang？两边社区在 2024–2026 这两年有哪些**已经互相学习**了的东西？哪些方向还在分头探索？ |

> **建议**：1、2 章是「必读地基」；只关心使用层的同学第 5 章是重点；做底层引擎开发的同学第 3、4 章是重点；搞约束生成 / Agent / 函数调用的同学第 6 章是重点。第 7 章可以最后再看，作为「合上书的总结」。

---

## 一张图速览全教程涉及的两边源码地图

下面这些文件就是后续会反复出现的「主角」，先收藏：

```
本仓库（vLLM 全量源码）
vllm-main/vllm/
├── v1/
│   ├── engine/
│   │   ├── core.py              ← 第 2 章主角：vLLM 的引擎主进程 EngineCore
│   │   ├── async_llm.py         ← 第 2 章配角：异步前端入口
│   │   └── core_client.py       ← 主进程 ↔ EngineCore 之间的远程过程调用客户端
│   ├── core/
│   │   ├── sched/
│   │   │   └── scheduler.py     ← 第 3 章主角：vLLM 的调度器
│   │   ├── kv_cache_manager.py  ← 第 4 章主角：vLLM 的 KV 缓存管理器
│   │   └── block_pool.py        ← 第 4 章配角：分页池与前缀缓存哈希表
│   ├── worker/
│   │   ├── gpu_worker.py        ← 工作进程入口
│   │   └── gpu_model_runner.py  ← 真正在 GPU 上跑前向的对象
│   └── structured_output/
│       └── __init__.py          ← 第 6 章主角：vLLM 的结构化输出管理器
└── entrypoints/openai/          ← OpenAI 兼容前端

SGLang（远程仓库，引用时给 main 分支路径）
github.com/sgl-project/sglang/python/sglang/srt/
├── managers/
│   ├── tokenizer_manager.py     ← 第 2 章主角：SGLang 的请求接收与分词进程
│   ├── scheduler.py             ← 第 2、3 章主角：SGLang 的调度器（约 3800 行）
│   ├── schedule_policy.py       ← 第 3 章配角：调度策略（LPM/DFS-Weight/FCFS 等）
│   └── schedule_batch.py        ← 第 3 章配角：每一步要跑的批次定义
├── mem_cache/
│   ├── radix_cache.py           ← 第 4 章主角：基数树前缀缓存
│   └── allocator.py             ← 第 4 章配角：token-to-KV 池分配器
├── constrained/
│   └── grammar_manager.py       ← 第 6 章主角：SGLang 的语法约束管理器
└── （前端）python/sglang/lang/   ← 第 5 章主角：SGLang 语言（gen/select/fork）
```

---

## 一句话总结整张大图

```
┌──────────────────────────────────────────────────────────────┐
│             两个框架在「该做什么」上高度一致                          │
│                                                                │
│  ✓ 都接收 prompt → 输出 token 流                                 │
│  ✓ 都做连续批处理（Continuous Batching）                          │
│  ✓ 都做页式 KV 缓存（PagedAttention 风格的分页布局）                 │
│  ✓ 都支持 Tensor Parallelism / Pipeline Parallelism /           │
│    Data Parallelism / Expert Parallelism                       │
│  ✓ 都支持 Speculative Decoding（投机解码）                        │
│  ✓ 都兼容 OpenAI Chat Completions / Completions API             │
└──────────────────────────────────────────────────────────────┘
                            │
                            │ 但「具体怎么做」上各有所长
                            ▼
┌──────────────────────────┐  ┌──────────────────────────┐
│         vLLM            │   │        SGLang             │
├──────────────────────────┤  ├──────────────────────────┤
│ 前缀复用：哈希块        │   │ 前缀复用：基数树（token 级） │
│ KV 块标识：block_hash    │  │ KV 块标识：tree node      │
│ 进程模型：               │   │ 进程模型：                  │
│  EngineCore + Workers   │   │  TokenizerManager        │
│  （前端在主进程）          │   │  + Scheduler            │
│                         │   │  + DetokenizerManager    │
│                         │   │  （都是独立进程）            │
│ 调度：sched/scheduler.py │   │ 调度：scheduler.py +     │
│      （干净分层）        │     │  schedule_policy.py     │
│ 编程模型：纯 OpenAI API  │   │ 多一层「SGLang 语言」      │
│      文本进文本出        │     │  能写 gen/select/fork  │
│ 约束解码默认：XGrammar   │   │ 约束解码默认：XGrammar    │
│       + Guidance/Outlines│   │  + Outlines/llguidance  │
│ 投机解码：v1/spec_decode │   │ 投机解码：speculative/   │
│       目录下完整 EAGLE 等 │   │  EAGLE / NGRAM / Std    │
└──────────────────────────┘  └──────────────────────────┘
                            │
                            │ 互相借鉴
                            ▼
   一句话归纳：vLLM 像「一台专注的推理服务器」，SGLang 像「一台
   推理服务器 + 一种轻量编程语言」，两者在底层引擎上越做越像，
   差异主要体现在「数据结构选择」和「前端模型」这两层。
```

---

## 读完这套教程后你应该能回答的问题

- [ ] vLLM 和 SGLang 各自最早是为了解决什么问题而诞生的？为什么不直接用 Hugging Face Transformers + FastAPI？
- [ ] 一个 HTTP 请求进来后，在 vLLM 里要经过哪些进程才能拿到输出？SGLang 又要经过哪些进程？为什么不写成单进程？
- [ ] 「连续批处理（Continuous Batching）」到底是什么意思？为什么传统的「等批次填满再发 GPU」不行？
- [ ] PagedAttention 和 RadixAttention 都是为了解决「KV Cache 显存碎片+前缀复用」，它们的数据结构区别本质是什么？哪种命中率更高？哪种实现更简单？
- [ ] vLLM 的 `KVCacheManager` 和 SGLang 的 `RadixCache` 在 API 层面分别长什么样？分别怎么处理「这条请求结束了，它的 KV 块还能不能被别人复用」这件事？
- [ ] SGLang 多出来的「SGLang 语言」和直接调 OpenAI API 比起来，给我带来了什么具体好处？什么时候我应该用它而不是 OpenAI API？
- [ ] 当我让模型输出 JSON 时，两个框架内部分别用了哪个语法引擎？这些引擎是怎么把「文法规则」变成「这一步采样器允许哪些 token」的？
- [ ] 如果我现在要部署一个：(1) 多模态（Multimodal，文本 + 图片 + 视频）服务，(2) RAG（Retrieval-Augmented Generation，检索增强生成）服务，(3) Agent 多轮调用服务，(4) 大规模线上 chat 服务——分别更适合选哪个框架？为什么？

如果都能答上来，恭喜你已经吃透了 vLLM 与 SGLang 这一对推理框架的设计哲学。

---

## 关于本教程的一些约定

1. **缩写**：所有缩写**第一次出现**都会写全称，比如「键值缓存（Key-Value Cache，简称 KV Cache）」、「张量并行（Tensor Parallelism，简称 TP）」、「远程过程调用（Remote Procedure Call，简称 RPC）」。文中之后再出现这些缩写，都默认你已经看过第一次的全称。
2. **代码引用**：
   - **vLLM 源代码**：用本仓库的相对路径，比如 `vllm-main/vllm/v1/core/sched/scheduler.py`，行号区间是真实的，可以直接打开本地文件去印证。
   - **SGLang 源代码**：因为本仓库没有 clone SGLang 的源码，所以用 GitHub 的 `main` 分支路径来引用，例如 [`python/sglang/srt/managers/scheduler.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py)。教程里贴出的代码片段都是从 SGLang 仓库 `main` 分支某个稳定 commit 上抓下来的，行号也尽量给出。如果你看到 SGLang 主仓有微调，行号可能略有偏差，但函数名/类名/逻辑不会变。
3. **代码注释**：所有源码片段里的英文注释，会在贴出时改写成**中文**，方便阅读；但**变量名/函数名/类名都保持英文原样**，避免你回去看真实代码时找不到对应位置。
4. **看不懂某段公式怎么办**：跳过它，先看代码与图，公式只是「为什么要这样设计」的理论基础，不影响你「这两个框架到底差在哪」的理解。

下一章我们要回答的第一个问题是：

> **为什么会同时存在 vLLM 和 SGLang 两个框架？它们各自的"创始之问"是什么？**

进入 [`01_总体定位与历史背景.md`](./01_总体定位与历史背景.md)。
