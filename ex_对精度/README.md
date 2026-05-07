# 第 X 章：vLLM 精度对齐（Numerical Alignment）实战

> 目标读者：计算机科学本科生（懂 Python、PyTorch 基础、了解过 Transformer，最好读过本教程的「模型加载」一章）
>
> 目标：读完之后，你能够独立地把**自己接入到 vLLM 的模型**和「参考实现」（一般是 HuggingFace transformers 原版实现）做端到端的数值比对，找出差异层、定位 bug，最终确认你的实现在可接受的误差范围内**和参考实现一致**。

---

## 这是什么？

「对精度」是 vLLM 开发里最常用、最容易被低估、也最容易让新人崩溃的一道工序。它的全称叫 **数值精度对齐（Numerical Alignment / Precision Alignment）**，含义非常直白：

> 给定**完全相同**的输入，你写的模型实现的输出，应当和「已知正确的参考实现」（reference implementation，参考实现）的输出，**在可接受的数值误差范围内**完全一致。

为什么这事这么重要？因为推理框架（inference framework，比如 vLLM、SGLang、TensorRT-LLM）的核心卖点就是「比 HuggingFace transformers 快几倍到几十倍」——但只有当**输出和 transformers 一致**时，这种「快」才有意义。如果你跑一个 Qwen3 在 vLLM 上输出的 token 序列和 HuggingFace 跑出来的不一样，那你部署的就**不是 Qwen3**，而是一个长得像 Qwen3、但参数被你写错的「假 Qwen3」。

举个例子：

- 你照着「模型加载」那一章的练习，把一个新模型 `MLPForCausalLM` 接入了 vLLM。
- 启动时不报错，`generate()` 也能正常返回字符串。
- **但你怎么知道结果是对的？**

只有跑过「对精度」之后你才能回答这个问题。

读完这一章，你将能回答：

1. 数值误差有几种衡量方式？「绝对误差（absolute error）」、「相对误差（relative error）」、「余弦相似度（cosine similarity）」分别什么时候用？
2. `torch.allclose` 里的 `atol`、`rtol` 参数到底什么意思？默认值合不合理？
3. 我怎么知道参考实现该选什么？HuggingFace transformers 真的就一定「对」吗？
4. 如果端到端 logits 对不上，怎么定位是「哪一层」算错了？为什么 PyTorch 的 forward hook（前向钩子）就是对精度的瑞士军刀？
5. 张量并行（Tensor Parallelism，TP）下精度差异比单卡更大，这是 bug 吗？该容忍多少？
6. 半精度（fp16 / bf16）和单精度（fp32）相比，对精度的合理阈值差多少个数量级？

---

## 阅读顺序

按下面这个顺序读，是从「我为什么要对精度」一路到「我能动手把一个 vLLM 模型对到 1e-5 误差以内」的过程。

| 序号 | 文档 | 主题 |
|------|------|------|
| 1 | [`01_overview.md`](./01_overview.md) | **整体概念**：什么是精度对齐、为什么必须做、差异从哪里来 |
| 2 | [`02_metrics.md`](./02_metrics.md) | **数值衡量指标**：绝对误差、相对误差、最大误差、余弦相似度，以及 `torch.allclose` 的真正含义 |
| 3 | [`03_reference_setup.md`](./03_reference_setup.md) | **搭建参考实现**：用 HuggingFace transformers 给同一模型同一输入算一份「金标」输出 |
| 4 | [`04_hooks_layerwise.md`](./04_hooks_layerwise.md) | **逐层对齐**：用 PyTorch 的 forward hook 抓出每一层的中间张量（hidden state），快速定位差异层 |
| 5 | [`05_practice_align_mlp.md`](./05_practice_align_mlp.md) | **动手实战**：把上一章接入的 `MLPForCausalLM` 模型，从「能跑」推进到「数值上和 HuggingFace 一致」 |
| 6 | [`06_summary_and_qa.md`](./06_summary_and_qa.md) | **总结与 QA**：常见错误、调试 checklist、考察题 |

> 阅读建议：第 1、2 章是纯理论，但**必须读完**——很多人对精度失败就是因为分不清「绝对误差」和「相对误差」。第 3、4 章把工程方法讲透。第 5 章是动手实战，**强烈建议边读边敲**，光看不练永远学不会对精度。

---

## 配套示例代码

为了让你能从最小的例子学起，本章提供了一组独立的 Python 示例（在 `code/` 目录下）：

```text
code/
├── 01_metrics/                            # 数值精度的衡量指标
│   ├── allclose_demo.py                   #   torch.allclose 的最小例子
│   └── error_metrics.py                   #   绝对误差 / 相对误差 / 余弦相似度的实现与对比
├── 02_reference/                          # 用 HuggingFace 搭参考实现
│   └── run_hf_reference.py                #   固定输入 → HuggingFace 跑一遍 → 保存输出张量到磁盘
├── 03_hooks/                              # PyTorch forward hook 演示
│   ├── basic_hook.py                      #   最小例子：在每个 nn.Module 上挂 hook
│   └── named_hooks.py                     #   按名字挂 hook，并把每层中间张量收集到字典
└── 04_alignment/                          # 端到端实战：MLP 模型对精度
    ├── build_mlp_model.py                 #   构造一个简单 MLP 模型（与「模型加载」章的相同）并保存为 HuggingFace 格式
    ├── hf_layerwise.py                    #   在 HuggingFace 上跑 MLP，记录每层中间张量
    ├── vllm_layerwise.py                  #   在 vLLM 上跑 MLP，记录每层中间张量
    └── compare_layerwise.py               #   两边对照：找出第一个超过阈值的层
```

启动方式（每个文件开头都有更详细的注释说明）：

```bash
# 一、看懂数值指标
python code/01_metrics/allclose_demo.py
python code/01_metrics/error_metrics.py

# 二、跑一遍 HuggingFace 参考实现
python code/02_reference/run_hf_reference.py

# 三、看懂 forward hook 怎么用
python code/03_hooks/basic_hook.py
python code/03_hooks/named_hooks.py

# 四、端到端对精度（强烈建议跑通这一组）
python code/04_alignment/build_mlp_model.py        # 1. 先生成 MLP 权重
python code/04_alignment/hf_layerwise.py           # 2. HuggingFace 一侧跑出每层 hidden state
python code/04_alignment/vllm_layerwise.py         # 3. vLLM 一侧跑出每层 hidden state
python code/04_alignment/compare_layerwise.py      # 4. 比对，输出 max abs/rel error，定位差异层
```

> 运行前请先安装依赖：
>
> ```bash
> pip install torch transformers safetensors numpy
> # vLLM 已经装在你工作的 vllm-main 仓库里
> ```

---

## 一句话总结整张图

下面这张图是对精度工作的「全景导航」，后续章节都会反复回来看它：

```
                        ┌────────────────────────┐
   固定 input_ids ────► │ 参考实现（HuggingFace） │ ──► hidden_states_ref[i]   ──┐
                        │  按层注册 forward hook │     logits_ref               │
                        └────────────────────────┘                              │
                                                                               ▼
                        ┌────────────────────────┐                       ┌─────────────┐
   完全相同的 ─────────►│  待测实现（vLLM）       │ ──► hidden_states[i]  │  比对脚本   │
   input_ids            │  按层注册 forward hook │     logits             │ atol/rtol  │
                        └────────────────────────┘                       │ 余弦相似度  │
                                                                         │             │
                                                                         │ 找出第一个   │
                                                                         │ 超阈值的层   │
                                                                         └──────┬──────┘
                                                                                │
                                                                                ▼
                                                                       ┌────────────────┐
                                                                       │ 修 bug → 重跑  │
                                                                       │ 直到所有层一致  │
                                                                       └────────────────┘
```

整张图记住几个要点：

- **「相同输入」**是必须的前提：连随机种子、dtype、padding 方式都要一致，否则比出来的差异不是实现差异，而是输入差异。
- **逐层比对（layerwise comparison）**是关键：只比最终 logits 看不出 bug 在哪一层，配合 forward hook 抓出每一层中间张量才能定位。
- **阈值（threshold）的设定要分场景**：fp32 一般 `atol=1e-5`，bf16 通常需要放宽到 `atol=1e-2` 甚至更松，原因见第 2 章。

---

## 涉及的 vLLM 源码地图

「对精度」本身并不是 vLLM 的一个独立模块，而是一种**开发方法论**。但如果你要自己「插桩」抓中间张量，下面这些文件是你可能需要改/读的：

```
vllm-main/vllm/
├── model_executor/
│   ├── models/
│   │   ├── qwen2.py                ← 真实大模型例子，每层都通过 self.layers[i] 调用
│   │   └── qwen3.py                ← 同上
│   └── layers/
│       ├── linear.py               ← RowParallelLinear / ColumnParallelLinear / QKVParallelLinear
│       │                             这些是 forward hook 的目标对象
│       └── vocab_parallel_embedding.py
└── v1/worker/
    └── gpu/model_runner.py         ← model.forward() 的入口；要在 vLLM 内部插桩，最简单的做法是在
                                      此处对 model 注册 hook
```

> 真正的工程实践中，逐层对齐时**不需要改 vLLM 源码**——直接在外面拿到 `LLM` 对象后访问 `llm.llm_engine.model_executor...model` 就能注册 hook（详见第 4、5 章）。

---

## 阅读完后你应该能回答这些问题

- [ ] 「对精度通过」这句话到底是什么意思？通过什么样的判定？
- [ ] `torch.allclose(a, b, atol=1e-8, rtol=1e-5)` 默认参数下，两个值 `1.0` 和 `1.000001` 算「接近」吗？为什么？
- [ ] 我用 fp32 跑参考实现，但 vLLM 默认用 bf16 跑，这两边怎么对？阈值要怎么设？
- [ ] 如果端到端 logits 误差非常大（比如 `max_abs_error > 1`），我应该先怀疑哪几个地方？
- [ ] PyTorch 的 forward hook 和 backward hook 有什么区别？这一章为什么只用 forward hook？
- [ ] 在 TP=2 下，`q_proj` 这个子模块在两张 GPU 上各自被切成一半。如果我直接在 `q_proj` 上挂 hook，抓到的是「分片后的」还是「完整的」张量？
- [ ] 假设 reference 的某一层输出和我的实现差别正好是「一个 LayerNorm 的 epsilon」，可能的原因是什么？
- [ ] 一个对精度脚本最少要有哪几个组件？

如果都能答上来，恭喜你已经掌握了 vLLM 开发里最重要的一项工程能力——这远比「能跑通」重要得多。
