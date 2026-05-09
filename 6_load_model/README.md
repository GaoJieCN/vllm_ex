# vLLM 模型加载与新模型接入：源码级教程

> 目标读者：计算机科学本科生（懂 Python、PyTorch 基础、了解过 Transformer 即可）
>
> 目标：读完之后，你不仅能讲清楚 vLLM 是怎么把一个 Hugging Face 模型加载到多张 GPU 上的，还能**亲手把一个新的模型类型接入 vLLM**。

---

## 这是什么？

在前面的章节中，我们一直默认 vLLM 已经把模型加载完成。但只要你想用 vLLM 跑一个**新出的模型**（无论是社区刚发布的，还是你自己设计的），就一定绕不开模型加载这条主线。

这一章会回答四个问题：

1. vLLM 启动时，是怎么从一个目录（比如 `Qwen3-1.7B`）走到「显存里有一份能 forward 的模型」这一步的？
2. vLLM 是怎么知道 `architectures: ["Qwen3ForCausalLM"]` 这个字符串对应到哪个 Python 类的？
3. Hugging Face 权重文件里的 `q_proj.weight`、`k_proj.weight`、`v_proj.weight` 是怎么被合并写进 vLLM 的**融合算子（fused operator）** `qkv_proj` 里的？
4. 我自己写一个新模型，需要往 vLLM 里改哪些文件？需不需要改 C++/CUDA？

> **专有名词速查**（更详细的解释见每一章）：
>
> - **TP（Tensor Parallelism，张量并行）**：把一层算子（比如一个大矩阵乘）按某个维度切成 N 份，分布在 N 张 GPU 上同时算，最后再聚合。
> - **PP（Pipeline Parallelism，流水线并行）**：把模型按层切，前几层放 GPU 0，后几层放 GPU 1，类似工厂流水线。
> - **算子（operator）**：神经网络里最小的计算单元，比如一个 `Linear`、一个 `RMSNorm`、一个 `ReLU`。
> - **融合算子（fused operator）**：把多个原本独立的算子合并成一个大算子（比如把 `q_proj/k_proj/v_proj` 合成 `qkv_proj`），减少 GPU kernel 启动开销。
> - **safetensors**：Hugging Face 推广的一种安全、快速的模型权重序列化格式，文件后缀 `.safetensors`。
> - **state_dict**：PyTorch 标准的权重字典，键是参数路径（比如 `model.layers.0.self_attn.q_proj.weight`），值是张量。

---

## 阅读顺序

按下面这个顺序读，是从「我为什么要关心模型加载」一路到「我能给 vLLM 接入一个新模型」的过程。

| 序号 | 文档 | 主题 |
|------|------|------|
| 1 | [`01_load_model_overview.md`](./01_load_model_overview.md) | **整体流程**：从 `Worker.load_model()` 到「模型 + 权重都在 GPU 上」一共要走几步 |
| 2 | [`02_model_registry.md`](./02_model_registry.md) | **模型注册表**：vLLM 怎么用一个字符串（如 `"Qwen3ForCausalLM"`）找到对应的 Python 类 |
| 3 | [`03_initialize_model.md`](./03_initialize_model.md) | **模型骨架实例化**：在权重还没加载时，vLLM 是怎么先把模型结构搭起来的 |
| 4 | [`04_weight_loading.md`](./04_weight_loading.md) | **权重加载**：从 safetensors 文件到 GPU 张量，特别讲清楚**融合算子的权重拼装**（QKV 怎么塞进 `qkv_proj`） |
| 5 | [`05_add_new_model_mlp.md`](./05_add_new_model_mlp.md) | **实战章**：手把手把一个全新的 `MLPForCausalLM` 模型接入 vLLM，包括自定义 `load_weights` |
| 6 | [`06_summary.md`](./06_summary.md) | 一页纸总结 + 常见问题 |

> 阅读建议：第 1、2 章是必读；第 3、4 章把源码细节讲透；第 5 章是动手实战，建议**边读边把代码敲一遍**，这样你会对前面四章的所有细节都有真切的体感。

---

## 一句话总结整张图

```
EngineCore.start()
    │  通过 RPC 通知所有 Worker 加载模型
    ▼
Worker.load_model()                       ← vllm/v1/worker/gpu_worker.py
    │
    ▼
GPUModelRunner.load_model()               ← vllm/v1/worker/gpu/model_runner.py
    │  ① 根据 LoadConfig 选一个 ModelLoader（默认 DefaultModelLoader）
    │  ② 调用 ModelLoader.load_model(...)
    ▼
DefaultModelLoader.load_model()           ← vllm/model_executor/model_loader/base_loader.py
    │
    ├──[A] initialize_model(...)          ← vllm/model_executor/model_loader/utils.py
    │       │  根据 architectures 字段（如 "Qwen3ForCausalLM"）
    │       │  在 ModelRegistry 里查到对应的类，实例化但不加载权重
    │       ▼
    │     Qwen3ForCausalLM(vllm_config=..., prefix="")
    │
    └──[B] load_weights(model, model_config)  ← DefaultModelLoader.load_weights
            │  ① 准备权重文件列表（hf_weights_files = ["model-00001-of-00002.safetensors", ...]）
            │  ② 构造一个 (name, tensor) 的生成器（generator）
            │  ③ 调用 model.load_weights(weights_iter)
            ▼
          Qwen3ForCausalLM.load_weights(weights_iter)
            │  内部用 AutoWeightsLoader / stacked_params_mapping
            │  把 q_proj/k_proj/v_proj 的权重拼装到融合算子 qkv_proj
            ▼
          权重张量已经在 GPU 上 ✔
```

整套机制让 vLLM 能：

- **支持几百种模型**而代码不爆炸（注册表 + 懒加载）
- **零改动**地复用 Hugging Face 上的模型权重（按权重名匹配）
- **同时支持张量并行 / 流水线并行 / 量化**（每个算子的 `weight_loader` 自己处理分片）

---

## 涉及的 vLLM 源码地图

下面这些文件就是后续章节会反复出现的「主角」，先收藏：

```
vllm-main/vllm/
├── model_executor/
│   ├── model_loader/
│   │   ├── __init__.py             ← get_model_loader / register_model_loader 注册入口
│   │   ├── base_loader.py          ← BaseModelLoader.load_model 总流程（实例化+加载权重）
│   │   ├── default_loader.py       ← DefaultModelLoader：从 safetensors / .pt / .bin 读权重
│   │   ├── utils.py                ← initialize_model / get_model_architecture
│   │   └── weight_utils.py         ← default_weight_loader / safetensors_weights_iterator 等
│   ├── models/
│   │   ├── registry.py             ← _VLLM_MODELS / ModelRegistry / _LazyRegisteredModel
│   │   ├── qwen2.py                ← Qwen2Model / Qwen2ForCausalLM（含 load_weights 模板）
│   │   ├── qwen3.py                ← Qwen3Model（继承 Qwen2Model）/ Qwen3ForCausalLM
│   │   └── utils.py                ← AutoWeightsLoader 工具类
│   └── layers/
│       ├── linear.py               ← QKVParallelLinear / MergedColumnParallelLinear / RowParallelLinear
│       └── vocab_parallel_embedding.py  ← VocabParallelEmbedding（按词表切的 Embedding）
└── v1/worker/
    ├── gpu_worker.py               ← Worker.load_model（在每张 GPU 上调用 ModelRunner.load_model）
    └── gpu/model_runner.py         ← GPUModelRunner.load_model（真正进入加载流程的入口）
```

> vLLM 中 `v1/` 是新一代调度器代码（V1 engine），是当前主路径。

---

## 阅读完后你应该能回答这些问题

- [ ] vLLM 启动时，从用户传入 `--model` 参数到模型在 GPU 上能 forward，一共经过哪几个 Python 类、几次方法调用？
- [ ] `architectures: ["Qwen3ForCausalLM"]` 这一行在 `config.json` 里，vLLM 是怎么用它定位到 `vllm/model_executor/models/qwen3.py` 这个文件的？
- [ ] 什么是 `_LazyRegisteredModel`？为什么 vLLM 不一次性把所有模型类都 import 进来？
- [ ] `qkv_proj` 是融合算子，但 Hugging Face 的权重文件里只有 `q_proj.weight / k_proj.weight / v_proj.weight`，vLLM 是怎么把它们拼成一个张量的？
- [ ] 假如我有一个 8 张卡的 TP，`q_proj.weight` 这个 Hugging Face 张量是怎么被切成 8 份并各自写入到对应 rank 的融合算子里的？
- [ ] 如果我想接入一个全新的模型，最少要改几个文件？需不需要写 C++/CUDA？
- [ ] 我自己写的 `load_weights` 必须返回什么？返回值有什么用？

如果都能答上来，恭喜你已经吃透了 vLLM 的模型加载机制，并且具备了向 vLLM 添加新模型的能力。
