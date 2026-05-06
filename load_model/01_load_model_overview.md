# 第 1 章：模型加载的整体流程

## 这一章要讲什么？

本章先把 vLLM 加载模型的**调用链**整体串一遍：
当你执行 `vllm serve /path/to/Qwen3-1.7B --tensor-parallel-size 4` 时，
从这条命令到「显存里有 4 份切好的、能直接 forward 的模型」之间，**vLLM 内部到底走了几个类、调用了几个函数**。

后续 2、3、4 章会分别深入讲：
- 第 2 章：怎么从字符串 `"Qwen3ForCausalLM"` 找到 Python 类（`ModelRegistry`）
- 第 3 章：怎么把模型「骨架」搭起来（`initialize_model`）
- 第 4 章：怎么把权重从磁盘文件灌进 GPU（`load_weights`）

---

## 1.1 入场背景：vLLM 启动时发生了什么

先建立一个粗略的世界观。vLLM 启动一条服务的过程大致是这样的：

```
用户命令：vllm serve /path/to/Qwen3-1.7B --tensor-parallel-size 4
              │
              ▼
        ┌──────────────────┐
        │  EngineCore      │  主进程
        │  （引擎）         │
        └──────────────────┘
              │ RPC（远程过程调用）通知所有 Worker
              │
   ┌──────────┼──────────┬──────────┐
   ▼          ▼          ▼          ▼
┌───────┐ ┌───────┐ ┌───────┐ ┌───────┐
│Worker0│ │Worker1│ │Worker2│ │Worker3│
│(GPU0) │ │(GPU1) │ │(GPU2) │ │(GPU3) │
└───────┘ └───────┘ └───────┘ └───────┘
   │          │          │          │
   ▼          ▼          ▼          ▼
GPUModelRunner（一个 Worker 内部持有一个）
   │
   ▼
真正执行：load_model() → 加载权重 → 进入 ready 状态
```

几个关键概念先讲清楚：

| 名词 | 含义 |
|---|---|
| **EngineCore** | vLLM 的引擎主进程，负责调度、收请求、发任务 |
| **Worker** | 工作进程，**每张 GPU 一个 Worker**（不是每个机器一个），从 EngineCore 接 RPC 请求并调度 GPU 计算 |
| **GPUModelRunner** | Worker 内部真正负责「在自己这张卡上 forward 模型」的对象，持有模型实例、KV cache、注意力计算调度等 |
| **TP（Tensor Parallelism，张量并行）** | 把单个算子的权重矩阵切成 N 份，分布到 N 张 GPU 上同时算。我们这里设 `tp=4`，所以 1 个模型被切成 4 份 |
| **TP rank** | 当前 Worker 是 TP 切分中的第几份，取值 `0 ~ tp_size-1`。比如 `tp=4` 时，rank 取值 `0,1,2,3` |
| **RPC（Remote Procedure Call，远程过程调用）** | "跨进程调函数"机制——主进程发条消息说"调用你那边的 X 方法"，Worker 收到后在自己进程里执行。vLLM 里实际是**同机进程间通信**（基于 ZeroMQ + 共享内存），并不真"远程"，但接口形式跟跨机 RPC 一样 |

> 为什么是「每张 GPU 一个 Worker」？因为 vLLM 用 PyTorch 的分布式通信（NCCL）做张量并行，一个进程对应一张 GPU 是最干净的方式。

### 多说几句：为什么 vLLM 必须用 RPC？

第一次看到"RPC"这种字眼会觉得很重——其实它在这里只是"多进程协作"的工具。原因：

1. **Python GIL（全局解释器锁）**：单 Python 进程多线程没法真正并行做 CPU 工作。要并行驱动 4 张 GPU，必须开 **4 个进程**。
2. **NCCL 限制**：NCCL（GPU 间通信库）要求一个进程对应一张 GPU。

这 4 个 Worker 进程是**完全独立的 OS 进程**——地址空间隔离，不能直接共享 Python 对象。EngineCore 想让它们做事，只能通过**消息传递**。这就是 RPC 在 vLLM 里的角色。

核心接口叫 `collective_rpc`（"集体 RPC"，对所有 Worker 同时发一个 RPC）：

```python
# 让所有 Worker 同时调用自己的 load_model() 方法
results = engine.collective_rpc("load_model")
# results 是个 list，4 个元素，每个 Worker 各返回一份
```

调用一次的内部流程：

```
主进程：把方法名 "load_model" + 参数 → 打包成消息
        │
        │ ZeroMQ（一种轻量消息队列库）
        ▼
   ┌────┴────┬─────────┬─────────┐
   ▼         ▼         ▼         ▼
Worker0   Worker1   Worker2   Worker3
  │         │         │         │
  │ 各自在自己的进程里 调用 self.load_model(...)
  ▼         ▼         ▼         ▼
返回值     返回值     返回值     返回值
   └────┬────┴─────────┴─────────┘
        │ ZeroMQ 回送
        ▼
主进程：收齐 4 份 → 组成 list 返回
```

**单机 4 卡**用 ZeroMQ + 共享内存；**跨机多卡**走真正的网络 RPC。**调用方代码完全不变**——这是 RPC 抽象的好处。

所以上面那张图里那行 "RPC 通知所有 Worker" 在源码里就是一句 `engine_core.collective_rpc("load_model", ...)`。

### 这一章的视角

我们站在**某一个 Worker 内部**，看它怎么把自己那份模型加载好。其他 Worker 同时在做一模一样的事，只是 TP rank 不同（决定它该加载哪一份切片）。

---

## 1.2 第一站：`Worker.load_model()`

每个 Worker 进程在收到「你该加载模型啦」的 RPC 时，会调用自身的 `load_model()`。

源码位置：`vllm-main/vllm/v1/worker/gpu_worker.py`

```315:323:vllm-main/vllm/v1/worker/gpu_worker.py
    # FIXME(youkaichao & ywang96): Use TorchDispatchMode instead of memory pool
    # to hijack tensor allocation.
    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        with (
            self._maybe_get_memory_pool_context(tag="weights"),
            set_current_vllm_config(self.vllm_config),
        ):
            self.model_runner.load_model(load_dummy_weights=load_dummy_weights)
```

这个方法很短，做的事情就两件：

1. 进入一个**显存池上下文**（`_maybe_get_memory_pool_context`），让接下来分配的张量都被打上「这是模型权重」的标签。这样 vLLM 后面才能精确地知道权重占了多少显存（用于 KV cache 显存预算计算）。
2. 调用 `self.model_runner.load_model(...)`，把活儿真正派给 `GPUModelRunner`。

> `load_dummy_weights=False` 是默认值。`True` 表示「不真正读权重，给我一份随机数填的模型」，这是用于**显存预估**的——先用一份假权重跑前向，看一下显存峰值，再决定 KV cache 留多少。我们这里只关心 `False` 的常规路径。

---

## 1.3 第二站：`GPUModelRunner.load_model()`

源码位置：`vllm-main/vllm/v1/worker/gpu/model_runner.py`

```261:294:vllm-main/vllm/v1/worker/gpu/model_runner.py
    def load_model(self, load_dummy_weights: bool = False, *args, **kwargs) -> None:
        time_before_load = time.perf_counter()
        if load_dummy_weights:
            self.load_config.load_format = "dummy"
        self.eplb.prepare_load()
        eplb_models_added = False
        with DeviceMemoryProfiler() as m:
            model_loader = get_model_loader(self.vllm_config.load_config)
            logger.info("Loading model from scratch...")

            self.model = model_loader.load_model(
                vllm_config=self.vllm_config, model_config=self.vllm_config.model_config
            )
            if self.lora_config:
                self.model = self.load_lora_model(
                    self.model, self.vllm_config, self.device
                )
            ...
```

这里有两个核心动作（其余都是辅助逻辑，比如计时、LoRA 包装、Speculator 等先忽略）：

### 动作 A：`get_model_loader(load_config)` —— 选一个 ModelLoader

`ModelLoader` 是 vLLM 抽象出来的「模型加载器」。看名字像是"只管加载权重"，但实际上它把**整个加载流程串起来**——给定 `(vllm_config, model_config)`，它会按顺序做 4 件事，最终返回一个**可以直接 `forward()` 的 `nn.Module`**：

| 步 | 干啥 | 对应源码 |
|---|---|---|
| 1 | **建骨架**：实例化 `nn.Module` 子类，在 GPU 上分配"**空**"张量（数值是垃圾）| `initialize_model(...)` |
| 2 | **读权重**：从磁盘 `.safetensors` / `.bin` 把权重数据**填进**第 1 步那些空张量 | `self.load_weights(model, model_config)` |
| 3 | **后处理**：把权重转成 kernel 期待的内存格式（量化层 repack、AWQ reorder、Marlin 打包成 4-bit 等）| `process_weights_after_loading(...)` |
| 4 | **切 eval 模式**：关掉 dropout/batchnorm 的训练逻辑，模型进入推理状态 | `model.eval()` |

> ⚠️ 第 3 步在量化模型上**极其关键**。GPTQ/AWQ/Marlin 这些量化方法，磁盘里的权重排布和 kernel 真正吃的内存格式不一样（要 4-bit packed、特殊 stride、shuffle 过的索引）。这一步把它们对齐，否则 kernel 跑不起来或者跑得慢一个数量级。

后面 1.4 节会贴出 `BaseModelLoader.load_model()` 的完整源码，你能看到这 4 步严格按顺序排列。

vLLM 自带了多种加载器（位于 `vllm-main/vllm/model_executor/model_loader/`）：

| 加载器 | 用途 |
|---|---|
| `DefaultModelLoader` | 默认。读取标准 Hugging Face 格式（`.safetensors` / `.bin` / `.pt`）|
| `BitsAndBytesModelLoader` | bitsandbytes 量化模型 |
| `GGUFModelLoader` | llama.cpp 的 GGUF 格式 |
| `DummyModelLoader` | 不读权重，用随机数填充（显存预估用） |
| `TensorizerLoader` / `RunaiModelStreamerLoader` / ... | 各种特殊存储后端 |

我们这一章只关心 `DefaultModelLoader`，它处理 99% 的情况。

源码位置：`vllm-main/vllm/model_executor/model_loader/__init__.py`

```120:125:vllm-main/vllm/model_executor/model_loader/__init__.py
def get_model_loader(load_config: LoadConfig) -> BaseModelLoader:
    """Get a model loader based on the load format."""
    load_format = load_config.load_format
    if load_format not in _LOAD_FORMAT_TO_MODEL_LOADER:
        raise ValueError(f"Load format `{load_format}` is not supported")
    return _LOAD_FORMAT_TO_MODEL_LOADER[load_format](load_config)
```

`load_format` 默认是 `"auto"`，会被映射到 `DefaultModelLoader`。

### 动作 B：`model_loader.load_model(vllm_config=..., model_config=...)`

这是真正的模型加载入口。下一节我们就跳进去看。

---

## 1.4 第三站：`DefaultModelLoader.load_model()`

虽然我们看的是 `DefaultModelLoader`，但这个方法实际定义在父类 `BaseModelLoader` 上（子类不需要重写）。

源码位置：`vllm-main/vllm/model_executor/model_loader/base_loader.py`

```42:82:vllm-main/vllm/model_executor/model_loader/base_loader.py
    @instrument(span_name="Load model")
    def load_model(
        self, vllm_config: VllmConfig, model_config: ModelConfig, prefix: str = ""
    ) -> nn.Module:
        """Load a model with the given configurations."""
        device_config = vllm_config.device_config
        load_config = vllm_config.load_config
        load_device = (
            device_config.device if load_config.device is None else load_config.device
        )
        target_device = torch.device(load_device)
        with set_default_torch_dtype(model_config.dtype):
            with target_device:
                model = initialize_model(
                    vllm_config=vllm_config,
                    model_config=model_config,
                    prefix=prefix,
                )

            log_model_inspection(model)

            logger.debug("Loading weights on %s ...", load_device)
            self.load_weights(model, model_config)

            # Log peak GPU memory after loading weights. This is needed
            # to have test coverage on peak memory for online quantization.
            if current_platform.is_cuda():
                peak_memory = torch.accelerator.max_memory_allocated()
                logger.debug_once(
                    "Peak GPU memory after loading weights: %s GiB",
                    format_gib(peak_memory),
                )

            # Process weights into kernel format. Note that when using online
            # quantization, weights are (typically) quantized as they are loaded.
            if _has_online_quant(model):
                finalize_layerwise_processing(model, model_config)

            process_weights_after_loading(model, model_config, target_device)

        return model.eval()
```

这段代码就是模型加载的「**总剧本**」。我们逐句拆开：

### Step 1：选定目标设备

```python
load_device = (
    device_config.device if load_config.device is None else load_config.device
)
target_device = torch.device(load_device)
```

确定**这个 Worker 要把模型加载到哪个设备**。一般就是当前 Worker 对应的 GPU，比如 `cuda:0`。

### Step 2：进入两个上下文管理器

```python
with set_default_torch_dtype(model_config.dtype):
    with target_device:
        ...
```

- `set_default_torch_dtype(model_config.dtype)`：把 PyTorch 默认的张量数据类型改成模型要用的数据类型（一般是 `torch.bfloat16` 或 `torch.float16`）。这样后面 `nn.Linear(...)` 创建的权重张量会**直接在正确的数据类型下创建**，不用先 fp32 再转。
- `with target_device:`：PyTorch 1.13+ 提供的「设备上下文」，作用类似——在这个 `with` 块里 `nn.Linear(...)` 创建的张量**直接在 GPU 上分配**，不用先在 CPU 创建再 `.to(device)` 拷贝。

> 这两个上下文加起来的效果：在 `with` 块内调用 `nn.Linear(in, out)` 等价于 `nn.Linear(in, out, dtype=torch.bfloat16, device='cuda:0')`。
>
> 这件事**很重要**：因为 LLM 的权重通常几十 GB，如果先在 CPU 创建再拷到 GPU，CPU 内存可能根本装不下；同时也会让加载时间慢上 2 ~ 3 倍。

### Step 3：实例化模型骨架（**只有结构，没有权重**）

```python
model = initialize_model(
    vllm_config=vllm_config,
    model_config=model_config,
    prefix=prefix,
)
```

`initialize_model` 会：

1. 根据 `model_config.hf_config.architectures` 字段（比如 `["Qwen3ForCausalLM"]`）从 `ModelRegistry` 找到对应的类
2. 调用这个类的构造函数 `Qwen3ForCausalLM(vllm_config=..., prefix="")`，得到一个 `nn.Module` 实例
3. 此时模型里所有 `Linear` / `Embedding` 等层都已经创建好了，**张量已经在 GPU 上分配了空间**，但**值是随机数或未初始化**——因为权重还没加载

> 你可以把这一步理解为：「我已经按照配方画好了机器的结构图、所有零件的位置都标好了，但零件本身（也就是权重数值）还没装上去。」

第 2、3 章会专门讲这一步。

### Step 4：加载权重

```python
self.load_weights(model, model_config)
```

这一步开始读 Hugging Face 的权重文件（`.safetensors` 等），把里面的张量按名字对应到模型里的参数，**逐个 `copy_` 到 GPU 上的目标位置**。

这是整个加载过程**最复杂、最耗时**的一步，第 4 章专门讲。

### Step 5：权重后处理

```python
if _has_online_quant(model):
    finalize_layerwise_processing(model, model_config)

process_weights_after_loading(model, model_config, target_device)
```

有些模型加载完权重后还需要做一些处理，比如：

- **量化（Quantization）**：把 fp16 权重压成 int8/int4，并打包成特定的内存布局
- **MLA / MMEncoderAttention 的特殊处理**：这些注意力变体在加载完权重后才能算出某些派生张量

### Step 6：返回 `eval()` 模式的模型

```python
return model.eval()
```

`eval()` 把所有 `nn.Module` 切到推理模式（关闭 dropout、batch norm 用 running stats 等）。LLM 推理永远是 eval 模式，这一行只是稳妥地确保一下。

---

## 1.5 一张图总结整个调用链

```
[Worker.load_model]                         vllm/v1/worker/gpu_worker.py
         │
         ▼
[GPUModelRunner.load_model]                 vllm/v1/worker/gpu/model_runner.py
         │
         │   ① get_model_loader(load_config)
         │     → 默认得到 DefaultModelLoader 实例
         │
         │   ② model_loader.load_model(vllm_config, model_config)
         ▼
[BaseModelLoader.load_model]                vllm/model_executor/model_loader/base_loader.py
         │
         ├── set_default_torch_dtype(dtype) ── 设默认数据类型
         ├── with target_device:             ── 设默认设备
         │
         ├── ┌───────────────────────────────────────────────────────┐
         │   │ A. initialize_model(...)                              │  ← 第 3 章详解
         │   │    ├── get_model_architecture(model_config)           │
         │   │    │    └── model_config.registry.resolve_model_cls() │  ← 第 2 章详解
         │   │    │                                                  │
         │   │    └── model_class(vllm_config=..., prefix=...)       │
         │   │       此时模型骨架完成，权重还是随机数                     │
         │   └───────────────────────────────────────────────────────┘
         │
         ├── ┌──────────────────────────────────────────────────┐
         │   │ B. self.load_weights(model, model_config)        │   ← 第 4 章详解
         │   │    ├── 准备权重文件列表（safetensors）              │
         │   │    ├── 构造 (name, tensor) 生成器                  │
         │   │    └── model.load_weights(weights_iter)          │
         │   │       逐个把权重张量 copy_ 到模型对应参数             │
         │   └──────────────────────────────────────────────────┘
         │
         ├── process_weights_after_loading()  ── 量化等后处理
         │
         ▼
   返回 model.eval()
```

---

## 1.6 配置的关键字段

为了让你对接下来章节的代码有「参数从哪儿来」的直觉，先看一下 `model_config` 里到底装了什么。在实际运行时把它打印出来，关键字段大概长这样：

```text
architectures = ['Qwen3ForCausalLM']                       # 模型类型字符串
model = '/home/.../Qwen3-1.7B'                             # 模型权重所在的目录
parallel_config.tensor_parallel_size = 4                   # TP 切分数
parallel_config.world_size = 4                             # 总进程数（=tp×pp×dp）
parallel_config.rank = 1                                   # 当前 Worker 的 rank（每个 Worker 不同）
dtype = torch.bfloat16                                     # 权重数据类型
quantization = None                                        # 是否量化
max_model_len = 32768                                      # 支持的最大 token 数
```

我们后面要重点关注的就是上面两个加粗字段：

- **`architectures`**：决定 vLLM 用哪个 Python 类来实例化模型——这是注册表机制的入口（第 2 章）
- **`model`**：决定从哪里读权重——这是权重加载机制的入口（第 4 章）

---

## 1.7 小结 & 给下一章的引子

到这里你应该已经能回答：

> Q：vLLM 加载一个模型一共要走几步？
>
> A：3 大步：
> 1. 选 `ModelLoader`（默认 `DefaultModelLoader`）
> 2. 用 `initialize_model` 实例化模型骨架（**有结构，无权重**）
> 3. 用 `load_weights` 把权重灌进去（**结构 + 权重**）

下一章我们要回答的问题：

> 第 2 步里说「**根据 `architectures` 字段找到对应的 Python 类**」，这件事 vLLM 是怎么做到的？为什么不能把所有模型类都 `import` 一下？

答案在 **`ModelRegistry` 注册表**——继续往下读 [`02_model_registry.md`](./02_model_registry.md)。
