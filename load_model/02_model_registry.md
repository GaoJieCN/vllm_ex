# 第 2 章：模型注册表 ModelRegistry 机制

## 这一章要讲什么？

第 1 章我们停在了一个问题上：

> vLLM 拿到 `architectures = ["Qwen3ForCausalLM"]` 这个**字符串**，是怎么找到对应的**Python 类**`Qwen3ForCausalLM` 并实例化的？

这一章就是回答这个问题。具体会讲：

- 为什么需要一个「注册表（Registry）」？为什么不能 `import vllm.model_executor.models.*` 一把梭？
- 注册表里存的是什么数据结构？
- 字符串 `"Qwen3ForCausalLM"` 在注册表里怎么被解析成具体的类？
- 如果我想给 vLLM 加一个新模型，**只需要往注册表里加一行**——这一行长什么样？

读完这一章你就理解了**为什么注册新模型这么简单**——因为 vLLM 的模型管理本质上就是一个**字符串到 (模块路径, 类名)** 的映射表。

---

## 2.1 为什么需要注册表？

我们先反过来想：如果**没有注册表**，那要支持几百个模型，最朴素的写法就是这样的 `if-elif` 大长链：

```python
def get_model_class(arch_name):
    if arch_name == "Qwen3ForCausalLM":
        from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
        return Qwen3ForCausalLM
    elif arch_name == "LlamaForCausalLM":
        from vllm.model_executor.models.llama import LlamaForCausalLM
        return LlamaForCausalLM
    elif arch_name == "Qwen2ForCausalLM":
        ...
    # 还有几百个 elif ...
    else:
        raise ValueError(f"Unknown arch {arch_name}")
```

这种写法的痛点：

1. **代码奇丑无比**：几百个 `elif` 没有可读性。
2. **import 副作用太大**：每个模型文件 `import` 时都会触发依赖（比如 `transformers.Qwen3Config`、`flash_attn` 等），把所有模型一次性 `import` 进来意味着一启动 vLLM 就要加载几十秒。
3. **新增模型要改主路径**：每加一个模型都要改 `get_model_class` 这个函数，容易冲突。

注册表的核心思想就是：

> **不在主路径里写 `if-elif`，而是用一个字典（dict）来管理「字符串 → 类」的映射**。
>
> 而且这个字典里**不直接存类**，存的是「这个类在哪个模块里、叫什么名字」——只有真正要用时才 `import` 这个模块。这就是**懒加载（lazy loading）**。

---

## 2.2 全局注册表实例 `ModelRegistry`

源码位置：`vllm-main/vllm/model_executor/models/registry.py`

注册表的最终实例化在文件末尾：

```1304:1312:vllm-main/vllm/model_executor/models/registry.py
ModelRegistry = _ModelRegistry(
    {
        model_arch: _LazyRegisteredModel(
            module_name=f"vllm.model_executor.models.{mod_relname}",
            class_name=cls_name,
        )
        for model_arch, (mod_relname, cls_name) in _VLLM_MODELS.items()
    }
)
```

这里有两个关键对象：

| 对象 | 角色 |
|---|---|
| `_VLLM_MODELS` | 一个原始字典，key 是模型架构名字符串（`"Qwen3ForCausalLM"`），value 是一个二元组 `(模块相对路径, 类名)` |
| `_ModelRegistry` | 注册表的类。它内部用一个 `models: dict[str, _LazyRegisteredModel]` 字段管理所有注册项，并提供 `resolve_model_cls()` 等查询接口 |
| `_LazyRegisteredModel` | 一个**懒加载条目**。只存模块路径和类名两个字符串，**不真正 import 模块**；只有当你调用它的 `load_model_cls()` 时才会动态 import |

我们先看看 `_VLLM_MODELS` 长什么样。

### 2.2.1 `_VLLM_MODELS`：原始映射字典

```656:667:vllm-main/vllm/model_executor/models/registry.py
_VLLM_MODELS = {
    **_TEXT_GENERATION_MODELS,
    **_EMBEDDING_MODELS,
    **_LATE_INTERACTION_MODELS,
    **_REWARD_MODELS,
    **_TOKEN_CLASSIFICATION_MODELS,
    **_SEQUENCE_CLASSIFICATION_MODELS,
    **_MULTIMODAL_MODELS,
    **_SPECULATIVE_DECODING_MODELS,
    **_TRANSFORMERS_SUPPORTED_MODELS,
    **_TRANSFORMERS_BACKEND_MODELS,
}
```

vLLM 把模型按用途分了若干类（文本生成、嵌入、奖励模型、序列分类、多模态、推测解码……），每一类都是一个独立字典，最后用 `**` 解包合并成一个大字典。

我们重点看 `_TEXT_GENERATION_MODELS`（普通的因果语言模型都在这里）：

```70:200:vllm-main/vllm/model_executor/models/registry.py
_TEXT_GENERATION_MODELS = {
    # [Decoder-only]
    "AfmoeForCausalLM": ("afmoe", "AfmoeForCausalLM"),
    "ApertusForCausalLM": ("apertus", "ApertusForCausalLM"),
    "AquilaModel": ("llama", "LlamaForCausalLM"),
    "AquilaForCausalLM": ("llama", "LlamaForCausalLM"),  # AquilaChat2
    ...
    "Qwen2ForCausalLM": ("qwen2", "Qwen2ForCausalLM"),
    "Qwen3ForCausalLM": ("qwen3", "Qwen3ForCausalLM"),
    ...
}
```

每一项都是一个三元组结构 `arch_name: (mod_relname, cls_name)`。比如：

```
"Qwen3ForCausalLM"  →  ("qwen3", "Qwen3ForCausalLM")
   │                       │           │
   │                       │           └─ 类名（在该模块里）
   │                       └─ 模块的相对名字（实际文件: vllm/model_executor/models/qwen3.py）
   └─ 配置文件 architectures 字段里出现的字符串
```

> **小知识**：Hugging Face 的 `config.json` 里有一个字段 `architectures: [...]`，是 transformers 库训练时自动写入的「这个权重对应哪个模型类」的标记。vLLM 把这个字符串作为唯一索引。

### 2.2.2 转换成 `_LazyRegisteredModel` 的字典

回到 1304 行：

```python
ModelRegistry = _ModelRegistry(
    {
        model_arch: _LazyRegisteredModel(
            module_name=f"vllm.model_executor.models.{mod_relname}",
            class_name=cls_name,
        )
        for model_arch, (mod_relname, cls_name) in _VLLM_MODELS.items()
    }
)
```

这里做了两件事：

1. 把每一项的二元组 `("qwen3", "Qwen3ForCausalLM")` 包装成 `_LazyRegisteredModel`，并把模块名补全为完整的 Python 路径 `"vllm.model_executor.models.qwen3"`。
2. 把这个字典传给 `_ModelRegistry(...)` 构造一个全局唯一的注册表实例。

> 注意 `ModelRegistry` 是一个**全局变量**（模块级别的实例），整个 vLLM 进程里只有一个。任何地方想查模型，都用 `from vllm.model_executor.models.registry import ModelRegistry` 拿到它。

---

## 2.3 懒加载条目 `_LazyRegisteredModel`

源码位置：`vllm-main/vllm/model_executor/models/registry.py:780`

```780:887:vllm-main/vllm/model_executor/models/registry.py
@dataclass(frozen=True)
class _LazyRegisteredModel(_BaseRegisteredModel):
    """
    Represents a model that has not been imported in the main process.
    """

    module_name: str
    class_name: str

    @staticmethod
    def _get_cache_dir() -> Path:
        return Path(envs.VLLM_CACHE_ROOT) / "modelinfos"
    ...
    def load_model_cls(self) -> type[nn.Module]:
        mod = importlib.import_module(self.module_name)
        return getattr(mod, self.class_name)
```

注意最后那个 `load_model_cls`。它就是「**真正 import 模块、拿到类**」的关键代码：

```python
def load_model_cls(self) -> type[nn.Module]:
    mod = importlib.import_module(self.module_name)   # 动态导入 vllm.model_executor.models.qwen3
    return getattr(mod, self.class_name)              # 从模块里取属性 Qwen3ForCausalLM
```

> `importlib.import_module(s)` 是 Python 标准库的功能，效果等价于 `import s`，但是 `s` 是一个**字符串**。这就让我们能用「字符串」表示「类」，从而把所有模型用一个 dict 管起来。

**关键点**：在 vLLM 主进程启动时，**这个 `load_model_cls` 不会被调用**——所以 `qwen3.py`、`llama.py` 这些模型实现文件都没被 `import`，自然也不会触发它们的依赖。

只有当用户真的指定 `--model Qwen3-...` 启动 vLLM 时，**才会**对 `"Qwen3ForCausalLM"` 这一项调用 `load_model_cls`，这时才发生 import。这就是「懒加载」。

> 类比：注册表就像图书馆的目录卡片柜。卡片上写着「《PagedAttention》在第 3 排第 5 层」。你要读那本书时，按卡片去拿，不用一开始就把整个图书馆所有书都搬到桌上。

---

## 2.4 `_ModelRegistry`：注册表本体

源码位置：`vllm-main/vllm/model_executor/models/registry.py:917`

```916:968:vllm-main/vllm/model_executor/models/registry.py
@dataclass
class _ModelRegistry:
    # Keyed by model_arch
    models: dict[str, _BaseRegisteredModel] = field(default_factory=dict)

    def get_supported_archs(self) -> Set[str]:
        return self.models.keys()

    def register_model(
        self,
        model_arch: str,
        model_cls: type[nn.Module] | str,
    ) -> None:
        """
        Register an external model to be used in vLLM.
        ...
        """
        if not isinstance(model_arch, str):
            msg = f"`model_arch` should be a string, not a {type(model_arch)}"
            raise TypeError(msg)

        if model_arch in self.models:
            logger.warning(
                "Model architecture %s is already registered, and will be "
                "overwritten by the new model class %s.",
                model_arch,
                model_cls,
            )

        if isinstance(model_cls, str):
            split_str = model_cls.split(":")
            if len(split_str) != 2:
                msg = "Expected a string in the format `<module>:<class>`"
                raise ValueError(msg)

            model = _LazyRegisteredModel(*split_str)
        elif isinstance(model_cls, type) and issubclass(model_cls, nn.Module):
            model = _RegisteredModel.from_model_cls(model_cls)
        else:
            msg = (
                "`model_cls` should be a string or PyTorch model class, "
                f"not a {type(model_arch)}"
            )
            raise TypeError(msg)

        self.models[model_arch] = model
```

这个类的两个核心 API：

### `register_model(model_arch, model_cls)`

**对外暴露**给第三方注册新模型用的方法。第三方有两种注册方式：

1. **传一个真正的类**（已经 import 进来）：
   ```python
   from my_pkg.my_model import MyModel
   ModelRegistry.register_model("MyModelForCausalLM", MyModel)
   ```
2. **传一个字符串路径**（推荐，避免提前触发 CUDA 初始化）：
   ```python
   ModelRegistry.register_model("MyModelForCausalLM", "my_pkg.my_model:MyModel")
   ```

第二种方式会被解析成 `_LazyRegisteredModel(module_name="my_pkg.my_model", class_name="MyModel")`，等到真正用时才 import。

> **为什么字符串方式更好？** 注释里有一句话：
>
> > 这是有用的，避免了在 import model 时初始化 CUDA，从而避免相关的错误：`RuntimeError: Cannot re-initialize CUDA in forked subprocess`
>
> vLLM 用 `multiprocessing.fork` 创建 Worker 子进程。如果父进程 import 时已经初始化了 CUDA（很多模型代码 import 就会摸 CUDA），子进程 fork 出来后再用 CUDA 就会报错。懒加载完美回避这个问题。

### `resolve_model_cls(architectures, model_config)` —— 字符串到类的真正解析

源码位置：`vllm-main/vllm/model_executor/models/registry.py:1161`

```1161:1213:vllm-main/vllm/model_executor/models/registry.py
    def resolve_model_cls(
        self,
        architectures: str | list[str],
        model_config: ModelConfig,
    ) -> tuple[type[nn.Module], str]:
        if isinstance(architectures, str):
            architectures = [architectures]
        if not architectures:
            raise ValueError("No model architectures are specified")

        # Require transformers impl
        if model_config.model_impl == "transformers":
            ...

        # Fallback to transformers impl (after resolving convert_type)
        if (
            all(arch not in self.models for arch in architectures)
            and model_config.model_impl == "auto"
            and getattr(model_config, "convert_type", "none") == "none"
        ):
            ...

        for arch in architectures:
            normalized_arch = self._normalize_arch(arch, model_config)
            model_cls = self._try_load_model_cls(normalized_arch)
            if model_cls is not None:
                return (model_cls, arch)

        # Fallback to transformers impl (before resolving runner_type)
        ...

        return self._raise_for_unsupported(architectures)
```

这段代码看着复杂，**主路径只有 4 行**（中间那段 `for arch in architectures:`）。其他都是各种特殊情况的回退（fallback）：

- 用户强制要求用 transformers 后端？走 transformers 实现。
- 注册表里完全没有？回退到 transformers 实现（只要装了对应版本）。
- 想把一个生成模型改造成嵌入模型 / 分类模型？走 `convert_type` 的路径。

我们先**只看主路径**——它做的事情：

```python
for arch in architectures:                                    # 通常 architectures 只有 1 个
    normalized_arch = self._normalize_arch(arch, model_config)  # 归一化（处理一些别名）
    model_cls = self._try_load_model_cls(normalized_arch)       # 真正去注册表查
    if model_cls is not None:
        return (model_cls, arch)
```

`_try_load_model_cls` 内部：

```889:902:vllm-main/vllm/model_executor/models/registry.py
@lru_cache(maxsize=128)
def _try_load_model_cls(
    model_arch: str,
    model: _BaseRegisteredModel,
) -> type[nn.Module] | None:
    from vllm.platforms import current_platform

    current_platform.verify_model_arch(model_arch)
    try:
        return model.load_model_cls()
    except Exception:
        logger.exception("Error in loading model architecture '%s'", model_arch)
        return None
```

这里就是关键的 `model.load_model_cls()` 调用——**第一次进入**会触发 `importlib.import_module("vllm.model_executor.models.qwen3")` 真正把 `qwen3.py` 加载进来。

返回值是一个二元组 `(model_cls, arch)`：

```python
(model_cls, arch) = (Qwen3ForCausalLM, "Qwen3ForCausalLM")
#                    ↑                  ↑
#                    类对象（未实例化）   原始的架构名字符串
```

---

## 2.5 整个解析过程的图解

把上面所有内容串成一张图：

```
config.json
  {"architectures": ["Qwen3ForCausalLM"]}
        │
        ▼
ModelConfig.hf_config.architectures = ["Qwen3ForCausalLM"]
        │
        ▼
get_model_architecture(model_config)               vllm/model_executor/model_loader/utils.py
        │
        │  调用 model_config.registry.resolve_model_cls(architectures, model_config)
        ▼
_ModelRegistry.resolve_model_cls(...)              vllm/model_executor/models/registry.py
        │
        │  for arch in architectures:
        │       normalized = self._normalize_arch(arch)
        │       cls = self._try_load_model_cls(normalized)
        │
        ▼
_try_load_model_cls("Qwen3ForCausalLM")
        │  从 self.models 字典找到对应的 _LazyRegisteredModel
        │  调用它的 load_model_cls()
        ▼
_LazyRegisteredModel.load_model_cls()
        │
        │  mod = importlib.import_module("vllm.model_executor.models.qwen3")
        │      ↓
        │      ⚡ 第一次执行：vllm/model_executor/models/qwen3.py 被真正 import
        │      ↓
        │      此时 transformers.Qwen3Config / flash_attn 等依赖被加载
        │
        │  return getattr(mod, "Qwen3ForCausalLM")
        ▼
拿到 Qwen3ForCausalLM 这个类（type 对象，未实例化）
        │
        │  返回到 initialize_model
        ▼
model = Qwen3ForCausalLM(vllm_config=..., prefix="")    ← 第 3 章的内容
```

---

## 2.6 `model_config.registry` 的来历（小补丁）

你可能注意到代码里写的是 `model_config.registry.resolve_model_cls(...)`，而不是直接 `ModelRegistry.resolve_model_cls(...)`。

`model_config.registry` 实际上**就是**全局的那个 `ModelRegistry`，只是挂在 `ModelConfig` 上方便调用。所以两种写法效果相同。

> 这是 vLLM 的一个常见模式：把一些全局对象（注册表、tokenizer 等）作为 attribute 挂到 config 对象上，避免到处 import。

---

## 2.7 想要新增模型，往注册表里加什么？

到这里你应该能猜到答案了。**最简单的方式**就是：在 `_TEXT_GENERATION_MODELS`（或对应类别的字典）里加一行：

```python
_TEXT_GENERATION_MODELS = {
    ...
    "Qwen3ForCausalLM": ("qwen3", "Qwen3ForCausalLM"),
    "MLPForCausalLM":   ("mlp",   "MLPForCausalLM"),    # ← 新增这一行
    ...
}
```

含义是：

- 配置文件里 `"architectures": ["MLPForCausalLM"]` 的模型，从 `vllm/model_executor/models/mlp.py` 文件里 import 名为 `MLPForCausalLM` 的类。

这一行加完之后，你还需要：

1. 真的写出 `vllm/model_executor/models/mlp.py` 这个文件（第 5 章会手把手讲）
2. 在该文件中实现 `MLPForCausalLM` 类，继承 `nn.Module`，并实现：
   - `__init__(self, *, vllm_config, prefix="")`：构造模型骨架
   - `forward(...)`：前向传播
   - `load_weights(weights)`：加载权重（**这是难点**）

第 3 章会讲怎么写 `__init__`，第 4 章会讲怎么写 `load_weights`，第 5 章把这些拼起来跑一个完整的例子。

> **替代方案：注册表外注册**
>
> 如果你不想去改 vLLM 源码，可以在自己代码里这样写：
>
> ```python
> from vllm.model_executor.models.registry import ModelRegistry
> ModelRegistry.register_model("MLPForCausalLM", "my_pkg.my_mlp:MLPForCausalLM")
> ```
>
> 这种写法适合二次开发。但作为入门教程，我们用「直接改源码」的方式，因为它最直观。

---

## 2.8 小结

- 注册表（`ModelRegistry`）是一个 `dict[str, _LazyRegisteredModel]`，key 是模型架构字符串，value 是「这个模型类在哪里」的元信息。
- 用「**懒加载**」是为了避免启动时把所有模型类都 import 进来——不只是慢，更会触发 CUDA 初始化等副作用。
- 「字符串到类」的查找入口是 `_ModelRegistry.resolve_model_cls()`，最终落到 `_LazyRegisteredModel.load_model_cls()`，调用 `importlib.import_module(...)` + `getattr(...)`。
- 想加新模型，最少只需要在 `_VLLM_MODELS`（或对应的子字典）里**加一行**。

下一章我们看：拿到 `Qwen3ForCausalLM` 这个**类对象**之后，vLLM 是怎么用它构造一个**实例**的——也就是 [`03_initialize_model.md`](./03_initialize_model.md)。
