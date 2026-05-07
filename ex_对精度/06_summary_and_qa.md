# 第 6 节：本章总结与 QA

## 这一节要讲什么？

本章前面 5 节，你学习了：

1. 什么是精度对齐 / 为什么要做 / 差异从哪里来（第 1 节）
2. 数值衡量指标：绝对、相对、最大、余弦（第 2 节）
3. 用 HuggingFace transformers 搭参考实现（第 3 节）
4. 用 PyTorch forward hook 做逐层对齐（第 4 节）
5. 实战：把 MLP 模型在 vLLM 和 HuggingFace 之间对齐（第 5 节）

这一节我们做三件事：

- **6.1 一页纸总结**：把整套方法压成一张 cheat sheet。
- **6.2 常见错误与调试 checklist**：你跑对精度时最容易卡住的 5 个地方。
- **6.3 QA**：考察题。

---

## 6.1 一页纸总结

### 整体心法

> 精度对齐 = 让待测实现的输出在容忍阈值内**等于**参考实现的输出。

### 标准流程（cheat sheet）

```
1. \u9009\u53c2\u8003\u5b9e\u73b0\uff08HuggingFace transformers\uff09
2. \u4e24\u8fb9\u7ed1\u5b9a\u540c\u4e00\u4efd\u6743\u91cd\u6587\u4ef6
3. \u4e24\u8fb9\u7ed1\u5b9a\u540c\u4e00\u4e2a input_ids\uff08\u624b\u5199\u51fa\u5177\u4f53\u6570\u5b57\uff0c\u4e0d\u8d70 tokenizer\uff09
4. \u4e24\u8fb9\u7edf\u4e00 dtype\uff08\u9996\u9009 fp32\uff09\u3001\u7edf\u4e00 device\u3001\u5173\u968f\u673a\u3001 vLLM \u4fa7\u52a0 enforce_eager=True
5. \u4e24\u8fb9\u90fd\u6ce8\u518c forward hook\uff0c\u6536\u96c6\u4e2d\u95f4\u5f20\u91cf\uff08\u8bb0\u5f97 detach + clone\uff09
6. \u9010\u5c42\u8ba1\u7b97 max_abs_err / max_rel_err / cosine_sim
7. \u627e"\u7b2c\u4e00\u4e2a\u8d85\u9608\u503c"\u7684\u5c42 \u2192 bug \u5728\u90a3\u4e00\u5c42\u6216\u5176\u4e0a\u6e38
8. \u4fee bug \u2192 \u91cd\u8dd1 \u2192 \u76f4\u5230\u5168\u90e8\u8fc7
```

### 阈值速查表

| 场景 | 推荐 atol | 推荐 rtol |
|------|-----------|-----------|
| fp32 vs fp32（同实现） | 0 | 0 |
| fp32 vs fp32（不同实现） | 1e-5 | 1e-5 |
| fp16 vs fp16 | 1e-3 | 1e-3 |
| bf16 vs bf16 | 1e-2 | 1e-2 |
| fp32 vs bf16 | 5e-2 | 5e-2 |

### 「对精度套餐」（vLLM 一侧的安全配置）

```python
LLM(
    model=MODEL_DIR,
    dtype="float32",                # \u8df3\u51fa dtype \u5dee\u5f02
    enforce_eager=True,             # \u8df3\u51fa CUDA Graph \u8def\u5f84
    tensor_parallel_size=1,         # \u8df3\u51fa\u5206\u7247\u5f20\u91cf\u95ee\u9898
)
```

### 误差「症状」识别

| 现象 | 大概率原因 |
|------|------------|
| 第一层 embed_tokens 就错 | 权重文件没加载 / vocab_size 不一致 |
| 某一层突然错，前面都对 | bug 在这一层（权重映射 / 算子实现） |
| 所有层 max_abs 都在 1e-2 量级，比例稳定 | dtype 问题（一边 fp32 一边 bf16） |
| max_abs 是某个常数 | bias 配置错（比如 `bias=False` 写成 `bias=True`） |
| 形状对不上 | 融合算子 / TP 分片 / 转置错 |
| 余弦相似度=1.0 但 max_abs 大 | 整体缩放（漏乘 LayerNorm 的 weight） |
| 第一次跑过、第二次又错 | 没设随机种子 / cudnn benchmark 没关 |

---

## 6.2 常见错误与调试 checklist

### 错误 1：「我跑同一个 prompt 两次结果不一样」

**原因**：

- 没设 `torch.manual_seed`
- `cudnn.benchmark = True`（默认就是 True）
- 模型里有 dropout，没调 `eval()`

**checklist**：

- [ ] `torch.manual_seed(0)` + `torch.cuda.manual_seed_all(0)`
- [ ] `torch.backends.cudnn.deterministic = True`
- [ ] `torch.backends.cudnn.benchmark = False`
- [ ] HF 一侧 `model.eval()`
- [ ] 前向用 `with torch.no_grad():`

### 错误 2：「HF 一侧的 input_ids 和 vLLM 的不一样」

**原因**：tokenizer 在两边可能用了不同的 fast/slow 实现，或者 BPE merges 有微小差异。

**对策**：**直接传 `input_ids` 张量**，绕开 tokenizer。

```python
input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
# HF: hf_model(input_ids=input_ids)
# vLLM: llm.generate(prompt_token_ids=[[1, 2, 3, 4]], ...)
```

### 错误 3：「hook 里拿到的张量形状是 (a, b, c)，参考是 (b, c)」

**原因**：vLLM 的 `model_runner` 在 forward 之前可能把 batch 维度合并掉了（典型是 v1 调度器把多条请求 flatten 成一维 token 序列）。

**对策**：

- 第 5 节 5.6 节我们用的 `LLM.generate(prompt_token_ids=[[...]])` 输入只有 1 条 prompt，避免这个问题。
- 真要做 batch 比对时，去看 vLLM 内部如何 flatten token，再做相应的 reshape 后比对。

### 错误 4：「我加了 hook，但 capture 字典里什么都没有」

**原因**：

- module 名字写错了（`include_pattern` 没匹配到）
- forward 没真的跑（比如 vLLM 没生成 token 就退出了）
- forward 用了 `torch.compile`，hook 不生效（这是 PyTorch 的已知限制）

**checklist**：

- [ ] 在 hook 里加一行 `print(f"hooked {name}")`，看是不是真的被触发
- [ ] 关掉 torch.compile 相关选项
- [ ] vLLM 一侧确认 `enforce_eager=True`

### 错误 5：「hook 改了张量，原 forward 跑挂了」

**原因**：你不小心在 hook 里返回了非 None 值，覆盖了 module 的输出。

**对策**：hook 函数**永远不返回值**（隐式返回 None）。

```python
def hook(mod, inputs, output):
    captured[name] = output.detach().clone()    # \u53ea\u4fdd\u5b58
    # \u4e0d\u8981 return\uff01
```

---

## 6.3 QA：考察题

下面是一组涵盖本章重点内容的考察题。**先自己尝试回答，再对照后面的参考答案**。

### Q1（基础概念）
为什么对精度时不能用 `torch.equal(a, b)` 判断「是否一致」？

<details><summary>展开答案</summary>

`torch.equal` 要求**逐元素严格相等**。但浮点运算几乎不可能完全相等——同一个数学公式用不同顺序计算（比如 `(a+b)+c` vs `a+(b+c)`）就会有最低几位的差异。所以工程上必须用「容忍阈值」（`torch.allclose` 或自己算 max_abs_error 比较）。
</details>

### Q2（指标理解）
两个张量 a 和 b：a = `[1.0, 2.0, 3.0]`, b = `[1.0, 2.0, 3.001]`。

(a) `torch.allclose(a, b, atol=1e-3, rtol=0)` 的结果是？
(b) `torch.allclose(a, b, atol=0, rtol=1e-3)` 的结果是？
(c) `torch.allclose(a, b, atol=1e-4, rtol=1e-4)` 的结果是？

<details><summary>展开答案</summary>

判定式：`|a - b| <= atol + rtol * |b|`

差异张量是 `[0, 0, 0.001]`。

(a) `atol=1e-3, rtol=0`：阈值是 `1e-3 + 0 = 1e-3`。第三个元素 0.001 ≤ 0.001，**True**。
(b) `atol=0, rtol=1e-3`：阈值对每个元素分别是 `[1e-3, 2e-3, 3e-3]`。第三个元素 0.001 ≤ 3e-3，**True**。
(c) `atol=1e-4, rtol=1e-4`：第三个元素阈值是 `1e-4 + 3e-4 = 4e-4`。0.001 > 4e-4，**False**。
</details>

### Q3（dtype 与阈值）
你的 vLLM 用 bf16 跑 Qwen3，HF 一侧用 fp32 跑。比对 logits 时发现 max_abs_error = 8e-2，max_rel_error = 1e-3，余弦相似度 = 0.9999。请问这个「不对齐」是 bug 吗？

<details><summary>展开答案</summary>

**不一定是 bug**。

bf16 vs fp32 的合理 max_abs 量级在 5e-2 ~ 1e-1（参考阈值表）。你的实测值 8e-2 落在这个区间内。

更进一步看：max_rel_error 只有 1e-3、cosine_sim 几乎 = 1，说明**两侧输出的方向几乎完全一致**，差异只在数值大小的最低位。这是 bf16 精度天花板带来的合理差异。

**正确做法**：
1. 先把两侧都改成 fp32 跑一次，看是否 max_abs < 1e-5。
2. 如果 fp32 下能对齐，那 bf16 下的 8e-2 就是合理差异，**确认通过**。
3. 如果 fp32 下也不对齐，那是 bug，回去逐层定位。
</details>

### Q4（forward hook 原理）
PyTorch 的 forward hook 为什么能在「不改源码」的情况下抓出中间张量？这背后利用了什么机制？

<details><summary>展开答案</summary>

`nn.Module.__call__` 在调用真正的 `forward` 前后会自动触发已注册的 pre-hook 和 forward-hook。所有用 PyTorch 写的模块（`nn.Linear`、`nn.LayerNorm`、自定义 `nn.Module` 子类）都通过 `__call__`（而不是直接调用 `forward`）被调用，所以 hook 一定会被执行。

具体地，注册一个 forward hook 等价于把一个回调函数加进 `module._forward_hooks` 这个有序字典。每次 `__call__` 跑完 `forward()` 后，PyTorch 会遍历这个字典依次调用，把 `(module, inputs, output)` 三元组传给回调。

**前提**：必须通过 `module(x)` 调用，**不能**直接 `module.forward(x)`。直接调 forward 会绕过 `__call__`，hook 不会触发。
</details>

### Q5（vLLM 特性）
为什么对精度时一定要给 vLLM 加 `enforce_eager=True`？

<details><summary>展开答案</summary>

vLLM 默认会用 **CUDA Graph** 来加速推理（把一系列 GPU 操作录制成一个图，每次 forward 直接 replay）。CUDA Graph 路径下：

1. 中间张量的内存地址和分配时机不同，hook 拿到的可能是「重复使用的 buffer」，里面是上一次的内容。
2. 某些算子的执行顺序会被 graph 优化器调整，可能引入与 eager 不同的数值结果。
3. 第一次 capture 时和后续 replay 时走的代码路径有差异，影响首次比对结果。

`enforce_eager=True` 关掉 CUDA Graph，强制走「eager 模式」（每个算子立即执行）——这与 HF 的 forward 行为一致，hook 也能正常工作。
</details>

### Q6（TP 与对精度）
你给 vLLM 设了 `tensor_parallel_size=2`，然后在 `qkv_proj` 上挂 hook。rank0 上抓到的张量形状和 HF 的 `q_proj` 输出一致吗？

<details><summary>展开答案</summary>

**不一致**。两个原因：

1. vLLM 的 `qkv_proj` 是**融合算子**（`QKVParallelLinear`），它的输出是 q、k、v 三个张量在最后一维上的拼接。HF 的 `q_proj` 只输出 q。
2. TP=2 下，rank0 的 `qkv_proj` **只持有一半的头**（按 num_heads 切的），所以输出维度只有 HF 一半。

形状对应（设 hidden=2048，num_heads=16，head_dim=128）：

- HF q_proj 输出：`[seq, 16 * 128] = [seq, 2048]`
- vLLM rank0 qkv_proj 输出：`[seq, 8 * 128 * 3] = [seq, 3072]`（一半的头 × 3）

**正确做法**：
- 单卡（tensor_parallel_size=1）下做 block 内部对齐
- 多卡下只做 block 之间的对齐（block 输出已经做完 all-reduce，是完整张量）
</details>

### Q7（误差累积）
你跑出对精度报告，第 1 层 max_abs=1e-5，第 5 层 max_abs=1e-3，第 10 层 max_abs=1e-1。这是 bug 吗？

<details><summary>展开答案</summary>

**取决于差异是「平滑增长」还是「跳跃增长」**。

如果是平滑增长（每一层差异是上一层的 1.5 ~ 3 倍），那是**正常的误差累积**——每层的算子放大上一层的误差，符合 Transformer 的典型行为。

如果是跳跃增长（比如第 4 层 1e-5、第 5 层突然 1e-2），那 **bug 在第 5 层**——它不是合理累积，而是这一层引入了新的错误。

**诊断方法**：算「每层 delta」，即 `delta_i = err_i - err_{i-1}`。如果 delta 随层数大致平稳，是正常累积；如果某一层 delta 暴增，那一层就是 bug 所在。
</details>

### Q8（综合）
你接入了一个新的 `XxxForCausalLM` 模型，跑对精度发现：

- embed_tokens 通过
- layer 0 attention 后通过
- layer 0 MLP 后**不通过**，max_abs = 0.5
- 之后所有层都不通过

请用最少 3 步定位 bug 的可能位置。

<details><summary>展开答案</summary>

**Step 1**：确认 bug 在第 0 层 MLP 子块内（embed 通过、attention 通过、MLP 不通过）。

**Step 2**：在 MLP 子块内部继续挂 hook，把 `gate_proj`、`up_proj`、`down_proj`、`act_fn` 都挂上：
- 如果 `gate_proj` 或 `up_proj` 输出不对：检查权重映射（HF 的 `gate_proj.weight` 是不是正确加载到 vLLM 的融合算子 `gate_up_proj` 的前一半？）
- 如果 `act_fn` 输出不对：检查激活函数选错了（SwiGLU vs SiLU）
- 如果 `down_proj` 输出不对、且前面都对：检查 `down_proj` 权重的加载、是不是切分维度搞错了

**Step 3**：定位到具体子模块后，**直接打印权重张量的前几行**和 HF 一侧的对应权重比对：

```python
print(vllm_model.model.layers[0].mlp.gate_up_proj.weight[:2, :4])
print(hf_model.model.layers[0].mlp.gate_proj.weight[:2, :4])
```

如果数值对不上，bug 就是「权重加载位置或 shard 索引错误」。
</details>

---

## 6.4 一些「下一步」

读完本章后，你具备了对精度的核心能力。但真实工程中，还有几个进阶话题值得继续探索：

1. **量化模型对精度（Quantization Alignment）**：当 vLLM 用 INT8/INT4/FP8 量化时，参考实现仍然是 fp32。怎么定义「合理误差」？通常用 perplexity（困惑度）或下游任务准确率而不是 atol。
2. **TP / PP 下的对精度**：本章我们一律单卡。多卡下的 all-reduce 顺序差异、环路通信引入的 bit-level 差异该怎么处理？
3. **逻辑 vs 数值**的区分：有时输出方向完全对（cosine = 1），但绝对差很大——这往往不是 bug，是合理的 dtype/算子差异。学会分辨它们才能不被误报骗到。
4. **CI 中的精度回归测试**：把对精度脚本接进 CI，每次 PR 自动跑，能极大降低线上推理「悄悄变错」的风险。

---

## 6.5 完整知识 checklist

在你认为掌握了本章之后，对照下面的 checklist 自查：

- [ ] 我能用一句话解释「精度对齐」是什么。
- [ ] 我知道至少 4 种数值衡量指标（绝对、相对、最大、余弦），并知道每种适用什么场景。
- [ ] 我知道 `torch.allclose(a, b, atol, rtol)` 的判定式 `|a-b| <= atol + rtol * |b|`。
- [ ] 我能给出 fp32 / fp16 / bf16 下的合理对齐阈值。
- [ ] 我能讲清楚搭参考实现的「4 个一致性约束」（权重、dtype、device、输入）。
- [ ] 我能写出一个 `register_forward_hook` 的最小例子。
- [ ] 我知道为什么 hook 里要 `detach().clone()`。
- [ ] 我知道 vLLM 一侧的「对精度套餐」是 `dtype="float32" + enforce_eager=True + tensor_parallel_size=1`。
- [ ] 我知道「找第一个出问题的层」就是逐层对齐的核心方法论。
- [ ] 我能从「症状」（误差量级、形状、cosine 值）反推可能的 bug 类型。
- [ ] 我能独立完成一次完整的对精度流程，并定位至少一个故意制造的 bug。

如果以上都打勾，恭喜你——你已经掌握了 vLLM 开发里**最重要也最容易被忽视**的工程技能。

---

## 6.6 章节闭环

- 第 1 节：对精度是什么、为什么做、差异从哪里来
- 第 2 节：怎么衡量误差
- 第 3 节：怎么搭参考实现
- 第 4 节：怎么收集中间张量
- 第 5 节：动手把 MLP 对到一致
- 第 6 节：总结 + checklist + QA

下一次你接入新模型、改算子、改调度器时，记得回到这一章——它会帮你避免那些**让程序跑通但答案错误**的最痛苦的 bug。
