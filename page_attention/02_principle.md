# 第 2 章：PagedAttention 的核心原理

> 这一章不看一行代码，先彻底想明白"分页"在 KV cache 上是怎么落地的。

## 2.1 把整块 KV cache 切成"页"

**约定**：

- `block_size`：一个 KV block 能装多少个 token 的 K/V。常用值是 **16**（vLLM 默认）。也支持 8、32。
- 假设模型有 `L` 层、`H` 个 KV head、`d` 维 head（`head_size`）。
- 一个 KV block 的物理大小 ≈ `2 (K and V) × num_kv_heads × head_size × block_size × dtype_bytes`。
  - 例：LLaMA-7B + fp16 + block_size=16 → `2 × 32 × 128 × 16 × 2 = 256 KB / layer`。

### 这个公式里每个变量到底是啥？

公式在数：**一个 KV block 占多少字节**。我们把它拆开一层一层数：

| 因子 | 含义 | LLaMA-7B 取值 | 为什么乘它？ |
|------|------|--------------|--------------|
| `2` | 一个常数，"K 和 V 各一份" | `2` | 每个 token 既要存 key 向量也要存 value 向量，所以同一个 block 实际是 2 份对称的存储（vLLM 内部确实就把它们叫成 `key_cache` 和 `value_cache` 两个张量） |
| `num_kv_heads` | KV head 的数量。Multi-Head Attention 里 attention 是被切成多个独立"头"并行算的，每个头有自己的 K/V 子空间 | `32` | 每个 head 都要单独存 K、V，所以 head 数越多 KV cache 越大。GQA/MQA 模型这里会显著减小（比如 LLaMA-3-70B 只有 `8`） |
| `head_size` | 每个 head 内 K/V 向量的维度，也就是公式 `Attn = softmax(QK^T / √d) V` 里那个 `d` | `128` | 每个 token 在每个 head 里占 `head_size` 个浮点数 |
| `block_size` | 一个 block 装多少个 token | `16` | 因为分页！每页装 `block_size` 个 token 的 K/V。改这个值，block 大小线性变化 |
| `dtype_bytes` | 单个数值占的字节数 | `2`（fp16/bf16） | fp16 = 2 byte，fp32 = 4 byte，fp8 = 1 byte。量化 KV cache 就是把这个数变小（fp8 直接砍一半显存） |

把它们乘起来读一遍中文：

> 「**2 份**（K 和 V）× **32 个**（kv head）× **128 维**（每个头的向量维度）× **16 个 token**（一页能装多少）× **2 字节**（fp16）= 262 144 字节 = **256 KB**」

也就是：**一个 LLaMA-7B + fp16 + block_size=16 的 KV block，每层占 256 KB 显存。**

> 注意上面说的是 **一层**。LLaMA-7B 有 `L = 32` 层，每一层都有自己独立的一份 KV cache，所以"全部层加起来一个 block 的开销" = `256 KB × 32 = 8 MB`。但 vLLM 是**每层各自分页管理**的（共享同一张 block_table），所以分配/释放时仍然以"单层 256 KB"为最小颗粒。

### 几个直接对应的 PyTorch 张量 shape

第 3 章会展开讲，这里先做对应方便记忆：

```python
# 单层
key_cache.shape   == (num_blocks, num_kv_heads, head_size / x, block_size, x)
value_cache.shape == (num_blocks, num_kv_heads, head_size,        block_size)
```

各维度含义：

- `num_blocks`：当前层显存里能装下的 block 总数（引擎启动时就固定，比如 60000）。
- `num_kv_heads`：KV head 的数量（LLaMA-7B = 32）。
- `head_size`：每个 head 的向量维度（LLaMA-7B = 128）。
- `block_size`：一个 block 装多少个 token（vLLM 默认 16）。
- `x`：仅 `key_cache` 有，`x = 16 / dtype_bytes`，是为向量化访存把 `head_size` 维拆成 `head_size/x` 个长度为 `x` 的小段。fp16 时 `x = 8`。这部分会在第 3 章详细讲。

最外层的 `num_blocks` 表示"总共有多少个 block"，**剩下的维度描述的就是"一个 block 内部"**。把一个 block 内的元素数全乘起来：

### 改一个变量会怎么影响显存？

理解每个因子后，再看一些常见调参就秒懂：

- **block_size 16 → 32**：每个 block 翻倍，但同样总显存下你能容纳的 token 总数不变（一个 block 装更多 token）；只是分页粒度变粗，内部碎片会变多一点点。
- **fp16 → fp8**：`dtype_bytes` 从 2 变 1 → 整个 KV cache 直接减半。这是 vLLM 支持 `kv_cache_dtype="fp8"` 的根本动机。
- **MHA → GQA**：`num_kv_heads` 大幅缩小（比如 32 → 8），KV cache 缩小 4 倍。这就是为什么现代大模型都改用 GQA。
- **加层数 L**：每多一层就多一份完整的 `(num_blocks, ...)` 张量，KV cache 总大小 `× L` 倍增长。

> 这里有个细节：vLLM 中 **每一层 都有一份独立的 KV cache 张量**，不同层之间是分别管理的。但每一层共用同一套 `block_table`（也就是说，所有层的 block 编号都对得上）。这点会在第 3 章讲清楚。

**所有这些 block 拼成一个全局"物理 block 池"**（简称 block pool），整个推理过程中显存不再申请释放，只在 block pool 里搬指针：

```
显存中实际存在的张量（每层一份）：
key_cache:   shape = [num_blocks, ...]
value_cache: shape = [num_blocks, ...]

num_blocks 在引擎启动时就根据 GPU 剩余显存算好了，比如 80GB A100 上能塞 1 万多个 block。
```

---

## 2.2 每条序列拿一张"块表"

每条 sequence（从 vLLM 调度器视角是一个 `Request`）有一个属于自己的整数列表，叫 **block_table**：

```python
# 假设 block_size = 4
seq.block_table = [block_id_0, block_id_1, block_id_2, ...]
#                  └────────┘  └────────┘  ...
#                    存逻辑   存逻辑
#                    token   token
#                    0..3    4..7
```

也就是说：

- **逻辑 token i** 在 block_table 的第 `i // block_size` 项里；
- 在那个物理 block 里的偏移是 `i % block_size`。

像 OS 里 `(virtual_addr) → (page_number, offset)` 的拆分一样。

---

## 2.3 写入：reshape & cache（prefill 与 decode 都要做）

**前提：模型已经把当前 batch 里所有 token 的 K/V 算出来了**，shape 是 `[num_tokens, num_kv_heads, head_size]`。我们要把它们"散播"到 block pool 里正确的位置。

vLLM 不直接给 `reshape_and_cache_kernel` 喂 block_table——而是先把每个 token 要写到的"具体物理位置"算出来，存到一个一维数组里：

```python
slot_mapping[i] = block_table[seq_of_i][i // block_size] * block_size + (i % block_size)
```

`slot_mapping` 长度等于 batch 里 token 总数，每一项都是「物理 KV block 池里的全局槽位 id」。

然后调用 `reshape_and_cache_kernel`（见第 6 章），这个 kernel 让每个 CUDA 线程块（thread block，注意不是 KV block）处理一个 token：

> 「我是第 `token_idx` 个 token，去 `slot_mapping[token_idx]` 找到我该住的位置，然后把我的 K、V 拷过去。」

> 这里"为什么不直接传 `block_table` 而要先展平成 `slot_mapping`"的完整推导见番外篇 [`02_ex_写入.md`](./02_ex_写入.md)，那篇也讲清了"CUDA 线程块"和"KV block"两个 block 的撞名问题。

---

## 2.4 计算：paged attention（每次 decode 一次）

decode 阶段每次只产生一个新 token，对每个序列：

1. 这个新 token 提供一个 `q`（每个 head 一个 `head_size` 维向量）；
2. 它要和**该序列的所有历史 K** 做点积 → 得到 `logits` 向量（长度 = `seq_len`）；
3. softmax → 概率向量；
4. 概率向量 × `V` → 输出向量。

这步骤里的 K、V 散落在多个物理 KV block 中。**`paged_attention_v1_kernel` / `paged_attention_v2_kernel` 拿到 `block_table` 后，按页索引去取数即可**。

GPU 上的实现技巧（在第 7 章详细展开）：

- **Grid 维度安排**：`(num_heads, num_seqs, [num_partitions])`。
  - x 维 = head index：每个 head 互相独立；
  - y 维 = sequence index：每条序列互相独立；
  - z 维 = partition index（仅 `paged_attention_v2_kernel` 用）：把超长序列再切片以并行。
- **一个 CUDA 线程块（thread block）内**（再次提醒：CUDA 线程块 ≠ KV block）：
  - 几个 warp 共同处理一个序列 × 一个 head 的所有 KV block；
  - 每个 warp 负责**一组 KV block**（比如 NUM_WARPS=4，那么 warp_i 处理 `block_idx % 4 == i` 的那些 KV block）；
  - warp 内多个线程组（thread group）协同把一个 KV block 里所有 token 的 K 读出来与 `q` 做点积。

**最巧妙的一步：softmax**

`paged_attention_v1_kernel` 里做的是「先把所有 logits 算完写到 shared memory，然后整个 CUDA 线程块一起做 softmax」——简单直接，但当 `seq_len` 很大时 shared memory 不够；

`paged_attention_v2_kernel` 引入了 **partition + 在线归约**：把序列切成多段，每段分别算「partial softmax」，最后由 `paged_attention_v2_reduce_kernel` 用 max-trick 合并起来。这本质是 FlashAttention-style 的 online softmax 做法。

---

## 2.5 一个具象例子：从 prefill 到第一个 decode 步

假设：

- `block_size = 4`
- 现在有一条序列，prompt 是 `t0 t1 t2 t3 t4 t5`（6 个 token）
- 模型有 1 个 KV head，`head_size = 8`，fp16

### Step 1: 调度器分配 block

Scheduler 算出"这条序列要 6 个 token，block_size=4，所以需要 2 个 block"。它向 `BlockPool` 申请，得到比如 `block_table = [17, 9]`（这俩物理 block id 是从 free queue 里随便给的）。

### Step 2: prefill 一次性算 K/V

模型 forward 一次，得到 `key.shape = [6, 1, 8]`，`value.shape = [6, 1, 8]`。

调度器算 `slot_mapping`：

```
token 0 → 17 * 4 + 0 = 68
token 1 → 17 * 4 + 1 = 69
token 2 → 17 * 4 + 2 = 70
token 3 → 17 * 4 + 3 = 71
token 4 →  9 * 4 + 0 = 36
token 5 →  9 * 4 + 1 = 37
```

启动 `reshape_and_cache_kernel`：

- CUDA 线程块 0 处理 token 0：拷贝 K、V 到 `key_cache[17, ..., 0, ...]`、`value_cache[17, ..., 0]`
- CUDA 线程块 5 处理 token 5：拷贝 K、V 到 `key_cache[9, ..., 1, ...]`、`value_cache[9, ..., 1]`

### Step 3: 第一个 decode 步

#### 3.0 起点：prefill 已经把 t5 位置的 logits 出完了

Step 2 的最后，模型对 prompt 的最后一个位置 `t5` 已经输出了 logits（vocab 大小的概率分布），采样出**新 token `t6`**。decode 第一步要做的就是：**只把 `t6` 这一个 token 喂回模型**，让模型再吐出 `t6` 位置的 logits，从而采样出 `t7`。

> 注意：从 decode 开始，每一步**只输入 1 个 token**——上一步刚生成的那一个。这是 decoder-only 自回归推理的标志特征。

#### 3.1 调度器先看页表够不够

调度器拿到"req 要新增 1 个 token"这个事件，先算一下当前 `block_table = [17, 9]` 够不够再装一个 token：

- 当前序列长度 = 6（`t0..t5` 都已写入 cache）；
- `t6` 在序列里的位置 index = 6；
- `block_index = 6 // 4 = 1`（落在 block_table 的第 1 项，也就是 KV block **9** 上）；
- `block_offset = 6 % 4 = 2`（block 9 的槽位 2 还空着，前面 0、1 被 `t4, t5` 占了）；
- 所以**不需要分配新的 KV block**，`block_table` 还是 `[17, 9]`。

调度器顺手算好 `slot_mapping`：

```
slot_mapping = [9 * 4 + 2] = [38]
```

只有 1 项，因为这个 step 只新增了 1 个 token。

#### 3.2 模型 forward 内部到底发生了什么

`t6` 的 embedding 进到模型，对每一层 transformer 走如下流程（这是关键的一层）：

```python
# (a) QKV projection: 把这 1 个 token 的 hidden state 投影成 q, k, v
qkv = self.qkv_proj(hidden_t6)         # hidden_t6.shape = [1, hidden_size]
q, k, v = split(qkv)
# q.shape = [1, num_heads, head_size]            ← 1 个 query token
# k.shape = [1, num_kv_heads, head_size]         ← 1 个 token 的 K
# v.shape = [1, num_kv_heads, head_size]

# (b) 把 t6 的 K/V 写进 KV cache（slot 38）
reshape_and_cache_kernel(
    k, v,
    key_cache, value_cache,
    slot_mapping=[38],
)
# 写完后 KV cache 里 t0..t6 全都齐了（block 17 满,block 9 用了槽位 0/1/2）

# (c) 算 attention
output = paged_attention_v1_kernel(
    q,                            # [1, num_heads, head_size]
    key_cache, value_cache,
    block_tables=[[17, 9]],       # 这条序列的页表
    seq_lens=[7],                 # 序列总长度=7（包含刚写入的 t6 自己）
)
# output.shape = [1, num_heads, head_size]

# (d) 输出投影
hidden_out = self.o_proj(output)
```

> 这里有个特别容易踩的坑：**`q` 不是 forward 的最终输出**，而是 forward 内部 QKV projection 出来的中间张量。一层 transformer 的最终输出是 `hidden_out`（再过 FFN、norm 等等）；最终模型输出的是经过最后一层 LM head 后的 logits。`q` 只在这一层 attention 内部活那么一小会儿。

#### 3.3 `paged_attention_v1_kernel` 内部：按页跳着读 K/V

kernel 拿到 `block_tables=[[17, 9]]` 和 `seq_lens=[7]` 后，要算的就是：

```
output = softmax( q · K[t0..t6]^T / sqrt(d) ) · V[t0..t6]
```

但 **`K[t0..t6]` 这 7 个向量并不在显存里连续摆**：

- `K[t0..t3]` 在 `key_cache[17, ...]` 里（block 17 的槽位 0~3）；
- `K[t4..t6]` 在 `key_cache[9, ...]` 里（block 9 的槽位 0~2，槽位 3 还没写）。

kernel 内部的循环大致是这样的（伪码，第 7 章会真正读源码）：

```
for block_idx in range(ceil(seq_len / block_size)):       # 0, 1
    physical_block = block_table[block_idx]               # 17, 然后 9
    for slot_in_block in range(block_size):               # 0..3
        global_token_idx = block_idx * block_size + slot_in_block
        if global_token_idx >= seq_len:                   # 7 之后越界,跳过
            break
        K_t = key_cache[physical_block, ..., slot_in_block, ...]
        V_t = value_cache[physical_block, ..., slot_in_block]
        累加 q · K_t 到 logits[global_token_idx]
        # ... 等所有 logits 算完,做 softmax,再乘 V ...
```

整个过程 kernel 看到的是**两条独立的"指针"**：第一段指向 `key_cache[17]` 起始，第二段指向 `key_cache[9]` 起始。"`t0..t3` 和 `t4..t6` 不连续"对它毫无影响——只要查一次 `block_table` 就拿到了下一段的指针。

#### 3.4 这一步的本质：所有"逻辑→物理"的翻译都靠两张小表

回看一下 decode 这一步真正做了什么：

| 步骤 | 用了哪张表 | 表的尺寸 |
|------|-----------|---------|
| 写新 token 的 K/V（`reshape_and_cache_kernel`） | `slot_mapping = [38]` | `[1]`，1 个数 |
| 读历史 K/V 做 attention（`paged_attention_v1_kernel`） | `block_tables = [[17, 9]]` | `[1, 2]`，2 个数 |

**整个过程没有任何"显存复制"或"重排"**——KV cache 里 `t0..t3` 和 `t4..t6` 永远各自待在 block 17 和 block 9 里不动，所有的"物理-逻辑"映射都通过这两张小表的间接寻址完成。这就是 PagedAttention 又快又省的根本原因。

---

## 2.6 顺带提一句：Prefix Caching 是怎么自然出现的

如果两条序列的前 N 个 token 完全相同（比如都用了同一个 system prompt），那它们前 N/block_size 个 KV block 的内容也一定完全相同。

vLLM 的做法：

1. 当一个 KV block 被填满，就给它的内容算一个哈希；
2. 哈希存进 `cached_block_hash_to_block` 字典；
3. 新请求来时，按 token 段算同样的哈希，**命中就直接复用那个物理 KV block**（block_table 直接指过去），并把那个 KV block 的 ref_cnt += 1；
4. 当一条序列结束，ref_cnt -= 1；只有 ref_cnt == 0 的 KV block 才会回 free pool 等待复用/淘汰。

这套全在 Python 层做（`vllm/v1/core/block_pool.py`），CUDA / Triton kernel 完全不需要改。这就是分页带来的"白送"特性。

> 下一章：第 3 章 "KV cache 的张量布局"，我们要进入到张量 shape 这个细节级别，搞清楚 `[num_blocks, num_heads, head_size/x, block_size, x]` 这串看起来很玄学的维度顺序到底为什么这么设计。
