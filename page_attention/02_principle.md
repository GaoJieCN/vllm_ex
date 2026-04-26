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

vLLM 不直接给 kernel 喂 block_table——而是先把每个 token 要写到的"具体物理位置"算出来，存到一个一维数组里：

```python
slot_mapping[i] = block_table[seq_of_i][i // block_size] * block_size + (i % block_size)
```

`slot_mapping` 长度等于 batch 里 token 总数，每一项都是「物理 block 池里的全局槽位 id」。

然后调用 `reshape_and_cache_kernel`（见第 6 章），这个 kernel 让每个 thread block 处理一个 token：

> 「我是第 `token_idx` 个 token，去 `slot_mapping[token_idx]` 找到我该住的位置，然后把我的 K、V 拷过去。」

---

## 2.4 计算：paged attention（每次 decode 一次）

decode 阶段每次只产生一个新 token，对每个序列：

1. 这个新 token 提供一个 `q`（每个 head 一个 `head_size` 维向量）；
2. 它要和**该序列的所有历史 K** 做点积 → 得到 `logits` 向量（长度 = `seq_len`）；
3. softmax → 概率向量；
4. 概率向量 × `V` → 输出向量。

这步骤里的 K、V 散落在多个物理 block 中。**`paged_attention_kernel` 拿到 `block_table` 后，按页索引去取数即可**。

GPU 上的实现技巧（在第 7 章详细展开）：

- **Grid 维度安排**：`(num_heads, num_seqs, [num_partitions])`。
  - x 维 = head index：每个 head 互相独立；
  - y 维 = sequence index：每条序列互相独立；
  - z 维 = partition index（仅 v2 用）：把超长序列再切片以并行。
- **一个 thread block 内**：
  - 几个 warp 共同处理一个序列 × 一个 head 的所有 KV block；
  - 每个 warp 负责**一组 block**（比如 NUM_WARPS=4，那么 warp_i 处理 block_idx % 4 == i 的那些 block）；
  - warp 内多个线程组（thread group）协同把一个 block 里所有 token 的 K 读出来与 `q` 做点积。

**最巧妙的一步：softmax**

vLLM 在 v1 kernel 里做的是「先把所有 logits 算完写到 shared memory，然后整个 thread block 一起做 softmax」——简单直接，但当 `seq_len` 很大时 shared memory 不够；

v2 引入了 **partition + 在线归约**：把序列切成多段，每段分别算「partial softmax」，最后 reduce kernel 再用 max-trick 合并起来。这本质是 FlashAttention-style 的 online softmax 做法。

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

- thread block 0 处理 token 0：拷贝 K、V 到 `key_cache[17, ..., 0, ...]`、`value_cache[17, ..., 0]`
- thread block 5 处理 token 5：拷贝 K、V 到 `key_cache[9, ..., 1, ...]`、`value_cache[9, ..., 1]`

### Step 3: 第一个 decode 步

模型 forward 输入只有 1 个 token（最后一个 prompt token 的下一个），输出 `q.shape = [1, num_heads, head_size]`。

启动 `paged_attention_v1_kernel`，传入：

- `q`、`key_cache`、`value_cache`
- `block_tables`（这一行是 `[17, 9]`）
- `seq_lens`（这一项是 `6`，告诉 kernel 第二个 block 只用了前两个槽位）

kernel 自己按 `block_tables` 去 `key_cache[17]`、`key_cache[9]` 取数，做完整套 softmax(QK^T)V。

**整个过程没有任何"显存复制"或"重排"**——所有的"物理-逻辑"映射都通过 block_table 间接寻址完成。这就是 PagedAttention 又快又省的根本原因。

---

## 2.6 顺带提一句：Prefix Caching 是怎么自然出现的

如果两条序列的前 N 个 token 完全相同（比如都用了同一个 system prompt），那它们前 N/block_size 个 KV block 的内容也一定完全相同。

vLLM 的做法：

1. 当一个 block 被填满，就给它的内容算一个哈希；
2. 哈希存进 `cached_block_hash_to_block` 字典；
3. 新请求来时，按 token 段算同样的哈希，**命中就直接复用那个物理 block**（block_table 直接指过去），并把那个 block 的 ref_cnt += 1；
4. 当一条序列结束，ref_cnt -= 1；只有 ref_cnt == 0 的 block 才会回 free pool 等待复用/淘汰。

这套全在 Python 层做（`vllm/v1/core/block_pool.py`），kernel 完全不需要改。这就是分页带来的"白送"特性。

> 下一章：第 3 章 "KV cache 的张量布局"，我们要进入到张量 shape 这个细节级别，搞清楚 `[num_blocks, num_heads, head_size/x, block_size, x]` 这串看起来很玄学的维度顺序到底为什么这么设计。
