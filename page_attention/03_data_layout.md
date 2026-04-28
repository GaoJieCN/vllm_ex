# 第 3 章：KV cache 在显存里的张量布局

> 这一章解决一个非常具体的问题："**为什么 `key_cache` 的 shape 是
> `[num_blocks, num_heads, head_size / x, block_size, x]` 这种鬼东西？**"

## 3.1 先看官方的注释（来自 CUDA 源码）

打开 `csrc/attention/paged_attention_v1.cu` 看函数签名：

```164:171:vllm/csrc/attention/paged_attention_v1.cu
    torch::Tensor& query,  // [num_seqs, num_heads, head_size]
    torch::Tensor&
        key_cache,  // [num_blocks, num_heads, head_size/x, block_size, x]
    torch::Tensor&
        value_cache,       // [num_blocks, num_heads, head_size, block_size]
    int64_t num_kv_heads,  // [num_heads]
    double scale,
    torch::Tensor& block_tables,  // [num_seqs, max_num_blocks_per_seq]
```

注意：

- `**key_cache.shape = [num_blocks, num_heads, head_size/x, block_size, x]**` —— 多了个 `head_size/x` 和 `x` 的拆分；
- `**value_cache.shape = [num_blocks, num_heads, head_size, block_size]**` —— 标准的 `head_size × block_size` 矩阵；
- 两个 cache 的最外层都是 `num_blocks`，第二层都是 `num_heads`（即 `num_kv_heads`）。

下面逐项解释。

---

## 3.2 最外两维：`[num_blocks, num_heads, ...]`

- `num_blocks` 是引擎启动时一次性算出来的、**显存里能装下的 KV block 总数**。这就是上一章说的"物理 block 池"的实体。
- `num_heads` 这里指 `num_kv_heads`（GQA / MQA 场景下 KV head 数会少于 query head 数）。

```
key_cache[block_id]              ← 取出第 block_id 块（一整个 KV block 的 K）
key_cache[block_id, kv_head_id]  ← 再选一个 KV head
```

为什么把 `num_blocks` 放最外维？因为 `paged_attention_v1_kernel` / `paged_attention_v2_kernel` 内层最频繁的操作就是 **"按 block_table 跳到某个物理 KV block 里读数"**，这一步等价于：

```c
ptr = key_cache + physical_block_number * kv_block_stride;
```

只要 `num_blocks` 是最外维，"换一个 block"就只是改一下 stride，访存模式最简单。

---

## 3.3 V cache 后两维：`[head_size, block_size]`

V cache 比较直观：在一个 `(block, head)` 内，它就是个 `head_size × block_size` 的二维数组。

为什么不是 `[block_size, head_size]`？答案在于 **softmax 之后这步乘法**。下面把每个张量的 shape 一步步推清楚，再回头看为什么要转过来存。

### Step 1：把 `softmax_logits` 的维度推一遍

锁定到「**一条序列 × 一个 head × 一个 KV block**」这个最小单元来看（decode 阶段，所以 query 只有 1 个 token）：


| 张量        | 含义                                            | shape                     |
| --------- | --------------------------------------------- | ------------------------- |
| `q`       | 当前这 1 个 query token 在这个 head 上的向量             | `[head_size]`             |
| `K_block` | 这个 block 里 `block_size` 个 token 的 key         | `[block_size, head_size]` |
| `V_block` | 这个 block 里 `block_size` 个 token 的 value（数学含义） | `[block_size, head_size]` |


attention 公式 `softmax(q · Kᵀ / √d) · V` 落到这个 block 内分两步：

**(1) 算 logits**

```
logits_block = q @ K_blockᵀ
shape:   [head_size] @ [head_size, block_size]  →  [block_size]
```

含义：`q` 和这个 block 里 `block_size` 个 key 各做一次点积，得到 `block_size` 个分数。

**(2) 做 softmax**

把这条序列**所有 block** 的 logits 拼成一个长度为 `seq_len` 的向量，整体过一次 softmax（softmax 必须在整条序列上做，不能只在一个 block 内做），然后再切回当前 block 对应的那一段：

```
softmax_logits_block.shape = [block_size]
```

> 这里 `softmax_logits` 是「全局 softmax 的结果中、属于当前 block 的那 `block_size` 个权重」，不是只在 block 内 softmax 一次。

**(3) 加权求和得到这个 block 对 output 的贡献**

```
output_block = softmax_logits_block @ V_block
shape:   [block_size] @ [block_size, head_size]  →  [head_size]
```

直观画一下（用 `block_size = 4`, `head_size = 6` 举例）：

```
softmax_logits_block              V_block                              output_block
   shape=[4]                   shape=[4, 6]                              shape=[6]

                          h=0   h=1   h=2   h=3   h=4   h=5
                        ┌──────────────────────────────────┐
   ┌────┐         t=0   │ v00   v01   v02   v03   v04   v05│           ┌──────────────────────────┐
   │ s0 │                │                                  │           │ o0  o1  o2  o3  o4  o5  │
   │ s1 │         t=1   │ v10   v11   v12   v13   v14   v15│           └──────────────────────────┘
   │ s2 │   @            │                                  │     =                     ↑
   │ s3 │         t=2   │ v20   v21   v22   v23   v24   v25│              o[h] = s0·v0h + s1·v1h
   └────┘                │                                  │                   + s2·v2h + s3·v3h
                  t=3   │ v30   v31   v32   v33   v34   v35│
                        └──────────────────────────────────┘
                          ↑
                     把第 h 列 (v0h, v1h, v2h, v3h)
                     用权重 (s0, s1, s2, s3) 加权求和
                     → 得到 output_block[h]
```

也就是「每个 token 的 V 向量按 softmax 权重做加权平均」 —— 一共 `block_size` 个 V 向量（每个 `head_size` 维），加完得到一个 `head_size` 维的结果。

**(4) 把所有 block 的 `output_block` 加起来**，就得到当前 head 最终的输出向量 `[head_size]`。

### Step 2：为什么 V 要存成 `[head_size, block_size]`（转置过来存）

第 3 步的乘法展开就是：

```
output_block[h] = Σ_t  softmax_logits[t] · V_block[t, h]      （t = 0 .. block_size-1）
```

GPU 实现里常见的并行划分是：

- warp 之间划分 `head_size`（不同 warp 算 output 中不同的 `h`）；不同的h就是上图不同的列
- warp 内 32 个 lane 沿 `block_size` 方向并行读 V，再把这 `block_size` 项 reduce 成一个标量。每个lane读列里面的一个元素

也就是说，**warp 内相邻 lane 访问的是「同一个 `h`、相邻的 `t`」这两个元素**。要让这种访问 coalesced（相邻线程读相邻地址），就必须让 `block_size` 维在内存里是最内、最连续的那一维 —— 于是 V 存成 `[head_size, block_size]`，按 `(h, t)` 行优先布局（沿用上图记号 `v_th = V_block[t, h]`）：

```
内存地址递增 →

  v_00  v_10  v_20  v_30 │ v_01  v_11  v_21  v_31 │ v_02  v_12  v_22  v_32 │ ...
  └── h=0 列的 4 个 t 连续 ──┘  └── h=1 列的 4 个 t 连续 ──┘  └── h=2 列 ───┘

       同一列（同一个 h）的           换到下一列（h+1）才会
       block_size 个 t 紧挨着         隔一段 block_size 大小的步长
```

也就是把上图 V_block 矩阵**按列读出来铺平**：先把 `h=0` 这一整列（`v_00, v_10, v_20, v_30`）连续放，然后是 `h=1` 这一列，依此类推。

一个 lane 一次取 16 字节就是同一列里相邻 `t` 的若干个 V 值（比如 `v_00, v_10, v_20, v_30` 拿来一次 load），刚好凑齐一次向量化 load + 整个 warp 的访问全部 coalesced。如果反过来存成 `[block_size, head_size]`（相当于按行铺平：`v_00, v_01, v_02, ..., v_05, v_10, v_11, ...`），相邻 lane 就要跨 `head_size` 个元素去读，访存就完全散了。

源码中确实就是这么干的（`csrc/attention/attention_kernels.cuh` 第 391~397 行附近）：

```391:398:vllm/csrc/attention/attention_kernels.cuh
    const int physical_block_offset = (lane % NUM_V_VECS_PER_ROW) * V_VEC_SIZE;
    const int token_idx = block_idx * BLOCK_SIZE + physical_block_offset;
    L_vec logits_vec;
    from_float(logits_vec, *reinterpret_cast<Float_L_vec*>(logits + token_idx -
                                                           start_token_idx));

    const cache_t* v_ptr = v_cache + physical_block_number * kv_block_stride +
                           kv_head_idx * kv_head_stride;
```

这里 `lane`（warp 内的线程号 0..31）的偏移就是「沿 `block_size` 维度走」的，一个 warp 同时处理一个 V 行——天然 coalesced。

---

## 3.4 K cache 的"诡异"维度：`[head_size/x, block_size, x]`

> 这是整个 vLLM 实现里最让人皱眉的一处，但理解之后会发现非常巧妙。

### Step 1：先确认 `x` 是个啥

`x` 的定义在 attention kernel（`attention_kernels.cuh` 里 `paged_attention_v1_kernel` / `paged_attention_v2_kernel` 共用的 device 模板）里：

```193:196:vllm/csrc/attention/attention_kernels.cuh
  // x == THREAD_GROUP_SIZE * VEC_SIZE
  // Each thread group fetches x elements from the key at a time.
  constexpr int x = 16 / sizeof(cache_t);
```

也就是 `x = 16 / sizeof(cache_t)`，本质是「**凑齐 16 字节需要多少个元素**」：


| dtype       | sizeof | x（凑 16 byte） |
| ----------- | ------ | ------------ |
| fp32        | 4      | `x = 4`      |
| fp16 / bf16 | 2      | `x = 8`      |
| fp8         | 1      | `x = 16`     |


**为什么是 16 字节？** GPU 上单条访存指令的最大宽度是 128 bit = 16 byte（也就是 `LDG.128`），凑齐 16 字节就能让一个线程"一次访存 = 一次最宽向量化 load"。

### Step 2：K 的访问模式（关键，决定了为什么要这么摆）

#### 2.0 先补三个 GPU 基础概念

为了看懂下面的分析，必须先掌握三个 NVIDIA GPU 的术语：

- **warp**：GPU 调度的最小单位，**32 个线程绑成一组同步执行同一条指令**（SIMT 模型）。可以粗暴地把一个 warp 想成一条 32 路的向量指令。
- **lane**：warp 里某个线程的编号，从 0 到 31。"lane 5"就是这个 warp 里第 6 个线程。
- **coalesced 访存**：一个 warp 的 32 个 lane 同时读显存时，**如果它们要的地址是连续的**，硬件能把 32 次访问合成 1~2 次内存事务；**如果地址是散的**，就得发起 32 次独立事务，带宽浪费几十倍。让 warp 内相邻 lane 访问相邻地址 → 是 GPU kernel 性能优化的第一原则。
- **向量化 load**：一条访存指令最多读 16 字节（128 bit，PTX 里叫 `LDG.128`）。fp16 下 16 字节 = 8 个元素，这正是上一小节定义的 `x`。

#### 2.1 我们要算的东西（数学层面）

decode 阶段，要把 q 和当前 block 里**每个** token 的 K 都点积一次，得到 `block_size` 个分数：

```
qk[t] = Σ_{h=0..head_size-1}  q[h] · K[t, h]       （t = 0, 1, ..., block_size-1）
```

把 `block_size = 16`、`head_size = 128`、fp16 代进来：要读 16 个 token、每个 token 的 K 向量长 128 维 → 总共 16 × 128 = 2048 个 fp16 元素，且要 **凑成 16 次点积**。这件事得交给一个 warp（32 个 lane）协同搞定。

#### 2.2 怎么把活分给 32 个 lane —— "thread group" 出场

最朴素的想法：**一个 lane 负责一个 token**。但 warp 有 32 个 lane、block 只有 16 个 token，剩下 16 个 lane 闲着不干活就太浪费了。

vLLM 的做法是反过来：**让多个 lane 合作处理同一个 token**。具体公式是：

```
THREAD_GROUP_SIZE = WARP_SIZE / BLOCK_SIZE = 32 / 16 = 2

→ 把 warp 里 32 个 lane 每 2 个绑成一组，叫一个 thread group（简称 tg）；
→ 一个 warp 正好切出 16 个 tg，恰好等于 block_size，每个 tg 包一个 token。
```

画出来就是：

```
lane 编号   :    0   1    2   3    4   5          28  29     30  31
                └─┬─┘    └─┬─┘    └─┬─┘    ...    └─┬─┘     └─┬─┘
                  ▼        ▼        ▼               ▼         ▼
                 tg 0     tg 1     tg 2           tg 14      tg 15
                  │        │        │               │         │
              负责 t=0  负责 t=1  负责 t=2       负责 t=14   负责 t=15
             
```

> 名词速查：
>
> - **lane**：warp 内的线程编号 0~31。
> - **thread group (tg)**：把若干个相邻 lane 绑成一组、作为读一个 K 向量的最小单位。组内大小 = `THREAD_GROUP_SIZE = WARP_SIZE / BLOCK_SIZE`。
> - **t**：当前 KV block 里的 token 编号（**block 内位置**，不是全局位置），范围 `0 ~ block_size-1`。
>
> "**tg i 负责 t = i**"是 vLLM 故意安排的对齐 —— 后面取地址的代码就是直接用 lane 号 / `THREAD_GROUP_SIZE` 算出 t，越对齐越简单。

每个 thread group 要做的事就一句话：

> **把自己负责的那个 token 的 K 向量（128 维）整段读出来，和 q 做点积，得到一个标量 `qk[t]`。**

16 个 tg 同步干完，`qk[0] .. qk[15]` 一次性出来。

#### 2.3 一个 tg 内部还得串行迭代 —— 因为一次读不完 128 维

到这里有人可能会问：既然一个 tg 有 2 个 lane，干嘛不一次读完？算笔账（沿用 `block_size=16, head_size=128, fp16` 的设定）：

| 量 | 公式 | 值 |
|----|------|----|
| `x`（凑齐 16 字节的元素数） | `16 / sizeof(fp16)` | `8` |
| `THREAD_GROUP_SIZE` | `WARP_SIZE / BLOCK_SIZE` | `2`（一个 tg = 2 个 lane） |
| `VEC_SIZE`（**每个 lane** 一次读几个元素） | `16 / (THREAD_GROUP_SIZE × sizeof(fp16))` = `x / THREAD_GROUP_SIZE` | `4` 个 fp16 = `8` 字节 |
| 一个 tg 一轮（2 个 lane 并行各发一次 load）合计读 | `THREAD_GROUP_SIZE × VEC_SIZE` | `8` 个 fp16 = 一个完整的 `x` |
| 总迭代次数 | `head_size / x` | `128 / 8 = 16` 轮 |

> ⚠️ 不要把 `x` 当成"一个 lane 一次读多少"——`x` 是**整个 tg 一轮**读多少。一个 lane 一次只读 `VEC_SIZE = x / THREAD_GROUP_SIZE` 个元素，把硬件最宽 16 字节切给同 tg 的多个 lane 错位分担。

也就是说，**一个 tg 在自己负责的那个 token 上，要串行循环 `head_size/x` 次才能扫完整段 K 向量**。

> 这件事从两个视角看是同一回事：
> - **tg 视角**：一个 tg 一轮读 `x = 8` 个元素，128 / 8 = 16 轮扫完；
> - **lane 视角**：一个 lane 一次读 `VEC_SIZE = 4` 个元素，自己负责的那一半 64 个元素 → 64 / 4 = 16 次循环。
>
> 两个 lane 是 SIMT lockstep 下**并行**跑这 16 次循环的（同一时刻同时各读 4 个），不是接力串行；两个视角的 16 次迭代说的是同一个时间轴上的 16 拍。

写成伪代码长这样（聚焦 `tg t` 的视角）：

```
for j in range(head_size / x):           # 串行迭代：在 head_size 维度上分块扫
    chunk = K[t, j*x : (j+1)*x]          # 从这个 token 的 K 向量里取一段长 x 的 chunk
    qk[t] += dot(q[j*x : (j+1)*x], chunk)# 顺手和 q 对应一段做点积、累加到 qk[t]
```

代入 `block_size=16, head_size=128, x=8`：

```
迭代 j=0  ： tg t 读  K[t,   0 ..   7]    （chunk 0）
迭代 j=1  ： tg t 读  K[t,   8 ..  15]    （chunk 1）
迭代 j=2  ： tg t 读  K[t,  16 ..  23]    （chunk 2）
   ...
迭代 j=15 ： tg t 读  K[t, 120 .. 127]    （chunk 15）
```

#### 2.4 把两层维度合起来看：哪些在并行、哪些在串行

把上面两件事叠在一起：


| 维度                        | 长度  | 并行 / 串行 | 由谁推动                                       |
| ------------------------- | --- | ------- | ------------------------------------------ |
| `block_size`（在哪个 token 上） | 16  | **并行**  | warp 里 16 个 tg **同时**各管一个 token            |
| `head_size`（在 K 向量哪一段）    | 128 | **串行**  | 每个 tg **循环 `head_size / x` 次**把自己 token 读完 |


时间线大概是这样（行 = 迭代轮次，列 = 16 个 tg 在干什么）：

```
                   tg 0          tg 1          tg 2     ...     tg 15
                ─────────────────────────────────────────────────────────
    迭代 j=0  : K[0, 0..7]     K[1, 0..7]    K[2, 0..7]   ...  K[15, 0..7]    ┐
    迭代 j=1  : K[0, 8..15]    K[1, 8..15]   K[2, 8..15]  ...  K[15, 8..15]   │  整个 warp
    迭代 j=2  : K[0,16..23]    K[1,16..23]   K[2,16..23]  ...  K[15,16..23]   │  在每一行
       ...                                                                    │  内部都是
    迭代 j=15 : K[0,120..127]  K[1,120..127] K[2,120..127] ... K[15,120..127] ┘  同步进行
```

注意每一行：**16 个 tg 在同一个迭代 j 里，都想去显存里读"自己那个 token、相同 chunk j"的那 8 个 fp16 元素**。整行加起来就是 16 × 8 = 128 个 fp16 = 256 字节的访问。

这一步是 layout 设计的核心 —— **能不能让这 256 字节在显存里挨在一起？** 如果挨在一起，硬件就能合成一次 coalesced 访存搞定；如果散开，就要发 16 次独立事务，带宽掉到 1/16。

下一节就来比较三种摆法，看它们各自能不能满足这个要求。

### Step 3：核心问题来了 —— 同一迭代 j、不同 token 的访问要 coalesced

第 j 次迭代时，**warp 整体想要的访问就是这 16 段连续的 16 byte**：

```
warp 在迭代 j 想要：
  K[0, j*x..(j+1)*x]  ← thread group 0 要这 8 个元素
  K[1, j*x..(j+1)*x]  ← thread group 1 要这 8 个元素
  K[2, j*x..(j+1)*x]
  ...
  K[15, j*x..(j+1)*x] ← thread group 15 要这 8 个元素
                       ────────────────
                       一个 warp 一次共要 16×8 = 128 个 fp16 = 256 字节
```

**要让 warp 这次访问被硬件合并成最少的 transaction，这 256 字节就必须在显存里挨在一起。**

### Step 4：三种候选 layout 的比较（关键的图）

举个具体例子：`block_size=4`、`head_size=12`、`x=4`（即 `head_size/x = 3` 个 chunk）。逻辑上 K 是这么个 4×12 的矩阵（行 = token，列 = head 维）：

```
              chunk 0           chunk 1           chunk 2
              h=0..3            h=4..7            h=8..11
            ┌──────────────┬──────────────┬──────────────┐
   t=0      │ K00 K01 K02 K03│ K04 K05 K06 K07│ K08 K09 K0A K0B │
   t=1      │ K10 K11 K12 K13│ K14 K15 K16 K17│ K18 K19 K1A K1B │
   t=2      │ K20 K21 K22 K23│ K24 K25 K26 K27│ K28 K29 K2A K2B │
   t=3      │ K30 K31 K32 K33│ K34 K35 K36 K37│ K38 K39 K3A K3B │
            └──────────────┴──────────────┴──────────────┘
```

**warp 在迭代 0（chunk 0）时想要的 4 段（4 个 thread group × 4 个元素 = 16 个元素）：**

```
[ K00 K01 K02 K03 ] [ K10 K11 K12 K13 ] [ K20 K21 K22 K23 ] [ K30 K31 K32 K33 ]
   tg0 要这一段       tg1 要这一段        tg2 要这一段        tg3 要这一段
```

**目标**：这 16 个元素在显存里完全连续 → 一次 transaction 就能读完，warp 完美 coalesced。

下面看三种 layout 各自的内存铺平结果：

#### 摆法 A（朴素）：`[block_size, head_size]`，按"行"铺平

每行（一个 token 的整个 K 向量）连续：

```
内存地址递增 →

│ K00 K01 K02 K03 K04 K05 K06 K07 K08 K09 K0A K0B │ K10 K11 K12 K13 K14 ... K1B │ K20 ... │ K30 ...
└─────────── t=0 整行 12 个元素 ───────────────┘  └────── t=1 整行 ──────┘    └ t=2 ┘    └ t=3 ┘

warp 在迭代 0 想要的 4 段：
   [K00..K03]                                      [K10..K13]                  [K20..K23]  [K30..K33]
   ↑ 0..3                                           ↑ 12..15                   ↑ 24..27    ↑ 36..39
   每两段间跳过 head_size - x = 8 个元素，访问散开 → ✗ 不 coalesced
```

#### 摆法 B（V 风格）：`[head_size, block_size]`，按"列"铺平

每列（同一个 h 的 4 个 token）连续：

```
内存地址递增 →

│ K00 K10 K20 K30 │ K01 K11 K21 K31 │ K02 K12 K22 K32 │ K03 K13 K23 K33 │ K04 K14 K24 K34 │ ...
└── h=0 一列 ──┘  └── h=1 一列 ──┘  └── h=2 一列 ──┘  └── h=3 一列 ──┘  └── h=4 一列 ──┘

warp 在迭代 0 想要的 4 段（每段 4 个连续元素）：
   tg0 要 [K00..K03]：分别在位置 0、4、8、12  → 一段内部就已经不连续 ✗
   tg1 要 [K10..K13]：分别在位置 1、5、9、13
   tg2 要 [K20..K23]：分别在位置 2、6、10、14
   tg3 要 [K30..K33]：分别在位置 3、7、11、15

这种摆法连"一个 thread group 的 4 个连续 K 元素"都不能用一次向量化 load 完成 → ✗
```

#### 摆法 C（vLLM 实际）：`[head_size/x, block_size, x]`，按 chunk 分组

先按 chunk 分大段，每段内部先按 t 排，最里面是 chunk 内的 x 个元素：

```
内存地址递增 →

│           chunk 0 大段（4 token × 4 元素 = 16 个）           │       chunk 1 大段       │ ...
│ K00 K01 K02 K03 │ K10 K11 K12 K13 │ K20 K21 K22 K23 │ K30 K31 K32 K33 │ K04 K05 K06 K07 │ K14 ...
└── tg0 一次读 ──┘ └── tg1 一次读 ──┘ └── tg2 一次读 ──┘ └── tg3 一次读 ──┘

warp 在迭代 0 想要的 4 段：刚好就是 chunk 0 这一整片 16 个元素，**完全连续** → ✓ 完美 coalesced
warp 在迭代 1 想要的 4 段：刚好就是 chunk 1 这一整片，完全连续 → ✓
```

**这就是 `[head_size/x, block_size, x]` 这个 shape 的精确含义：把 chunk_id 放在外面、把 t 放在中间、把 chunk 内的 x 个元素放在最里面 —— 让"同一个 chunk_id、不同 t"的元素紧挨着，才能让一个 warp 的所有 thread group 同时访问时全部命中连续地址。**

> 一句话总结摆法 C：
>
> - 最内维 `x` —— 让一个 thread group 一次能向量化 load 16 字节；
> - 中间维 `block_size` —— 让一个 warp 的 16 个 thread group 在同一迭代里访问的地址连续（coalesced）；
> - 外层 `head_size/x` —— 串行迭代维，相邻迭代之间跨 `block_size * x` 字节，反正是串行就无所谓。

### Step 5：取地址的代码长这样

```266:285:vllm/csrc/attention/attention_kernels.cuh
#pragma unroll
      for (int j = 0; j < NUM_VECS_PER_THREAD; j++) {
        const cache_t* k_ptr =
            k_cache + physical_block_number * kv_block_stride +
            kv_head_idx * kv_head_stride + physical_block_offset * x;
        const int vec_idx = thread_group_offset + j * THREAD_GROUP_SIZE;
        const int offset1 = (vec_idx * VEC_SIZE) / x;
        const int offset2 = (vec_idx * VEC_SIZE) % x;

        if constexpr (KV_DTYPE == Fp8KVCacheDataType::kAuto) {
          k_vecs[j] = *reinterpret_cast<const K_vec*>(
              k_ptr + offset1 * BLOCK_SIZE * x + offset2);
        } else {
          // Vector conversion from Quant_vec to K_vec.
          Quant_vec k_vec_quant = *reinterpret_cast<const Quant_vec*>(
              k_ptr + offset1 * BLOCK_SIZE * x + offset2);
          k_vecs[j] = fp8::scaled_convert<K_vec, Quant_vec, KV_DTYPE>(
              k_vec_quant, *k_scale);
        }
      }
```

对照上面的图解读：

- `k_ptr` 先指到「这个 KV block + 这个 KV head + 这个 t」的起点（`physical_block_offset * x` 是因为最内维是 `x`，所以 t 维上的偏移要乘 `x`）；
- 第 `j` 次循环要取 q 的某一段 `vec_idx`，落到 K 的哪个 chunk：
  - `offset1 = (vec_idx * VEC_SIZE) / x` —— 这一段属于第 `offset1` 个 chunk；
  - `offset2 = (vec_idx * VEC_SIZE) % x` —— chunk 内偏移；
- 最终地址 `k_ptr + offset1 * BLOCK_SIZE * x + offset2`，对应 `key_cache[block, head, offset1, t, offset2]`，`**offset1 * BLOCK_SIZE * x` 这一项就是"跳到下一个 chunk 大段"的步长**，正好和摆法 C 的内存布局对得上。

---

## 3.5 为什么 K 要拆出 `x` 维而 V 不用？

这是 3.3 / 3.4 之后最常见的疑问 —— **同样是 `[head_size, block_size]` 的二维矩阵，为什么 V 直接平铺就够了，K 偏要切个 chunk 出来？**

答案在于：**K 和 V 在 attention 计算里被访问的方向、被并行的方向完全相反。**

### 5.1 K 是 "reduce 沿 head_size，并行沿 block_size"

K 参与的运算是 `qk = q · K[t]` 的点积：

```
对每个 token t：
   qk[t] = Σ_h  q[h] · K[t, h]      （h = 0 .. head_size-1）
```

- **reduce 维 = `head_size`**（沿 h 求和）
- **并行维 = `block_size`**（不同 t 互相独立，可以并行算 `qk[0], qk[1], ...`）
- 而且 `head_size` 通常很大（128 / 256），**远超过 16 字节向量化 load 一次能覆盖的元素数（fp16 下只覆盖 8 个）**，所以一个 thread group 必须沿 head_size **迭代多次**才能读完一个 token 的 K。
- 一个 warp 里多个 thread group 在**同一迭代**里要并行读不同 token 的同一段 chunk —— 这就要求 layout 让"同 chunk 不同 t"在内存里连续。

→ 所以才需要 `[head_size/x, block_size, x]` 这个三层结构：`x` 是迭代内的向量化粒度，`block_size` 夹在中间提供跨 thread group 的 coalesced。

### 5.2 V 是 "reduce 沿 block_size，并行沿 head_size"

V 参与的运算是 `output[h] = Σ_t softmax_logits[t] · V[t, h]`：

- **reduce 维 = `block_size`**（沿 t 求和）
- **并行维 = `head_size`**（不同 h 互相独立，可以并行算 `output[0], output[1], ...`）
- `block_size` 通常很小（**16**），fp16 下就是 `16 × 2 = 32 字节`，**一两次向量化 load 就能把整段 reduce 维读完**。
- 不同 lane 在并行处理同一 h 的不同 t 段（或不同 h），它们都希望"同一 h、不同 t"连续。

→ V 只需要把 `block_size` 放最内维就够了，不需要再切 chunk。

### 5.3 一张表对照看


|                         | K                              | V                                      |
| ----------------------- | ------------------------------ | -------------------------------------- |
| 在 attention 里干啥         | `qk[t] = Σ_h q[h] · K[t,h]`    | `output[h] = Σ_t s[t] · V[t,h]`        |
| reduce 维                | **head_size**（大，128+）          | **block_size**（小，16）                   |
| 并行维（warp 内不同 lane / tg） | block_size                     | head_size                              |
| reduce 维能否一次向量化读完       | ❌ 必须迭代 `head_size/x` 次         | ✅ 一两次 load 就能搞定                        |
| 需要"chunk 化"内存布局吗        | **需要**（让"同 chunk 不同 t"连续）      | 不需要（直接 `[head_size, block_size]` 已是最优） |
| 最终 layout               | `[head_size/x, block_size, x]` | `[head_size, block_size]`              |


### 5.4 一个更直白的归纳

> **K 的 reduce 维 = `head_size`**（典型值 **128 / 256**，Llama-2-7B 是 128，Llama-2-70B 是 128，GPT-NeoX 是 256）。fp16 下一次向量化 load 只能读 16 byte = `x = 8` 个元素，所以扫完一次 K 的 reduce 维要 `head_size / x = 128/8 = 16` 次（或 256/8 = 32 次）迭代——必须**串行迭代**。为了让"每次迭代时整个 warp 的访问都 coalesced"，就必须把"同一 chunk 不同 t"摆到一起 —— 这就是 `x` 拆出来的原因。
>
> **V 的 reduce 维 = `block_size`**（vLLM 默认 **16**，可配 8 / 16 / 32）。fp16 下 16 个元素 = 32 byte，**一到两次向量化 load 就读完**了，**根本不需要迭代**，自然也不需要把 reduce 维拆 chunk。
>
> 一句话对照：**K 要扫 16~32 次，V 只要扫 1~2 次**。这就是 K 多一层 `[head_size/x, block_size, x]` 拆分、V 直接 `[head_size, block_size]` 的根本原因。

> **小总结**：
>
> - `head_size/x` × `x` 拆开是为了向量化访存 + coalesced；
> - 把 `block_size` 夹在中间，使得「同 chunk 不同 token」的元素相邻，让一个 warp 的线程合并访存；
> - V 不用拆是因为 V 的 reduce 维就是 `block_size` 本身（小），迭代一两次就完了。

---

## 3.6 V1 引擎里的"打包"形式：`kv_cache.shape = [2, num_blocks, ...]`

到这你可能注意到：上面分析的两个 cache 是分开的两个张量。但我们看 vLLM v1 的 forward 代码（`vllm/v1/attention/backends/flash_attn.py`）：

```692:694:vllm/vllm/v1/attention/backends/flash_attn.py
            kv_cache: shape =
                [2, num_blocks, block_size, num_kv_heads, head_size]
```

注意这里的 shape：

1. 最外层多了一个 `2`，对应 K/V 两个 cache 物理上拼成一个张量（`kv_cache[0]` 是 K，`kv_cache[1]` 是 V）。这只是工程上把两个 cache 一起申请、一起传递更方便，分开看就行：`key_cache, value_cache = kv_cache.unbind(0)`。
2. 后面是 `**[num_blocks, block_size, num_kv_heads, head_size]**`，这是 FlashAttention 风格的"NHD"布局，**没有那个 `head_size / x, x` 的奇怪拆分**。

为什么？因为这条路径用的是 `flash_attn` 内置 kernel（`flash_attn_varlen_func`），它内部自己有一套高度调优的访存方式，并不依赖 vLLM 那两个自家 attention kernel（`paged_attention_v1_kernel` / `paged_attention_v2_kernel`）。

vLLM 自带的那两个 attention kernel `paged_attention_v1_kernel` / `paged_attention_v2_kernel`（被 Python 端 `PagedAttention.forward` 调用）现在主要在两个场景用：

- AMD ROCm 平台（FlashAttention 兼容性差）；
- 一些特殊的 head_size、kv 数据类型组合。

主流 NVIDIA + 标准 head_size 配置下，vLLM 默认走 FlashAttention，KV cache 用上面的 NHD 布局。

但**核心思想完全相同**：

- 都是 `num_blocks` 在最外维；
- 都用 `block_table` 间接寻址；
- 都用 `slot_mapping` 写入。

下一章我们看 vLLM 是怎么管理这个 block pool 的。