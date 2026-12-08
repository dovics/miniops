# MiniMind 集成方案

[English](integration.md)

> 目标：让 miniops 的算子真正跑进 MiniMind 的训练循环，并且能用一张表说清楚「优化前 vs 优化后」。
> 本文所有数字都是在 RTX 3070（8 GB）上实测的，不是估算；标注「待测」的地方就是还没测。

## 1. 先测，再决定集成什么

集成方案的第一个动作不是写代码，是搞清楚 MiniMind 的训练步时间到底花在哪。
否则「优化了算子」很容易变成「优化了一个占比 0.6% 的算子」。

测试条件（和 MiniMind 默认训练配置一致）：

| 项 | 值 |
|---|---|
| 模型 | hidden 768，8 层，8 头 / 4 KV 头，head_dim 96 |
| 精度 | bf16 autocast（`train_pretrain.py` 默认 `--dtype bfloat16`） |
| batch × seq | 16 × 340 |
| 硬件 | RTX 3070，8 GB，SM 8.6 |
| 单步耗时 | **146 ms**（前向 + 反向 + AdamW） |

### 1.1 时间去向

按 kernel 类别聚合（`torch.profiler` 的 CUDA activity stream，5 步平均）：

| 类别 | ms/step | 占比 |
|---|---:|---:|
| elementwise（逐元素运算） | 64.84 | **44.2%** |
| matmul（矩阵乘） | 53.20 | 36.3% |
| optimizer（AdamW） | 12.61 | 8.6% |
| other | 9.67 | 6.6% |
| attention（flash 融合） | 5.40 | 3.7% |
| **softmax** | **0.93** | **0.6%** |
| copy/cat | 0.10 | 0.1% |

### 1.2 这张表推翻了原本的假设

我们先做了完整的 softmax 实现，但它在 MiniMind 里只占 **0.6%**。原因很简单：

```python
self.flash = hasattr(F, 'scaled_dot_product_attention') and config.flash_attn
...
if self.flash and (seq_len > 1) and ...:
    output = F.scaled_dot_product_attention(xq, xk, xv, ...)
```

MiniMind 默认走 Flash Attention，softmax 被**融合进 attention kernel 里**了。
单独把 `F.softmax` 换掉，对 MiniMind 的训练速度影响约等于零。

这不是说 softmax 白做了——它建立的 harness、CUDA/Triton 双实现、基准方法学是后面所有算子的地基。
但它**不是** MiniMind 集成的第一个目标。

## 2. 第一目标：RMSNorm

### 2.1 为什么是它

`elementwise` 占 44.2%，是所有类别里最大的一块。拆开看，最大的一块来自 RMSNorm：

MiniMind 的 RMSNorm 写法：

```python
def norm(self, x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

def forward(self, x):
    return (self.weight * self.norm(x.float())).type_as(x)
```

这一行 eager 代码，每次调用会被 PyTorch 拆成 **6~7 个 kernel**：

`pow` → `mean`(reduce) → `add` → `rsqrt` → `mul` → `mul`(weight) → `type_as`(DtoD memcpy)

而它在一步训练里被调用 **33 次**：

| 位置 | 次数 |
|---|---:|
| `input_layernorm`（每层一个） | 8 |
| `post_attention_layernorm` | 8 |
| `q_norm`（每头一个，在 attention 里） | 8 |
| `k_norm` | 8 |
| `model.norm`（最后） | 1 |
| **合计** | **33** |

33 次 × 每次约 7 个 kernel ≈ **230 次冗余 kernel 启动**，全部是 elementwise，全部要读写显存。

### 2.2 实测收益

把 RMSNorm 换成融合实现（先用 `F.rms_norm` 验证上界），端到端交替测量 4 轮：

| 版本 | ms/step | 每步 kernel 数 |
|---|---:|---:|
| 原始 | 146.67 | 1645 |
| RMSNorm 融合 | 125.80 | **1159** |
| | **-20.86 ms（-14.2%）** | **-486 次启动** |

交替 A/B 四次，方差极小（145.96–146.85 vs 125.36–126.26），这个数字是可重复的。

> **这个「上界」后来被自己的实现超过了，原因是测量路径。** 上表用的是
> `F.rms_norm`，但在 MiniMind 的真实调用里 `weight` 是 fp32、输入是 bf16，
> `F.rms_norm` 会因 dtype 不匹配而**不融合**（8 个 kernel、0.428 ms/次）；它之所以
> 相对 eager 还能省 20.86 ms，是因为 eager 更慢，而不是因为它真的只剩一个 kernel。
> 换成直接处理混合 dtype 的自有 kernel（HYPE-51）后，端到端在同样 `16 × 1` 条件下
> 拿到 **−25.91%**，`32 × 8` 真实训练循环下 **−28.41%**（§5.2）。HYPE-51 文档里
> 的「与 `F.rms_norm` 1.04×」也是同一件事：那个基准喂的是同 dtype 的 weight。

### 2.3 一个容易被误读的地方

RMSNorm 自己的 kernel 时间只有 **7.3 ms**，但融合后省了 **20.9 ms**。多出来的 13.6 ms 从哪来？

从被**顺带消灭掉的间接成本**：

| 被消灭的 kernel | 省下的时间 | 启动次数 |
|---|---:|---:|
| `vectorized_elementwise_kernel<4>` | -10.82 ms | -132 |
| `elementwise_kernel<128, 2>` | -7.66 ms | -100 |
| 另一个 elementwise | -2.89 ms | -54 |
| `Memcpy DtoD`（`.type_as` 的 fp32→bf16） | **-2.49 ms** | **-33** |
| `reduce_kernel` | -1.45 ms | -33 |

**所以真正的收益是「少启动 486 次」+「少走 33 次显存往返」，不是「算术变快了」。**
这一点很重要：它说明在这块卡上、在这个模型规模下，**最大的优化空间是减少 kernel 启动和显存往返，而不是优化计算**。

## 3. 集成架构

### 3.1 三条原则

1. **不改 MiniMind 的代码。** 集成层在外部用 monkey-patch 完成，MiniMind 仓库保持干净、可随时 `git pull`。
2. **可以逐算子开关。** 每个算子独立启用/禁用，这样能做 A/B，也能在任何一步回滚。
3. **每步都有数值校验。** 换掉算子后立刻比对 loss 和梯度，不允许「快了但不同」。

### 3.2 目录结构

```
miniops/                          # 算子库（已有）
  harness/                        # 测试 + 基准台架
  ops/                            # autograd.Function 封装
  ...

integrations/
  minimind/
    patch.py                      # monkey-patch 入口
    verify.py                     # 数值一致性校验
    bench_ab.py                   # A/B 基准，产出报告表
    README.md                     # 怎么用
```

### 3.3 使用方式

```python
from integrations.minimind.patch import apply
apply(["rmsnorm", "backend=cuda"])   # 只换 RMSNorm（CUDA 后端）
apply(["rmsnorm", "backend=triton"]) # 只换 RMSNorm（Triton 后端）
apply([])                            # 全部还原
```

真实用法（在 MiniMind 的 venv 里跑）：

```bash
/home/dovics/data/minimind/.venv/bin/python integrations/minimind/verify.py
/home/dovics/data/minimind/.venv/bin/python integrations/minimind/bench_ab.py --preset doc --preset official
```

## 4. 路线图

按「实测收益 ÷ 实现成本」排序。每一条都写明预期收益和验证方法。

| 顺序 | 算子 | 依据 | 预期收益 | 状态 |
|---|---|---|---:|---|
| 1 | **RMSNorm**（fwd+bwd） | 33 次/步，每次约 7 个 kernel | **−25.91%**（16×1 实测；32×8 为 −28.41%） | **已实现并集成** |
| 2 | **fused cross-entropy** | logits 是 5440 × 6400，交叉熵要在这个大张量上走好几趟 | 待测 | 未开始 |
| 3 | **SwiGLU 融合**（`silu(gate(x)) * up(x)`） | MLP 里的 elementwise，同属 44.2% 那一桶 | 待测 | 未开始 |
| 4 | softmax | 只在 `--flash_attn False` 时才有意义 | 0.6% 上限 | 已有实现 |
| 5 | matmul | 36.3%，但打不过 cuBLAS | 负收益 | 不做 |

### 为什么 RMSNorm 放第一

- 收益已实测（不是估算）：16×1 下 −25.91%，32×8 下 −28.41%
- 调用次数多（33 次/步），每次的冗余最大（约 7 个 kernel）
- 检验标准最容易定：融合前后 loss 必须逐位相同或在一个 ulp 内
- 实现起来是一个标准的行归约问题，和 softmax 共用一套 harness

### 为什么不做 matmul

matmul 占 36.3%，看起来很大。但 PyTorch 走的是 cuBLAS 的 tensor-core kernel
（`ampere_bf16_s1688gemm`、`cutlass_80_tensorop_bf16_s16816gemm`），
那是手写 kernel 极难打平的。softmax 的经验已经说明：到了带宽/算力天花板，
1.0× 就是成功。在 MiniMind 这个规模上花时间重写 matmul，期望收益是负的。

这条结论本身也是「成果」的一部分——**知道什么不该优化，比优化了什么更有价值。**

## 5. 怎么衡量「优化成果」

这是整个项目最需要说清楚的部分。快了多少不能只靠一句「变快了」，要有可复现的表。

### 5.1 三层指标

| 层级 | 指标 | 为什么需要 |
|---|---|---|
| **kernel 级** | 单个 kernel 的 device time | 证明这个算子本身写得好 |
| **训练步级** | ms/step、kernel 启动次数 | 证明它在真实模型里有用 |
| **收敛级** | 相同 step 数下的 loss 曲线 | 证明快了之后模型没变坏 |

前两层是性能，第三层是**正确性**。只有前两层就是「快但可能是错的」，这在训练里是灾难。

### 5.2 实测报告表

`integrations/minimind/bench_ab.py` 产出（5 轮交替，每轮 12 个 micro-step，括号内是每轮的 CV）。
三段完整表见 `docs/integration_ab_doc.md` / `_doc_acc8.md` / `_official.md`，均由脚本生成：

```
MiniMind 8L-768H · RTX 3070 · bf16 · seq 340 · miniops RMSNorm（CUDA 后端）

条件               batch×accum   ms/step   ±CV     kernel/step   vs 基线
baseline (eager)   16 × 1        149.10    0.16%      1659        1.00×
+ miniops RMSNorm  16 × 1        110.47    0.18%       970        1.35×   (-25.91%)
baseline (eager)   16 × 8        138.70    0.12%      1719        1.00×
+ miniops RMSNorm  16 × 8        100.07    0.12%      1030        1.39×   (-27.85%)
baseline (eager)   32 × 8        265.65    0.20%      1719        1.00×
+ miniops RMSNorm  32 × 8        190.19    0.18%      1030        1.40×   (-28.41%)
```

`ms/step` 是**每个 micro-step**（一次前向 + 反向），和 146.67 基线的口径一致。
`16 × 1` 是本文所有旧数字的测量条件；`32 × 8` 是 `train_pretrain.py` 的真实默认
（本卡可跑，峰值 5.97 GiB）。Triton 后端再快约 1%（三个条件下 109.36 / 98.99 / 187.94）。

正确性（`integrations/minimind/verify.py`，两个后端都过）：
- 前向：32 个 bf16 输入的 norm **最大 1 ulp、≥99.9958% 逐位一致**；第一层的 norm 实际
  收到 fp32（autocast 下 embedding 输出是 fp32，`.type_as` 是空操作），RMS 相对误差
  1.6e-7，且相对 fp64 不劣于 eager。
- 反向（对 fp64 真值，每模块取样）：**`dx` 比 eager 更准 7–25 倍** —— bf16 下
  eager 3.16e-2、我们的 kernel 1.66e-3（RMS 相对误差）；fp32 下 3.90e-6 → 1.67e-6。
  原因是 kernel 把 `rstd` 和行内 `dot` 都留在 fp32、只舍入一次，eager 会舍入中间结果。
  `dw` 两者都在 fp64 噪声底（bf16 下 3.2e-5 vs 1.8e-5），算平手。
- 梯度向量：相对 L2 9.9e-3、cosine 0.999951；作为参照，**同一个 eager 跑两遍**
  的相对 L2 就有 3.7e-3、cosine 0.999993 —— 这是固定 seed 下梯度归约本身的噪声底。
- 100 步真实训练（每步 AdamW，batch 2）：末步 loss 差 0.3–0.8%，逐 step 相对差从
  1.2e-4 长到 ≤5.6e-3，前约 10 步两臂完全相同。这是 AdamW 轨迹从 1-ulp `dx` 上
  累积出来的偏离，不是算子错误。

**收益约为原「−14.2% 上界」的两倍，原因在上界本身。** `F.rms_norm` 在 bf16 autocast +
MiniMind 的 fp32 `weight` 下会撞上 dtype 不匹配检查而**不融合**，回退成 8 个 kernel、
0.428 ms/次——也就是旧数字描述的 33×8 次启动、2.48 ms DtoD `.type_as` 和约 14 ms
elementwise。换成 bf16 weight 才是 1 个 kernel、0.0455 ms。所以旧「上界」是相对 eager
回退路径测的，不是相对融合 kernel；一个直接处理混合 dtype 的 kernel 自然能超过它。

按类别归因（`16 × 1` 条件，设备时间/step；脚本：`bench_ab.py` 的 profiler 通道）：

| 类别 | eager | 打补丁后 | 差值 | kernel 数差值 |
|---|---:|---:|---:|---:|
| elementwise | 49.11 | 18.58 | **−30.53** | −528 |
| memcpy/copy | 18.94 | 9.33 | **−9.62** | −161 |
| reduce | 5.14 | 0.56 | **−4.59** | −99 |
| matmul | 58.62 | 58.64 | −0.02 | 0 |
| optimizer | 14.48 | 14.48 | 0 | 0 |
| attention/softmax | 0.93 | 0.93 | 0 | 0 |
| **合计** | **148.56** | **110.11** | **−38.46** | **−689** |

matmul 和优化器一行未动，收益全部来自 norm 周边的启动与显存往返。

### 5.3 测量纪律

沿用已经踩过坑总结出来的三条（写在 `miniops/harness/benchmarks.py`）：

1. **交替 A/B 测量**，不顺序测。显卡空闲时 210 MHz、满载 1740/1965 MHz，顺序测会把频率波动当成收益。
2. **kernel 时间取自 CUDA activity stream**，不用 event 对——event 会把 Python 提交间隙算进去。
3. **先测 CPU 提交、再挂 profiler**，否则 profiler 的 hook 会污染后续计时。

RMSNorm 那组数字就是这么测的：5 轮交替，逐轮方差 0.10%–0.25%。

## 6. 下一步

1. ✅ 在 `miniops` 里实现 RMSNorm（CUDA + Triton，fwd + bwd），用现有 harness 验证
2. ✅ 建 `integrations/minimind/`：`patch.py` + `verify.py` + `bench_ab.py`
3. ✅ 跑 A/B，实测表见 §5.2（`docs/integration_ab*.md` 由脚本生成）
4. 再决定第二个算子做 CE 还是 SwiGLU——按融合 RMSNorm 之后的实测时间分布决定，不按直觉（S3）

**关于 batch 32（旧记录已更正）**：之前写的「batch 32 在这块 8 GB 卡上会 OOM」不再成立。
按 trainer 真实路径重测，`32 × 8` 峰值 **5.97 GiB**，本卡可以跑（见 §5.2 第三组条件）。
旧的 OOM 记录大概率是卡被其他进程占用时测的。集成验证里仍在 `16 × 1` 上保留一组
条件，只是为了和本文旧数字逐位可比。
