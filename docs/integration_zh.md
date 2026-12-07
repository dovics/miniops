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
apply(["rmsnorm"])          # 只换 RMSNorm
apply(["rmsnorm", "ce"])    # 换 RMSNorm + 融合交叉熵
apply([])                   # 全部还原
```

## 4. 路线图

按「实测收益 ÷ 实现成本」排序。每一条都写明预期收益和验证方法。

| 顺序 | 算子 | 依据 | 预期收益 | 状态 |
|---|---|---|---:|---|
| 1 | **RMSNorm**（fwd+bwd） | 33 次/步，每次约 7 个 kernel | **-14.2%**（已实测上界） | 待实现 |
| 2 | **fused cross-entropy** | logits 是 5440 × 6400，交叉熵要在这个大张量上走好几趟 | 待测 | 未开始 |
| 3 | **SwiGLU 融合**（`silu(gate(x)) * up(x)`） | MLP 里的 elementwise，同属 44.2% 那一桶 | 待测 | 未开始 |
| 4 | softmax | 只在 `--flash_attn False` 时才有意义 | 0.6% 上限 | 已有实现 |
| 5 | matmul | 36.3%，但打不过 cuBLAS | 负收益 | 不做 |

### 为什么 RMSNorm 放第一

- 收益已实测（不是估算）：14.2%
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

### 5.2 报告表的样子

`integrations/minimind/bench_ab.py` 产出的表（示意，数字待实测）：

```
MiniMind 8L-768H · RTX 3070 · bf16 · batch 16 × seq 340

配置                        ms/step   kernel/step   vs 基线   loss@100step
baseline (eager)             146.67        1645        1.00×      4.9259
+ fused RMSNorm              125.80        1159        1.17×      ~4.9259
+ fused CE                     ...          ...          ...          ...
```

`vs 基线` 和 `loss@100step` 必须同时改善，缺一不可信。

### 5.3 测量纪律

沿用已经踩过坑总结出来的三条（写在 `miniops/harness/benchmarks.py`）：

1. **交替 A/B 测量**，不顺序测。显卡空闲时 210 MHz、满载 1740/1965 MHz，顺序测会把频率波动当成收益。
2. **kernel 时间取自 CUDA activity stream**，不用 event 对——event 会把 Python 提交间隙算进去。
3. **先测 CPU 提交、再挂 profiler**，否则 profiler 的 hook 会污染后续计时。

RMSNorm 那组数字就是这么测的：4 轮交替，方差在 1% 以内。

## 6. 下一步

1. 在 `miniops` 里实现 RMSNorm（CUDA + Triton，fwd + bwd），用现有 harness 验证
2. 建 `integrations/minimind/`，先只做 `patch.py` + `verify.py`
3. 跑 A/B，把实测表填进本文档
4. 再决定第二个算子做 CE 还是 SwiGLU——按实测数据决定，不按直觉

**卡点**：MiniMind 的 batch 32 在这块 8 GB 卡上会 OOM（实测），所以集成验证用 batch 16。如果要复现 MiniMind 官方训练配置，需要更大显存的卡。
