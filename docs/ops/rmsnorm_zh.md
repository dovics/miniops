# RMSNorm

[English](rmsnorm.md)

库里的第二个算子，也是第一个对着真实训练循环写的算子：MiniMind 一步训练里 `RMSNorm`
被调用 33 次（8 层 × input/post-attention norm、q_norm、k_norm，加最后的 `model.norm`）。
eager PyTorch 下每次调用拆成 6~7 个 kernel，其中一个是 `.type_as(x)` 带来的
fp32→bf16 `Memcpy DtoD`。把这 33 次全部换成单个融合 kernel，端到端上界已实测为
**−14.2%**（RTX 3070，batch 16 × seq 340，146.67 → 125.80 ms/step）。

这篇文档讲算子本身：它算什么、梯度怎么推、两个 kernel 怎么搭、对 `F.rms_norm`
测出来多少。

## 这个算子在算什么

RMSNorm 用每行的均方根做归一化，再乘以一个可学习的权重。和 LayerNorm 不同，它
**不减均值**、**没有 bias**：

$$y_i = w_i \cdot \frac{x_i}{\sqrt{\tfrac{1}{N}\sum_j x_j^2 + \epsilon}}
     = w_i \, x_i \, r, \qquad r = \left(\tfrac{1}{N}\sum_j x_j^2 + \epsilon\right)^{-1/2}$$

MiniMind 的 eager 实现就是

```python
def forward(self, x):
    return (self.weight * self.norm(x.float())).type_as(x)

def norm(self, x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
```

这段代码里有三处是承重的，两个 kernel 三处都照搬：

1. **规约在 fp32 里做。** 768 个 bf16 元素的平方和量级约 1e3，而 bf16 只有 8 位
   尾数，和的尾部全是舍入噪声。`.float()` 不是装饰——在 bf16 里累加的 kernel
   给出的答案肉眼可见地不一样。
2. **乘权重也在 fp32 里做。** MiniMind 里 `weight` 是 fp32 `Parameter`，autocast 下
   `x` 是 bf16，所以 `weight * (...)` 是 fp32，只有乘积被舍入。先把权重舍到 bf16
   再乘，等于先给缩放系数舍了一次，结果与 eager 差一个 bf16 ulp。
3. **eager 里 `.type_as(x)` 是单独一个 kernel。** 实测每次 22 KB × 33 次 ≈ 2.5 ms/步，
   纯粹的设备间拷贝。融合 kernel 直接写出目标 dtype，这笔开销就没了。

### 为什么用 rsqrt 而不是 1/sqrt

一条指令而不是两条，且中间量有界：`rsqrt` 就是 `1/sqrt`，但不把平方根物化出来，
所以中途不会出现接近溢出的值。它和 `1/sqrt(v)` 的差距最多一个 ulp。两个 kernel 在
fp32 下用 `rsqrtf`（CUDA）和 `tl.rsqrt`（Triton）；Triton 没有 fp64 的 `rsqrt`
lowering，所以那边 fp64 走精确的 `1/sqrt`。两者都对着同一个 eager 参考实现在 fp64
下验证过——选错了这一步会被抓到。

## 反向

设 `dy = ∂L/∂y`、`dz_i = dy_i w_i`、`N` 为行长。因为 `r` 依赖行内**每一个**元素，

$$\frac{\partial r}{\partial x_i} = -\frac{x_i\, r^3}{N}$$

由链式法则，`dx` 有两项：

$$dx_i = r\, dz_i - \frac{r^3}{N}\, x_i \sum_j dz_j x_j$$

其中的和 `⟨dz, x⟩` 是**每行一个标量**，所以反向是一趟行内规约加一趟应用——和
softmax 反向同构。

权重的梯度则是按**行**求和，不是按列：

$$dw_i = \sum_{\text{rows}} dy_i \, x_i \, r$$

这个不对称就是 kernel 要拆成三块（前向、`dx`、`dw`）而不是一个反向 kernel 的原因：
`dx` 是行内局部的，`dw` 是列内局部的。

## 实现

### Triton（`miniops/triton_kernels/rmsnorm.py`）

前向和 `dx`：一个 program 处理一块行，行只装一次，用 `tl.sum` 做规约。`dw`：两阶段
确定性规约——第一阶段的 grid 覆盖 (列块, 行块)，每个行块写一行 partial；第二个
kernel 把这些行按固定顺序求和。每个 (行块, 列) 组合恰好属于一个 program，所以不需要
原子操作，重复运行逐位一致。

这里有两个性能陷阱，都是剖析出来的而不是想出来的：

* **一个 program 管一条列带会把 `dw` 串行化。** 768 列、每块 128 列就是 6 个 program
  跑在 48 个 SM 上。把**行**这一维摊到 grid 上才让这个 kernel 并行起来。
* **一个 `[64, 1024]` 的 fp32 瓦片是每个 program 256 KB。** Triton 会把它溢出到
  local memory，kernel 慢 6 倍（5440×768 下 481 µs vs 81 µs）。改成一行一行走、
  累加进一个 `BLOCK_N` 向量，整个工作集都留在寄存器里。

保存 `rstd`（每行一个值，fp32；fp64 输入存 fp64）让反向不必重算平方和。5440 行也才
22 KB，而重读一遍 `[5440, 768]` 的输入要 8 MB。

### CUDA（`csrc/rmsnorm.cu`）

按行宽选两种布局：

* **行宽 ≤ 256（q/k norm，`head_dim = 96`）：一行一个 warp，一个 block 8 行。**
  整行在一个 warp 内，规约就是一条 `__shfl_down_sync`——不用共享内存，不用
  `__syncthreads`。一行一个 block 的版本在 96 列时会让 256 个线程里的 160 个闲着。
* **更宽的行：一行一个 block，整行在平方和那一趟和归一化那一趟之间**缓存在寄存器**里。
  每线程 `ITEMS` 个元素、间隔 `blockDim`，访存因此合并。超出寄存器预算的行
  （> 16k 元素）退回流式 kernel。

`dw` 是两个确定性阶段：partial kernel（grid 覆盖 列块 × 行块，每线程 `ITEMS` 列、
间隔 `blockDim`）和一个按固定顺序求和的 reduce kernel。三处布局都是量出来的：

| 做法 | 错的版本 | 对的版本 |
|---|---:|---:|
| 列主序 partial（第二阶段按 `row_tiles` 跨步读） | 40 µs | 5 µs |
| 32 线程的 block（总共 24 个 warp，这个 kernel 是延迟受限的） | 1100 µs | 88 µs |
| 一线程一列（96 列时每次事务只用上三分之一） | 53 µs | 25 µs |

### 调度与 dtype

两个算子的签名都是 `rmsnorm(x, weight, eps)`，`weight` 是长度 `x.shape[-1]` 的一维
张量，输出与 `x` 同 dtype。输出由 kernel **直接**写在目标 dtype 里——Python 侧没有
`.to(x.dtype)`，这才是重点（见上面第 3 条）。输入 dtype：fp32 / fp16 / bf16 / fp64。
权重 dtype：与输入相同，或 fp16/bf16 输入配 fp32 权重（autocast 的情形）。

## 正确性

显卡空闲时 `pytest -q` 全绿（407 passed）。rmsnorm 自己 150 个用例：

* 两个后端 × 完整 `dtype × shape` 矩阵，前向和反向，全部对着 eager 参考实现比；
* fp64 gradcheck 直接打**kernel**（两个后端都是）——CUDA 上 fp64 可用，Triton 那边
  走 `1/sqrt` 也可用；
* 关键形状：`(5440, 768)` 和 `(5440, 96)`（真实尺寸）、`(17, 1000)`（非 2 的幂）、
  `(1, 96)`（单行）、`(2, 8, 96)`（3-D，q_norm 实际看到的形状）、`(3, 20000)`
  （超出寄存器预算，走流式路径）。

两个真实形状相对 fp64 oracle 的最大误差：

| dtype | fwd | dx | dw |
|---|---:|---:|---:|
| fp32 | 1.1e-6 | 1.5e-6 | 7.7e-6 |
| fp16 | 3.9e-3 | 3.8e-3 | 5.4e-2 |
| bf16 | 3.0e-2 | 3.0e-2 | 4.9e-1 |
| fp64（CUDA） | 3.6e-15 | 1.8e-15 | 1.0e-14 |
| fp64（Triton） | 1.2e-12 | 1.3e-12 | 2.2e-11 |

**在 bf16 下与 MiniMind 的 eager 写法相比，两个后端都有 ≥ 99.999% 的元素逐位一致，
其余恰好差一个 bf16 ulp**（`tests/test_rmsnorm_ops.py`）。这就是这个子任务的
训练正确性门槛——「一个 ulp 以内或逐位一致」，不是「差不多」。剩下那一个 ulp 来自
规约顺序：一个 warp 逐 lane 加 768 个平方，和 `torch.mean` 的顺序不同，得到的 `r`
差一个 fp32 ulp，偶尔会跨过 bf16 的舍入边界。这不是 bug，除非用 fp64 算 `r` 否则
消不掉，而那样更慢、也不再等于模型今天的行为。

## 性能

RTX 3070（8 GB，SM 8.6）。完整表格（含 CPU 提交侧）：
[`rmsnorm_bench.md`](rmsnorm_bench.md)，由 `python benches/rmsnorm.py` 生成，没有手抄。

**每次迭代的 kernel 时间**，取自 CUDA activity stream，两个 MiniMind 实际调用的形状：

| shape | dtype | 阶段 | Triton | CUDA | `F.rms_norm` | 最好加速 |
|---|---|---:|---:|---:|---:|---:|
| 5440×768 | bf16 | fwd | 0.0431 ms | 0.0426 ms | 0.0442 ms | 1.04× |
| 5440×768 | bf16 | fwd+bwd | 0.1559 ms | 0.1650 ms | 0.1628 ms | 1.04× |
| 5440×768 | fp32 | fwd | 0.0839 ms | 0.0840 ms | 0.0974 ms | 1.18× |
| 5440×768 | fp32 | fwd+bwd | 0.2957 ms | 0.2951 ms | 0.3525 ms | 1.23× |
| 5440×96 | bf16 | fwd | 0.0076 ms | 0.0043 ms | 0.0136 ms | **3.16×** |
| 5440×96 | bf16 | fwd+bwd | 0.0230 ms | 0.0250 ms | 0.0501 ms | **2.18×** |
| 5440×96 | fp32 | fwd | 0.0073 ms | 0.0057 ms | 0.0170 ms | **2.97×** |
| 5440×96 | fp32 | fwd+bwd | 0.0403 ms | 0.0502 ms | 0.0644 ms | **1.60×** |

怎么读这张表：

* **前向已经贴住内存屋顶**，不可能更高：5440×768 bf16 下三个实现都在约 44 µs 里搬
  ~25 MB，就是这张卡能达到的带宽。那里 1.03× 的收益正好等于 DRAM 屋顶允许的那么多。
* **大赢面在窄行**（前向 CUDA 3.16×、Triton 1.79×）。`F.rms_norm` 一行起一个 256 线程的 block，96 列
  时那 256 个线程里 160 个什么都不干。warp-per-row 路径没有空 lane，也没有屏障。
* **`fwd+bwd` 每处都赢，但赢得少**，因为 torch 的反向本来就是三个大小合适的 kernel，
  我们也是三个——赚的是窄行的几何，不是 kernel 数量。
* **32 行这种极小形状比 torch 慢。** 三次启动加一个 `torch.zeros`，kernel 时间打平，
  Python 提交让我们落后。这类行在表里标 ⚠；MiniMind 没有 32 行的 RMSNorm 调用
  （最小的真实调用是 2720 行）。

### 不太好看的部分

在真实形状下 **kernel** 赢了，但 Python 比 kernel 还贵：CUDA 前向的提交是每次
0.07–0.09 ms，`F.rms_norm` 是 0.04–0.08 ms；`fwd+bwd` 约 1.0 ms 对 0.65 ms。这是
`autograd.Function` 包装的代价，和 softmax 文档里记的是同一件事。所以 33 次融合调用
能不能拿满 −14.2%，不能假定：训练步省下的是 elementwise 和 DtoD 那些 kernel，但每次
调用也要付 Python 的提交钱。这个比值由 stage 2（`integrations/minimind` 的 A/B
harness）去测，而不是在这里假设。

Triton 的 `dw` 里那个 `torch.zeros` 多一次启动；留着它是为了 partial buffer 一旦写错
不会悄悄累加进垃圾值。

## 性能剖析

```bash
tools/ncu_profile.sh rmsnorm forward
```

权限的坑和 softmax 一样：GeForce 驱动上 `ncu` 在
`NVreg_RestrictProfilingToAdminUsers=0` 之前不给计数器读数。这里没有结论依赖计数器
——上面那些布局数字都是 kernel 时间的 A/B 实测。

## 复现

```bash
pytest tests/test_rmsnorm_cuda.py tests/test_rmsnorm_triton.py -q
python benches/rmsnorm.py
```
