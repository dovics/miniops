# softmax

[English](softmax.md)

库里的第一个算子。它把整条流水线跑通一遍——参考实现 → CUDA → Triton → 测试 → 基准 → 剖析——选它是因为 kernel 本身足够简单，一旦出错，问题一定在工程链路而不是数学上。

## 这个算子在算什么

$$y_{ij} = \frac{e^{x_{ij}}}{\sum_k e^{x_{ik}}}$$

softmax 把一行原始分数（logit）变成概率分布，是每个 attention 块和大多数采样头的最后一步。它属于**内存受限**型：不管有多少个元素，每个元素都只被固定次数地访问，所以运行时间由**搬运多少字节**决定，而不是由算多少决定。后面所有的设计选择都源自这一点。

### 前向：为什么要先减掉最大值

直接算 $e^{x}$ 在 fp32 下：$x > 88.72$ 溢出成 `inf`（`FLT_MAX ≈ 3.40e38`），$x < -87.34$ 进入次正规数，到 $x \approx -104$ 才彻底变成 0。初始化不好的模型里这种量级的 logit 很常见；训练第一步之后，正常模型里也常见。

软 max 对平移不变，对任意标量 $c$：

$$
\operatorname{softmax}(x - c)_i
= \frac{\exp(x_i - c)}{\sum_j \exp(x_j - c)}
= \frac{e^{-c}\,\exp(x_i)}{e^{-c}\,\sum_j \exp(x_j)}
= \operatorname{softmax}(x)_i
$$

约掉的是因子 $e^{-c}$，不是 $c$ 本身。这个恒等式在实数上对**任意** $c$ 成立，换句话说 softmax 的**取值**根本不依赖平移量。区别只出现在浮点里：不同的 $c$ 意味着每个元素走不同的舍入路径，选 $c$ 就是在选哪条路径。取 $c = m$ 是下面这个论证选出来的那条，代价是多一次行内求最大值：

$$
\begin{aligned}
m &= \max_i x_i \\
e_i &= \exp(x_i - m) \\
y_i &= \frac{e_i}{\sum_j e_j}
\end{aligned}
$$

不溢出这件事靠的不是上面那个恒等式，而是指数自变量的取值范围被夹住了。设 $N$ 为行长、$S = \sum_j e_j$。因为 $m$ 是最大值，减法结果的舍入不会改变符号（真值 $\le 0$，向偶数舍入后仍 $\le 0$），所以

$$
x_i - m \le 0 \quad\Longrightarrow\quad 0 < e_i = \exp(x_i - m) \le e^0 = 1
$$

上界被除 argmax 那一项外处处取不到，而那一项恰好精确等于 $\exp(0) = 1$。于是

$$
1 \;\le\; S \;\le\; N
$$

下界来自那一项 $1$，上界来自其余每项都 $\le 1$。这个界跟行长无关：即便是 `int64` 索引能寻址的极限行长 $N \approx 9.2 \times 10^{18}$，也离 $\text{FLT\_MAX} \approx 3.4 \times 10^{38}$ 有 19 个数量级的余量，所以累加 $S$ 不可能溢出。至此分子、分母、商全部落在 $[0, 1]$ 或 $[1, N]$ 内，没有任何一步能越出 fp32 的范围；$S \ge 1$ 还顺带保证了不会除零。

上面只用了 $x_i, m$ 都是有限数这一条。若输入本身贴近 `±FLT_MAX`，$x_i - m$ 这一步自己就可能溢出（例如 $x_i \approx -\text{FLT\_MAX}$、$m \approx +\text{FLT\_MAX}$），但那种 logit 的 softmax 在数学上已经无意义了，不在这个 kernel 的承诺范围内。

对比不减最大值的情形：只要有一个 logit 越过 88.72，第一个 `exp` 就是 `inf`，往下 `inf / inf` 变成 `NaN`；就算单个都不溢出，$N$ 个接近 `FLT_MAX` 的正数相加也会在累加过程中溢出。减最大值把这两条路同时堵死了。

两个要说清楚的边界。其一，相对最大值低出 88 以上的元素仍会下溢到次正规数乃至 0，但它们的真值本来就在 $10^{-38}$ 以下，$y_i$ 记成 0 是正确结果。其二，输入里若含有 `+inf` 或 `NaN`，这套平移救不了——`inf - inf` 是 `NaN`，前向结果本就是未定义，kernel 也不该假装能处理。

### 反向：推导

设 $y$ 是前向输出，$\mathrm{d}y = \partial L / \partial y$。先求雅可比。记 $S = \sum_k e^{x_k}$，于是 $y_i = e^{x_i} / S$。对 $x_j$ 求导要分两种情形，因为 $x_j$ 既在分子 $e^{x_i}$ 里（当 $j = i$），又在分母 $S$ 里：

当 $j = i$，用商法则，分子分母都对 $x_i$ 求导：

$$
\frac{\partial y_i}{\partial x_i}
= \frac{e^{x_i} S - e^{x_i} \cdot e^{x_i}}{S^2}
= \frac{e^{x_i}}{S} - \left(\frac{e^{x_i}}{S}\right)^2
= y_i - y_i^2
$$

当 $j \ne i$，分子 $\partial e^{x_i}/\partial x_j = 0$，只有分母项 $\partial S/\partial x_j = e^{x_j}$：

$$
\frac{\partial y_i}{\partial x_j}
= -\frac{e^{x_i} \cdot e^{x_j}}{S^2}
= -y_i \, y_j
$$

用 Kronecker delta $\delta_{ij}$（$i = j$ 时为 1、否则为 0，即单位阵的元素）把两种情形合成一行：

$$
\frac{\partial y_i}{\partial x_j} = y_i \, (\delta_{ij} - y_j)
$$

代入验一下：$i = j$ 时 $\delta_{ij} = 1$，得 $y_i(1 - y_i) = y_i - y_i^2$；$i \ne j$ 时 $\delta_{ij} = 0$，得 $-y_i y_j$。与上面两式一致。

这个雅可比是**对称**的（$\delta_{ij}$ 对称，$y_i y_j$ 对称），所以 $\partial y_i/\partial x_j = \partial y_j/\partial x_i$——这也解释了为什么下面链式法则里用 $\partial y_j/\partial x_i$ 和上面的写法看起来指标对调了、结果却一致。

由链式法则

$$
\begin{aligned}
\frac{\partial L}{\partial x_i}
&= \sum_j \frac{\partial L}{\partial y_j} \frac{\partial y_j}{\partial x_i} \\
&= \sum_j \mathrm{d}y_j \, y_j \, (\delta_{ji} - y_i) \\
&= \mathrm{d}y_i \, y_i - y_i \sum_j \mathrm{d}y_j \, y_j \\
&= y_i \left( \mathrm{d}y_i - \sum_j \mathrm{d}y_j \, y_j \right)
\end{aligned}
$$

内层那个和 $\langle \mathrm{d}y, y \rangle$ 是**每行一个标量**，只算一次。所以：

$$
\mathrm{d}x_i = y_i \left( \mathrm{d}y_i - \langle \mathrm{d}y, y \rangle \right)
$$

其中 $\langle \mathrm{d}y, y \rangle = \sum_j \mathrm{d}y_j \, y_j$ 是一次行内规约。

一趟算这个点积，一趟把它用掉。注意这对内存流量意味着什么：反向需要再拿到 `y`。有两个选择——把前向的 `[M, N]` 激活存下来（多占内存，少读一次），或者从存下来的 `x` 重新算一遍（多读一次 `x`，多一趟 exp）。这里的两个实现都选择**重算**。对一个有几十层 attention 的 transformer 来说，这省掉了每层一份和 logits 一样大的激活，这也是这类 kernel 的惯常取舍。

CUDA kernel 里有一处必须小心：重算出来的 `y`，在进入反向运算之前必须**先按输出 dtype 舍入**。前向存的 `y` 是 bf16，反向重算出来是 fp32。不做这一步舍入，反向就在用一个保存的张量从来没拥有过的精度，梯度会和 autograd 的结果差好几个 ulp——这正是 bf16 梯度测试抓到的。

## 实现

### Triton（`miniops/triton_kernels/softmax.py`）

一行一个 program，整行用一次 `tl.load` 装进来，用 `tl.max`/`tl.sum` 做规约，最后 `tl.store` 写回。每个方向大约 30 行。**学习阶段建议从这个版本读起**：数据怎么摆一目了然，规约怎么落到 warp shuffle 上由 Triton 替你完成。

### CUDA（`csrc/softmax.cu`）

一行一个线程块（thread block）。每个线程负责 `ITEMS` 个元素，彼此间隔 `blockDim`，这样访存能合并（coalesce）；整行在几趟之间一直待在**寄存器**里。

另一种写法是流式（streaming）kernel，每趟都重新读 `x`——3 次读 + 1 次写，而缓存版是 1 次读 + 1 次写。本机实测：

| shape | 流式（3 次读） | 寄存器缓存（1 次读） | 倍数 |
|---|---:|---:|---:|
| 4096 × 1024 | 0.243 ms | 0.085 ms | 2.9× |
| 4096 × 4096 | 0.351 ms | 0.332 ms | 1.05× |
| 1024 × 16384 | 0.387 ms | 0.336 ms | 1.15× |

收益大的地方符合直觉，收益小的地方可能出乎意料：1024 列时行足够短，那三趟确实带来额外的真实流量；而到 4096 列以上，重读很大程度上被缓存层级吃掉了，收益只剩几个百分点。

> 这张表早先写的是「4096×4096 从 0.61 ms 降到 0.33 ms」。那个数字是在改 block size **之前**测的，等于同时变了两个变量。上面这组只变内存策略，重新测过。（本机 NCU 用不了，见[性能剖析](#性能剖析)，所以「被缓存吃掉」是推断，不是计数器读数。）

规约用 warp 内的 `__shfl_down_sync`，加每个 warp 一个值放共享内存，而不是共享内存树：树的每一层都要一次 `__syncthreads`（256 线程就是 8 次），shuffle 一次都不用。连续两次块级规约之间仍然需要屏障——第二次规约会覆盖第一次正在读的共享槽位。

行长超过寄存器预算时，会退回到流式 kernel。没有这个兜底，一个 32k 元素的行会申请超出 SM 容量的寄存器数，启动直接失败，报 `cudaErrorLaunchOutOfResources`（这一点也是被测试抓到的）。

### 维度处理

两个实现对外的签名都和 `torch.softmax` 一致，也都能接受任意 `dim`。非最后一维的情况，把张量看成 `[M, N]`、把被规约的那一维挪到最后。最常见的情形——连续、最后一维——完全跳过 reshape；反向路径上，Python 侧的 `movedim`/`view` 这一串调用比 kernel 启动本身还贵，这个快路径就是为此存在的。

## 正确性

RTX 3070 上 252 个测试全过（`pytest -q`），显卡空闲时零跳过，多次重复结果一致：

- 两个后端 × 完整的 `dtype × shape` 矩阵，前向和反向，全部对着 eager 参考实现比；
- fp64 下的 gradcheck：Triton 验的是 eager 推导，CUDA 直接验 kernel；
- 不依赖参考实现的性质检查：每行和为 1、与 `torch.softmax` 一致、平移不变性、大幅度下不溢出、非连续输入、3-D 张量上每个 `dim`；
- CUDA 和 Triton 互相比，误差不超过该 dtype 的一个 ulp——两个独立实现互相印证，是这里能拿到的最强证据；
- 随机 fuzzing：ndim 1–4、任意 `dim`、四种 dtype、连续与转置视图（`tests/test_softmax_fuzz.py`）——精心挑选的矩阵针对已知的失败模式，fuzzer 负责撞出没人想到的组合；
- **本文档自己写的每个数字**（`tests/test_doc_claims.py`）：每个被基准测试的形状也必须被正确性测试覆盖；前向必须打到内存带宽天花板；中等尺寸下前向是打平而不是领先；反向必须领先 torch 上面写的那个幅度。文档里的数字会悄悄过时，断言不会。

fp32 相对 fp64 参考的最大误差：前向约 `1e-8`，反向约 `1e-8`。bf16 下误差是 bf16 的一个 ulp，这是格式的极限，不是 kernel 的。

矩阵抓到过两个 bug，如果没有 dtype 覆盖，它们都是静默的：

1. **fp16/bf16 的行被用半精度装载和规约。** Triton kernel 的规约因此丢掉了大部分尾数。修法是半精度 dtype 先升到 fp32，写回时再舍入。
2. **bf16 梯度漂了好几个 ulp**，因为反向在 fp32 下重算 `y`，而前向存的是 bf16。修法是在反向用它之前，先按输出 dtype 舍入一遍。

## 性能

RTX 3070（8 GB，SM 8.6）。完整表格（含 CPU 提交侧）：[`softmax_bench.md`](softmax_bench.md)。输入是标准正态——为什么这件事比听起来重要，见[输入分布的说明](#输入分布的说明)。

**每次迭代的 kernel 时间**，取自 CUDA activity stream：

| shape | dtype | 阶段 | CUDA | Triton | torch | 加速（CUDA） |
|---|---|---:|---:|---:|---:|---:|
| 4096×1024 | fp32 | fwd | 0.084 ms | 0.084 ms | 0.085 ms | 1.00× |
| 4096×4096 | fp32 | fwd | 0.332 ms | 0.333 ms | 0.334 ms | 1.01× |
| 8192×2048 | fp16 | fwd | 0.168 ms | 0.167 ms | 0.176 ms | 1.05× |
| 1024×32768 | fp16 | fwd | 0.347 ms | 0.338 ms | 0.424 ms | 1.22× |
| 4096×1024 | fp32 | fwd+bwd | 0.210 ms | 0.209 ms | 0.335 ms | **1.59×** |
| 4096×4096 | fp32 | fwd+bwd | 0.827 ms | 0.828 ms | 1.329 ms | **1.61×** |
| 1024×32768 | fp16 | fwd+bwd | 1.110 ms | 0.877 ms | 1.573 ms | **1.42×** |

按物理规律来读这张表：

- **前向是平手，而且只能是平手。** 4096×4096 fp32 下三个实现都是 0.33 ms 搬 134 MB——约 400 GB/s，就是这张卡能达到的 DRAM 带宽。到了天花板，1.0× 是**成功**：说明手写 kernel 没在带宽上浪费任何东西。前向唯一的领先出现在 1024×32768 fp16（1.22×），那里 torch 的行分块策略对 32k 元素长的行不再划算。
- **赢面在反向**（1.4–1.8×）。torch 把 softmax 的反向拆成好几个 elementwise kernel；这里是一个融合 kernel，在寄存器里从 `x` 重算 `y`。启动次数更少，对内存的遍历次数更少，流量也就更少。
- Triton 和 CUDA 互相吻合到 2% 以内，只有最长的那一行例外：Triton 更简单的布局快了约 20%（0.877 vs 1.110 ms）。这是真实差距不是噪声：32k 元素的长行下，CUDA kernel 每线程缓存 16 个元素的做法压低了占用率。这里选择原样记录而不是调优掉。

### 不太好看的部分

在 4096×1024 上，**kernel** 赢了，但一个训练步不会赢。该形状下 `fwd+bwd` 每次迭代：

| | kernel 时间 | Python 提交 |
|---|---:|---:|
| miniops CUDA | 0.210 ms | 0.46 ms |
| miniops Triton | 0.209 ms | 1.03 ms |
| torch | 0.335 ms | 0.49 ms |

Python 侧的开销超过 kernel 的两倍。放到端到端循环里，GPU 会在两次启动之间空转，手写的算子看起来一点也不快——甚至可能更慢，因为 Triton 封装的单次调用开销比 torch 大。基准表把这些行标了 ⚠，而不是藏起来。

根源是 Python 的 `torch.autograd.Function` 封装：光 Triton 的启动封装每次就要 20–40 µs，`Function.apply` 再加约 50 µs，`engine:evaluate_function` 走 Python 节点还要更多。修法是用 `torch.library.custom_op` / C++ autograd 节点注册算子，让热路径留在 C++ 里。harness 会给出改完到底有没有用，而不是靠假设。

### 输入分布的说明

这个基准测试的第一版用的是**正确性**输入——每第 7 个 logit 乘 20，故意搞得很苛刻。这样的行做 softmax 后，约 2% 的输出落到 fp32 的 denormal 阈值以下。torch 的 kernel 于是从普通数据上的 0.331 ms 变成 0.388 ms，而手写 kernel 完全不受影响。于是基准报告了 4096×4096 上前向「快了 18%」——**这个数字跟 kernel 毫无关系**，它量的是参考实现里的一条 denormal 代码路径。

修法是结构性的：`OpSpec` 现在把 `bench_make_inputs` 从 `make_inputs` 里拆了出来，正确性测试可以继续保持苛刻，基准测试则用训练好的模型真实产生的分布。两个数字都是真的，但只有一个能说明这个算子的事。

### 这些数字是怎么来的

第一版用的是 `torch.utils.benchmark.Timer.blocked_autorange`——最顺手的工具——结果是一堆垃圾：一个 0.21 ms 的 kernel 测出 0.38–1.00 ms 的双峰分布。三个独立的问题，都是靠「拿 profiler 去核对 harness」而不是信任它才发现的：

1. **频率爬坡。** 这张卡空闲时 210 MHz，每次爆发在 1740 和 1965 MHz 之间二选一，差约 13%。顺序地先测 A 再测 B，两个后端可能落在不同的频率状态，凭空造出加速比。改成成对交替测量。
2. **event 计时量到了空隙。** 一批调用外面套一对 CUDA event，还会把 GPU 等 Python 提交下一次 launch 的空转时间算进去——在小 shape 上这就是墙钟时间的大头。改成累加 profiler 记录的 device duration。
3. **profiler 污染了后续的 CPU 计时。** 挂上去之后会在每次 launch 上留下 hook，让之后测到的提交耗时翻了大约一倍。改成先测 CPU 再上 profiler。

还有第四个，是被 `tests/test_doc_claims.py` 里那些「断言文档自己的说法」的测试揪出来的：就是上面那个输入分布。

记在 `miniops/harness/benchmarks.py` 里的教训是：**基准测试是一台测量仪器，没校准过的仪器会读出看起来很合理的胡说八道。**

## 性能剖析

```bash
tools/ncu_profile.sh softmax forward
```

脚本会采集对内存受限型 kernel 真正起决定作用的指标：实际 DRAM 吞吐占峰值的比例、读写字节数、每线程寄存器数、以及占用率的限制因素。

**本机还没跑起来过。** `ncu` 默认以 `ERR_NVGPUCTRPERM` 拒绝访问性能计数器，要在驱动层打开，需要 root：

```bash
echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' \
    | sudo tee /etc/modprobe.d/nvidia-profiling.conf
sudo update-initramfs -u && sudo reboot
```

这是一次性配置，不阻塞 harness。上面「已经到 DRAM 天花板」的结论是从「字节数 ÷ 时间」推出来的，不是从计数器读出来的。

## 在共享的 8 GB 卡上要注意两件事

两个这块硬件特有的问题，现在都由 harness 处理：

**显存。** 单次反向检查的峰值约是输入字节的 12 倍（两份输入副本、两份输出、两份梯度、比较用的临时空间）。8 GB 卡上独自跑没问题，但只要有另一个训练任务占着 6.6 GB 就是致命的。`case_skip_reason` 在**运行时**检查剩余显存——不是收集阶段，因为这个数在一次会话里会变——不够就带着原因跳过，而不是让一个 OOM 看起来像 kernel 的 bug。`conftest.py` 在每个测试之间把缓存块还给驱动。

**带宽。** DRAM 带宽同样是共享的。同一个前向，独自跑测出 400 GB/s，旁边有任务在训练时只有 184 GB/s。所以本文档里的说法都是**相对 torch 的比值**，而不是绝对吞吐。

## 复现

```bash
pytest tests/test_softmax_triton.py tests/test_softmax_cuda.py -q
python benches/softmax.py
```
