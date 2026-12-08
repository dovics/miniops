# miniops

[English](README.md)

手写的 LLM 算子库，CUDA C++ 与 Triton 两条实现路线。目标是通过**从头实现**大模型里最吃性能的那些算子——前向、反向，以及和 PyTorch 的性能对比——来搞清楚 transformer 内部到底在算什么，而不是直接调用 `torch.nn.functional`。

所有代码都按数学推导和公开文档自己写。没有拉取、复制任何上游算子库（flash-attention、liger-kernel、cutlass 示例）的代码。

## 算子

| 算子 | 实现 | 前向 | 反向 | 基准测试 |
|---|---|---|---|---|
| softmax | CUDA、Triton | 有 | 有 | 有 |
| rmsnorm | CUDA、Triton | 有 | 有 | 有 |

每个算子都是 `torch.autograd.Function`，签名与对应的 PyTorch 接口一致，模型里可以直接替换、不用改别的地方。

## 文档

- [softmax](docs/ops/softmax_zh.md)
- [rmsnorm](docs/ops/rmsnorm_zh.md) —— 第一个对着真实训练循环写的算子；与 MiniMind 的 eager 写法在 bf16 下差一个 ulp 以内
- [MiniMind 集成方案](docs/integration_zh.md) —— 实测 MiniMind 训练步的时间去向，以及按收益排序的算子接入路线（[English](docs/integration.md)）
- [MiniMind 集成层](integrations/minimind/README_zh.md) —— patch / verify / A/B 三件套，以及端到端实测收益（[English](integrations/minimind/README.md)）

## 目录结构

```
miniops/
  harness/         正确性测试框架、容差注册表、基准测试运行器
  refs/            纯 PyTorch 参考实现（标准答案）
  ops/             对外暴露的 autograd.Function 封装，一个算子一个模块
  triton_kernels/  Triton kernel
  specs/           每个算子的 shape/dtype 矩阵，测试和基准共用
csrc/              CUDA kernel（module.cu 持有唯一的 PYBIND11_MODULE 块）
tests/             pytest 测试（由 spec 驱动）
benches/           基准测试入口
tools/             Nsight Compute 剖析脚本
docs/ops/          每个算子的原理讲解（中英双语）与生成的性能表
integrations/     给使用这些算子的模型用的外部 monkey-patch 层
```

所有文档都出中英两份 —— 约定写在 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 环境准备

```bash
uv venv .venv --python 3.12
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install pytest numpy ninja
source .venv/bin/activate
```

`ninja` 是必须的：CUDA kernel 通过 `torch.utils.cpp_extension` 编译，它会在背后调用 ninja。没有 GPU（或没有 `nvcc`）时，CUDA 相关测试会自动跳过，其余部分照常运行。

## 运行

```bash
pytest -q                      # 有 GPU 时跑完整矩阵
python benches/softmax.py      # 性能对比表
python benches/rmsnorm.py      # 同上，对着 F.rms_norm
python benches/softmax.py --markdown --no-backward
tools/ncu_profile.sh softmax forward
```

在没有 GPU 的机器上，`pytest` 会通过 `TRITON_INTERPRET=1` 让 Triton kernel 走 CPU 解释器，而不是直接跳过。这个解释器只模拟 fp32 运算，所以 fp16/bf16/fp64 的用例在那里会被跳过——这是设计如此，见 `miniops/harness/runtime.py`。

## harness 是怎么工作的

每个算子声明一个 `OpSpec`（`miniops/harness/op.py`），里面包含：参考实现、候选实现，以及四个矩阵——前向正确性、反向正确性、gradcheck、基准测试。测试和基准读的是**同一个** spec，所以在任何一处加一个 shape，两边都会覆盖到，不会出现偏差。

harness 强制四条规则，每一条都是因为「不做的话，测试会通过但什么也没测到」才加的：

1. **容差是注册的，不是在每个测试里临时拍脑袋。** `tolerances.py` 里存 `(算子, 阶段, dtype) → (rtol, atol)`。这样性能回归会表现为真实的数值变化，而不是「有人悄悄改了阈值」。
2. **harness 自己也要被测试。** `tests/test_harness.py` 会把 NaN、inf、形状不匹配、以及低于容差的差异喂给比较器，断言它对每种情况都反应正确。
3. **gradcheck 验的是推导，不是便利封装。** 有限差分在 fp64 下针对 eager 参考实现运行。然后 kernel 再通过 fwd/bwd 矩阵与同一个参考比较——这条链（数值差分 == 参考反向 == kernel 反向）才是 kernel 梯度的证明。Triton 没有 fp64 的 exp，所以没法直接对它做 gradcheck；CUDA kernel 支持 fp64，因此直接对它做 gradcheck。
4. **退化形状也在矩阵里。** 单元素张量、非 2 的幂的行长、非连续的视图、对 3-D 输入沿 dim 0 规约。这些正是会搞崩朴素实现的情况，所以它们是正式的测试用例，不是事后补的。

## 性能是怎么测的

kernel 时间来自 CUDA activity stream，不是墙钟时间：如果在一次批量调用前后放一对 CUDA event，测到的还包含了 GPU 等待 Python 提交下一个 launch 的空隙——在小 shape 上这就是大部分时间。`fwd` 和 `fwd+bwd` 都测，并且同时报告 CPU 端的提交开销；当 Python 侧比 kernel 还大时，那一行会被标上 ⚠，而不是当作「纯赚的加速」呈现。

第一版用的是 `torch.utils.benchmark.Timer.blocked_autorange`，结果是一堆双峰的垃圾数据（一个 0.21 ms 的 kernel 测出 0.38–1.00 ms），原因是显卡频率跳变，以及 event 计时把提交空隙算了进去。推理过程和三个修法写在 `miniops/harness/benchmarks.py` 和 `docs/ops/softmax_zh.md` 里。一句话总结：**基准测试是一台测量仪器，没校准过的仪器会读出看起来很合理的胡说八道。**

性能数字只在产生它的那台机器上有意义。`docs/ops/` 里的表是重新生成的，不是抄来的。

## Nsight Compute

`tools/ncu_profile.sh` 会在 `ncu` 下运行 kernel，采集对内存受限型 kernel 真正重要的指标：实际 DRAM 吞吐占峰值的比例、读写字节数、每线程寄存器数、占用率限制因素。

在 GeForce 驱动上，`ncu` 默认会以 `ERR_NVGPUCTRPERM` 拒绝访问性能计数器。一次性修复命令写在脚本开头的注释里，也在 `docs/ops/softmax_zh.md` 里。
