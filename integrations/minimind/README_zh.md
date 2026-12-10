# MiniMind 集成层

[English](README.md)

把 miniops 的算子 monkey-patch 进 MiniMind 的训练循环，先证明它算的是同一个东西，
再用交替 A/B 基准量出差多少。这里不改 MiniMind 一行源码：patch 替换的是 `RMSNorm`
**类对象**的 `forward`，一次赋值覆盖全部 33 个实例（8 个 `input_layernorm` + 8 个
`post_attention_layernorm` + 8 个 `q_norm` + 8 个 `k_norm` + 1 个 `model.norm`）。

```
integrations/minimind/
  patch.py       apply(["rmsnorm"]) / apply(["rmsnorm", "backend=cuda"]) / apply([]) —— 可逆
  verify.py      逐模块 ulp 对比 + 100 步 loss/梯度一致性
  bench_ab.py    交替 A/B，kernel 数取自 CUDA activity stream
  train.py       用打上 patch 的方式跑 MiniMind 自己的 trainer
  train_ab.py    用 trainer 本身跑两遍（eager vs patched），给整条训练循环计时
  _env.py        路径、解释器、数据集与 batch 构造
  README.md      本文件（英文）
  README_zh.md   本文件
```

## 解释器

两种实现都有，patch 进哪一种是显式选择的：

```python
apply(["rmsnorm"])                    # Triton —— 默认
apply(["rmsnorm", "backend=cuda"])    # 自己手写的 CUDA 扩展
apply([])                             # 还原成 eager
```

默认是 **Triton**，因为它不需要 CUDA 工具链、任何解释器都能跑；在 MiniMind 的
shape 下端到端两者相差约 1% 以内。本文档和 `docs/integration*.md` 里的**每一个数字
都是用 CUDA 测的**（`bench_ab.py` 会同时跑 eager / CUDA / Triton 三臂，生成表里
两者都在）。

模型跑在 **MiniMind 自己的 venv** 里（`/home/dovics/data/minimind/.venv`，
Python 3.13.3、torch 2.15.0+cu132、Triton 3.9.0）——只有它装了 `transformers` 和
`datasets`。miniops 通过 `sys.path` 挂进去；CUDA 扩展由 torch 按解释器 JIT 重建，
缓存在 `~/.cache/torch_extensions`（冷启动约 3 分钟，热启动约 0.4 秒）。

两个 venv 在 Python、torch、Triton 上全不一致（miniops 是 3.12 / torch 2.9.0+cu128），
所以在一边测的 kernel 不一定就是另一边跑的 kernel。这里的两个解释器都重建、都验过。

用不能 import `transformers` 的 Python 启动时，脚本会自动切到 MiniMind 的解释器重跑
自己 —— `python integrations/minimind/verify.py` 在哪个 venv 里都能用：

```bash
MINIMIND=/home/dovics/data/minimind

# 数值一致性，两个后端（约 4 分钟）
$MINIMIND/.venv/bin/python integrations/minimind/verify.py

# A/B 基准，每个条件 5 轮交替（每次约 2–3 分钟）
for p in doc doc_acc8 official; do
  $MINIMIND/.venv/bin/python integrations/minimind/bench_ab.py --preset $p \
      --rounds 5 --write docs/integration_ab_$p.md
done
```

`ninja` 已经装进 MiniMind 的 venv（`uv pip install ninja pytest`）。
torch 需要的是 `ninja` 这个**可执行文件**在 `PATH` 上；`_env.ensure_paths()` 会自动
把当前解释器的 `bin` 加进去 —— 这就是 HYPE-51 和路线图重测都踩过的「Ninja is
required」坑：ninja 装了，但不在 `PATH` 上。

## 怎么真跑一次带 patch 的训练

`trainer/train_pretrain.py` 结尾是 `if __name__ == "__main__":`，而且它从不
import 这个包，所以没有可以下钩子的地方。`train.py` 就是这个钩子：先打 patch，
再用 `runpy` 把控制权交给 trainer 自己的 `__main__` —— 训练循环、数据管道、
优化器、学习率调度、checkpointing 全是 trainer 的代码，这里一行都没重写。

```bash
MINIMIND=/home/dovics/data/minimind

# 20 个 micro-step，CUDA 后端（3070 上约 40 秒）
$MINIMIND/.venv/bin/python integrations/minimind/train.py --backend cuda --max-steps 20

# 同样 20 步，不打 patch，用来对比 loss
$MINIMIND/.venv/bin/python integrations/minimind/train.py --eager --max-steps 20

# 只打印将要执行的命令，不真的跑
$MINIMIND/.venv/bin/python integrations/minimind/train.py --backend cuda --max-steps 20 --dry-run

# 本脚本不认识的参数原样转给 train_pretrain.py
$MINIMIND/.venv/bin/python integrations/minimind/train.py --backend cuda -- --learning_rate 1e-3
```

端到端验证过：20 步，loss 8.369 → 7.844；并且**两个 micro-step 里被 patch 的算子
被调用了 66 次** —— 正好是 33 个 norm 点 × 2（前向 + 反向）。这是把算子包了一层
计数得出的，所以 patch 在 trainer 内部**确实生效**，不只是配置上了。

有三个默认值和直接 `python -m trainer.train_pretrain` 不同，都是为了让一次冒烟
运行不碰任何真实产物：

| 参数 | trainer 默认 | 这里 | 原因 |
|---|---|---|---|
| `--save_weight` | `pretrain` | `pretrain_miniops` | 绝不覆盖 `checkpoints/pretrain_768.pth` |
| `--num_workers` | 8 | 0 | 每个 worker 都要重新 import `datasets` 并 pin 住 1.2 GB 的 JSONL，短跑里这部分占大头 |
| `--log_interval` | 100 | 10 | 20 步的跑要能看到 loss 曲线 |

`--max-steps` 是**截断数据集**，不是改循环：trainer 自己算 `iters = len(loader)`、
在 `step == iters` 时打印和存档，所以小文件是通过它自己的逻辑把 epoch 变短的。

## 端到端训练 A/B（对外的主数字）

`bench_ab.py` 测的是被隔离出来的单步。`train_ab.py` 跑的是**trainer 本身**两遍 ——
同样的 seed、同样的数据、同样的 LR 调度、同样的 checkpointing —— 给整条循环计时：

```bash
$MINIMIND/.venv/bin/python integrations/minimind/train_ab.py --steps 1000 --rounds 3
```

结果（每轮 1000 个 micro-step，batch 32 × accum 8，3 轮交替，约 25 分钟）：

| 臂 | 墙钟 s | 训练 s | ms/micro-step | 加速 | 末步 loss |
|---|---:|---:|---:|---:|---:|
| eager | 281.7 | 262.2 | 262.2 | 1.00× | 5.3743 |
| + miniops RMSNorm (cuda) | 208.2 | 188.7 | 188.7 | **1.39×** | 5.3750 |

**逐轮配对的加速比 1.39× ± 0.02**（三轮分别 1.40×、1.37×、1.40×）—— 训练时间少 28%。
第 1000 步两者 loss 相差 0.0007（完整曲线见 `docs/train_ab.md`；那里也记了：两臂之间的
权重差并不比同一臂跑两遍之间的差更大）。

读这张表要注意两点：

* **单臂 CV 是 1.9% / 2.5%，超过 1% 的门槛 —— 但那是漂移，不是噪声。** 一次
  15 分钟的跑里显卡会单调变快（热与频率稳定：eager 三轮是 266.8 → 262.8 → 257.0 s）。
  两臂**同向**漂移，所以单臂均值会继承它、而逐轮比值会抵消它。该引用的是配对
  比值；单臂 CV 之所以也打印出来，就是为了让漂移可见而不是被藏起来。
* **存 checkpoint 的时间算在两臂的墙钟里。** trainer 最后一步必存（1.4 GiB，约
  10 秒），这是两臂都有的常数，所以上面的加速比是**偏保守**的。

这是 **1.39×**，不是 20 步冒烟跑里 `262/189` 读出来的约 2× —— 短跑被启动开销和
冷卡主导。

## 「一步」到底指什么

`train_pretrain.py` 默认 `batch_size=32`、`accumulation_steps=8`：AdamW 和
`clip_grad_norm_` 每 8 个 **micro**-step 才跑一次。`docs/integration*.md` §1.1 是按
每步都跑优化器 profile 的，把它的占比放大了 12 倍（12.61 ms/8.6% 对真实的 0.69%）。
`bench_ab.py` 会写明自己测的是哪种循环：

| preset | batch | accum | 是什么 |
|---|---:|---:|---|
| `doc` | 16 | 1 | 文档里所有已发布数字的测量条件 |
| `doc_acc8` | 16 | 8 | trainer 的累积形状，batch 留了余量 |
| `official` | 32 | 8 | trainer 的真实默认（能跑：峰值 5.97 GiB） |

表格里的 `ms/step` 一律是**每个 micro-step**（一次前向 + 反向），也就是 146.67 基线
所用的口径。

## 结果（RTX 3070 8 GB，bf16，seq 340，5 轮交替）

完整表见 `docs/integration_ab*.md`（脚本生成）。以 CUDA 后端为准：

| 条件 | 基线 ms/micro-step | + miniops RMSNorm | 收益 | kernel 数 |
|---|---:|---:|---:|---|
| `doc` 16×1 | 149.10 | **110.47** | **−25.91%** | 1659 → 970 |
| `doc_acc8` 16×8 | 138.70 | **100.07** | **−27.85%** | 1719 → 1030 |
| `official` 32×8 | 265.65 | **190.19** | **−28.41%** | 1719 → 1030 |

逐轮方差 0.10%–0.25%（CV），远在 1% 的门槛以内。Triton 后端在这里再快约 1%
（109.36 / 98.99 / 187.94）。

**收益约为文档里那个「−14.2% 上界」的两倍，原因就在上界本身。** `F.rms_norm(x,
shape, weight)` 在 bf16 autocast 加 MiniMind 的 fp32 `weight` 下会撞上 dtype 不匹配
检查而**不融合**：回退成 8 个 kernel、0.428 ms/次（旧数字描述的 33×8 = 264 次启动、
2.48 ms DtoD `.type_as` 拷贝、约 14 ms elementwise 就是这条回退路径的成本）。换成
bf16 weight 才是 1 个 kernel、0.0455 ms —— 一条 MiniMind 从不走的、便宜约 9 倍的路径。
所以那个「上界」是相对 eager 回退路径测的，不是相对融合 kernel；一个直接处理混合
dtype 的 kernel 自然能超过它。

`doc` 条件的按类别归因（profiler 分类，每 micro-step）：

| 类别 | eager ms | 打补丁后 ms | 减少 | kernel 数减少 |
|---|---:|---:|---:|---:|
| elementwise | 49.11 | 18.58 | **−30.53** | −528 |
| memcpy/copy | 18.94 | 9.33 | **−9.62** | −161 |
| reduce | 5.14 | 0.56 | **−4.59** | −99 |
| matmul | 58.62 | 58.64 | −0.02 | 0 |
| optimizer | 14.48 | 14.48 | 0 | 0 |
| attention/softmax | 0.93 | 0.93 | 0 | 0 |
| **合计** | **148.56** | **110.11** | **−38.46** | **−689** |

matmul 和优化器一行未动，符合预期 —— 收益全部来自 norm 周边的启动与显存往返。
自有 norm kernel 代替的是 33×1 次启动（约 7 ms），融合 kernel 在 5440×768 上一次
0.043 ms，所以剩余时间不在 kernel 本身；也没有 Python 侧转换可怪（输出 dtype 由
kernel 直接写出）。

## 正确性（见 `verify.py` 输出）

* 类 patch 覆盖 33/33 个实例。
* 逐模块前向，输入用的是每个实例**真实收到**的张量：
  **32 个 bf16 输入：最大 1 ulp、≥99.9958% 逐位一致**；第一层的 norm 收到的是
  **fp32**（autocast 下 embedding 输出保持 fp32，`.type_as` 在那里是空操作）——
  RMS 相对误差 1.6e-7，且对 fp64 真值并不比 eager 差。
* **反向对 fp64 真值**：`dx` 在每个模块上都比 eager **更接近真值 7–25 倍**
  （bf16：3.16e-2 → 1.66e-3 RMS 相对；fp32：3.90e-6 → 1.67e-6）。kernel 把 `rstd`
  和 `dot` 留在 fp32、只舍入一次，eager 会舍入中间结果。`dw` 两者都在 fp64 噪声底，
  算平手（bf16 下 3.2e-5 vs 1.8e-5）。
* 100 步固定权重：逐 step loss 最大差 2e-4，梯度向量相对 L2 9.9e-3（**同一个 eager
  跑两遍**的噪声底就有 3.7e-3），cosine 0.999951（噪声底 0.999993）。
* 100 步真实训练（每步 AdamW，batch 2）：末步 loss 差 0.3%–0.8%，逐 step 相对差从
  1.2e-4 长到 ≤5.6e-3 —— 这是 AdamW 轨迹从 1-ulp `dx` 上累积出来的偏离，前约 10 步
  两臂完全相同。（`verify.py --steps 100` 会打印。）
* A/B 的 loss 列：两臂看到完全相同的权重和 batch，所以 loss@1 前四位小数一致
  （8.9018 vs 8.9020）—— 时间差不是数据或权重造成的。
* `apply([])` 还原的是 eager 的原始函数对象；来回开关两次输出逐位一致，MiniMind
  仓库的 `git status` 保持干净。

## 已知限制

* **batch 16 与 32。** 两者都能跑（32×8 峰值 5.97 GiB）；文档里「batch 32 会 OOM」
  那条已经过期 —— 那是在显卡被别的进程占用时测的。`--batch-size` 可以覆盖 preset。
* **`verify.py` 在一个进程里跑两臂**，所以它的训练对比用 batch 2（在 8 GB 卡上，
  两臂 × 反向图在 batch 3 就会 OOM）。A/B 基准仍然用真实 batch；这个检查只需要能
  对比两次运行。
* **loss 本身不是速度证据。** A/B 的 loss 列在步与步之间保持权重不变，两臂看到的是
  完全相同的权重和 batch。
* **这个尺寸下 Triton 比 CUDA 快约 1%**；这个差值和两臂各自的 CV 处于同一量级，
  应当视为打平。如果你在意进程启动时不要触发一次 Triton 编译，就选 CUDA。
