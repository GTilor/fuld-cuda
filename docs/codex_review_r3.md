# Round 3 最终签收复审

> **后续补丁记录**：本报告 Critical 表中提及的最后 2 处极端边界（DLPack 偏移切片字节重叠判定、`state["global"]["momentum"]` 非参数键回滚）已在后续提交中于 [optimizer.py](../fuld_cuda/optimizer.py) 和 [test_cuda_suite.py](../tests/test_cuda_suite.py) 全部修复并通过回归测试。

**Tesla T4 单卡 FP32 复现实验及已测 CUDA C++／Triton eager、Graph 路径通过验收。套件完整签收暂缓。** R2 的原始用例已通过，补测仍发现两处可静默破坏训练状态的边界。 [R2 审查报告](./codex_review_r3.md)

## 复测证据

- **云端实机。** 从 Drive 取回的保存版在 Tesla T4（`sm_75`）、PyTorch `2.14.1+cu130`、CUDA `13.0`、Triton `3.8.0` 上记录了 **`4 passed, 1 warning in 80.38s`**。覆盖重叠切片拒绝、指定 FMA 用例的权重和动量均有限且 `nf=0`、Triton `TRACK_NF=True` 注入 `Inf`。CUDA C++ 和 Triton 各重放两次 Graph，共 20 步，末步权重与动量均通过 eager 对照。六组单步权重对照的最大绝对差为 `2.38e-7`。 [云端 pytest 原始输出](https://colab.research.google.com/drive/1qh3q6O9UMzn-zb-Reqy_MH0oMW8UNrRa#scrollTo=gVVAtAeaGo87) · [CUDA 用例](../tests/test_cuda_suite.py#L313) · [Triton 用例](../tests/test_cuda_suite.py#L374)
- **版本一致性。** 云端与本地 notebook 的 7 个单元源码一致，两份内嵌包的 4 个核心文件均与工作区逐字节一致。本地 notebook 未保存执行输出，实机原始日志保存在 Drive。本机 Apple Silicon、PyTorch `2.11.0` 复跑得到 **`2 passed, 2 skipped`**，两个 GPU 测试因无 CUDA 跳过。 [本地 notebook 解包入口](../notebooks/FULD_NVIDIA_CUDA_Colab.ipynb#L542) · [本地结果归档](./colab_t4_results.md#L9)

## Critical

| R2 项目 | R3 结论与复测 |
|---|---|
| **权重、动量的梯度别名保护** | **原用例通过，仍有阻塞。** 普通 `p.grad = p.detach()` 得到 `p=0.99`，`p.grad = flat_v` 的对应切片得到 `p=1.09, v=0.90`。本机对第二个参数的同一片内存用 `torch.from_dlpack()` 重新包装后，数据地址相同，存储起始地址相差 16 字节。保护逻辑只比较存储起始地址，漏判后清梯度会把权重或动量写成 **`0`**。融合分支的共用 Python 清理代码和逐参数回退均复现。 [别名判定](../fuld_cuda/optimizer.py#L576) · [融合清理](../fuld_cuda/optimizer.py#L838) · [回退清理](../fuld_cuda/optimizer.py#L881) · [PyTorch DLPack 文档](https://docs.pytorch.org/docs/2.11/generated/torch.from_dlpack.html) |
| **检查点校验与回滚** | **有限性和 pre-hook 修复通过，回滚仍有阻塞。** 本机确认 `NaN`、`±Inf`、转 FP32 后溢出的 `1e100` 均被拒绝。pre-hook 原地修改 `fuld_meta` 后，`mode="paper"`、`linear_scale=0.5` 和计算缓存均生效。抛异常的 post-hook 能保留 `state["global"]={"tag":42}`，但若其中还含 `"momentum": tensor([9.])`，回滚后该字段消失。快照对所有字典都排除了 `momentum`，回滚只给参数状态补回该字段。 [快照](../fuld_cuda/optimizer.py#L597) · [pre-hook](../fuld_cuda/optimizer.py#L623) · [有限性校验](../fuld_cuda/optimizer.py#L668) · [回滚](../fuld_cuda/optimizer.py#L696) |

## Major 与签收范围

- **冻结、回退计数、批索引通过。** 冻结参数持有独立旧梯度时，权重和动量均不变。本机在 `step()` 期间禁用 `.item()`，回退路径仍正确统计两处非有限值。两个 Graph 入口均拒绝浮点及布尔索引，`int32/int64` 能进入后续校验。条件反传仍遵循已写明的清梯度契约，复测省略 `set_to_none=True` 时未参与反传的参数从 `1.09` 漂到 `1.18`，显式清为 `None` 后保持 `1.09`。 [冻结分支](../fuld_cuda/optimizer.py#L799) · [回退计数](../fuld_cuda/optimizer.py#L876) · [清梯度契约](../fuld_cuda/optimizer.py#L415) · [FULD 索引](../experiments/exp2_mnist_bench.py#L175) · [SGD 索引](../experiments/exp2_mnist_bench.py#L210)
- **C++ 重叠检查通过，FMA 极值缺口仍在。** T4 覆盖了 `buf[:16]` 与 `buf[1:17]` 的拒绝，以及 `n=17` 的标量分支。指定双有限 FMA 用例通过。R2 的另一个用例 `decay=-2, lr=2, v=2e38, g=-2e38` 的精确动量为 `0`，本机按 CUDA 表达式复算 `fmaf` 得到 `-Inf`，CPU 参考路径也得到 `-Inf`。原因是传入 FMA 前 `v*decay` 已溢出。元素数能被 4 整除时的错位地址分支仍缺实机用例。 [字节区间检查](../fuld_cuda/optimizer.py#L217) · [FMA 实现](../fuld_cuda/optimizer.py#L125) · [CUDA FMA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html)
- **BF16 门槛、SGD 标注和归档通过。** T4 保存日志显示 `NativeBF16=False`，Part A/C 均跳过 BF16。Part C 的 `fused/unfused` 标签与 SGD 构造分支一致。归档已补齐 Part B 的 `α=2.0`，CUDA 三档相对 fused SGD 的 `1.22× / 1.04× / 1.05×` 与原始输出一致。Part D 的 56 组准确率也逐项一致，归档标明为单种子近似复现。 [BF16 门槛](../experiments/exp2_mnist_bench.py#L42) · [Part C 标注](../experiments/exp2_mnist_bench.py#L491) · [基准归档](./colab_t4_results.md#L54)

**待实机验收**包括当前设备为 `cuda:0` 时在 `cuda:1` 的非默认流上运行，以及 Ampere+（`sm_80+`）原生 BF16。Triton 在 T4 上的通过记录适用于本次内核和工具链组合，Triton 3.8 公布的 NVIDIA 支持范围从 `sm_80` 起。 [硬件范围归档](./colab_t4_results.md#L92) · [Triton 3.8 官方兼容范围](https://github.com/triton-lang/triton/blob/v3.8.0/README.md#compatibility)
