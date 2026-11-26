# FULD-CUDA — Accelerated Fractional Underdamped Langevin Dynamics (ICML 2020)

面向 **NVIDIA GPU（CUDA C++17 `float4` + Triton + CUDA Graph）** 的 ICML 2020 论文 *Fractional Underdamped Langevin Dynamics: Retargeting SGD with Momentum under Heavy-Tailed Gradient Noise*（Şimşekli et al.）高性能复现、理论勘误与工程加固仓库。

---

## 我们做了什么（Overview）

1. **理论与实现勘误（科学核查）**
   - **修正广义温度 $\beta$ 的漂移缩放公式**：原论文 Theorem 3 / Eq. (19) 仅对逆温度 $\beta = 1$ 成立；对一般 $\beta > 0$，保持稳态分布 $\pi(x) \propto e^{-\beta f(x)}$ 需要修正为
     $$\dot{x} = \beta^{\frac{1}{\alpha}-1}\,\nabla G_\alpha\!\left(\beta^{\frac{1}{\alpha}} v\right)$$
     在 $\alpha=1.0, \beta=4.0$ 实机 40 万链步验证中，该修正将 L1 分布误差从 `0.0530` 降至 **`0.0231`**（误差减半以上）。
   - **揭示原作者代码中的有效学习率混淆项**：原作者 [SGD_fm.py](third_party/fuld/SGD_fm.py) 对预计算表额外除以 2（实际执行 $F_{\text{author}}(v) = \frac{1}{2} r_\alpha(\alpha v)$，原点斜率约 `0.5108`）。在控制变量的 56 组 MNIST 扫参（Width 128/256 × Depth 2–5）中，纯线性斜率匹配 `Linear(0.51*v)` 在 **7/8** 组配置中测试精度追平或超过作者版 `FULD(a=1.75)`，而去掉 `/2` 后的精确论文版 `FULD(paper)` 在 **7/8** 组中低于普通 `SGDm`。
2. **三层全栈 NVIDIA GPU 加速（摆脱 32 MB CPU 查表瓶颈）**
   - **算法层（零查表、无极点有理逼近）**：用严格无实极点（分母 $q_k \ge 0 \Rightarrow Q(v^2) \ge 1$）的 $(3,4)$ 阶有理函数 + $|v|=60$ 处精确 $C^0$ 连续重尾解析拼接替代原作者 2,000,001 点的 32 MB CPU `np.digitize` 二分查表：
     $$\nabla G_\alpha(v) \approx \begin{cases} \dfrac{v(p_0 + p_1 v^2 + p_2 v^4 + p_3 v^6)}{1 + q_0 v^2 + q_1 v^4 + q_2 v^6 + q_3 v^8}, & |v| \le 60 \\[8pt] \dfrac{c_{\text{tail}}}{v}, & |v| > 60 \end{cases}$$
   - **内核与显存层（Flat-Buffer + `float4` 融合内核 + 融合清梯度）**：将全模型权重/梯度/动量打包进 16B 对齐的连续大缓冲实现反传零拷贝；CUDA C++ (`load_inline`) 与 Triton 双后端均在单次 kernel 启动内完成动量更新、Horner FMA 有理求值、权重更新与融合梯度清零。在 100.7M 参数规模下跑出 **242.4 GB/s** 有效带宽（计算延迟被显存带宽完全掩盖，比 PyTorch 原生 `SGD(fused=True)` 快 **6%**）。
   - **执行图与时间步融合层**：
     - **MNIST 训练**：依托静态 flat 地址构建 `CUDAGraphFULDRunner`（10 步展开捕获），消除小模型 ~80% 的 Python/CPU 发射气泡，10,000 步端到端从 `14.89 s` 降至 **`2.89 s`（`5.15×`）**，权重与 eager 逐位一致（`Δw = 0.00e+00`）。
     - **1D 四次势采样**：单 CUDA 线程独占一条链，把 SplitMix64 + PCG32 + Chambers-Mallows-Stuck 稳定分布采样与 2,000 步迭代全部锁在片上寄存器中执行（零中间显存读写），峰值达 **26.35B steps/s**。
3. **三轮严格代码审查与 Google Colab Tesla T4 实机验收**
   - 完成 3 轮深度对抗审查与修复：覆盖跨参数交换梯度、转置视图、DLPack 字节重叠保护、ACID 原子 `load_state_dict()`（含 pre/post-hook 回滚、NaN/Inf 动量拦截）、C++ 字节区间重叠校验、双有限 FMA 顺序、峰宽自适应 `scipy.integrate.quad` 精确参考分布（$\beta \in [10^{-6}, 10^6]$ 误差 $< 10^{-13}$）、显式设备/独立捕获流与 `sm_80+` 原生 BF16 门槛。
   - 在 Google Colab **NVIDIA Tesla T4**（PyTorch `2.14.1+cu130`, CUDA `13.0`, Triton `3.8.0`）上完整跑通全部测试与基准，原始实机输出保存在 [Colab 笔记本](https://colab.research.google.com/drive/1qh3q6O9UMzn-zb-Reqy_MH0oMW8UNrRa) 与 [docs/colab_t4_results.md](docs/colab_t4_results.md)。

---

## Tesla T4 实机核心基准结果

### 1. 实机单元测试（`pytest -v tests/test_cuda_suite.py`）
- **4/4 PASSED**：`test_cpu_contracts`、`test_exact_quad_high_and_low_beta`、`test_cuda_cpp_live`（含 `float4`、`n=17` 标量回退、重叠切片拒绝、双有限 FMA、`Inf` `int64` 计数、`CUDAGraph` 对照）、`test_triton_live`（含 `TRACK_NF=True` 与 Triton `CUDAGraph` 对照）。
- 跨后端数值一致性（$\alpha \in \{1.0, 1.75, 2.0\} \times \{\text{author}, \text{paper}\}$）：`max|CUDA - CPU| <= 2.38e-7`，`max|Triton - CPU| <= 2.38e-7`。

### 2. Exp 1 — 论文 §4.1 1D 四次势采样（200k 链 × 2k 步 = 4 亿步）

| $\alpha$ | 同规模 NumPy (4k×2k) | 同规模 CUDA (4k×2k) | 同规模加速 | 全规模 CUDA (4 亿步) | 峰值吞吐 | FULD L1 / fail% | 同噪声 UD L1 / fail% |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.0` | 409.2 ms | **2.29 ms** | **178.7×** | **21.40 ms** | **18.69B steps/s** | `0.0311` / `0.00%` | `0.7803` / `0.92%` |
| `1.9` | 621.9 ms | **5.26 ms** | **118.3×** | **66.63 ms** | **6.00B steps/s** | `0.0172` / `0.00%` | `0.0521` / `0.00%` |
| `2.0` | 248.0 ms | **1.13 ms** | **219.4×** | **15.18 ms** | **26.35B steps/s** | `0.0166` / `0.00%` | `0.0154` / `0.00%` |

### 3. Exp 2 — 论文 §4.2 MNIST 训练与纯优化器带宽

#### Part A：严格控制变量 100 步归因（相同初始化、动量与批次）
| 方案 | 100 步耗时 | 相对作者加速 | 权重 RMS 差 |
|---|---:|---:|---:|
| 1. 作者 `SGD_fm`（CPU `np.digitize`） | 4,940.9 ms | 1.0× | LUT 基准 |
| 2. 直接索引 LUT（CPU） | 1,032.5 ms | 4.8× | `0.00e+00` |
| 3. PyTorch CPU 有理函数（FP32） | 895.5 ms | 5.5× | rational 基准 |
| 4. `FastFULDPyTorch`（CUDA 未融合） | 633.36 ms | 7.8× | `9.00e-05` |
| 5. `FastFULDCUDA`（Triton eager） | 147.62 ms | 33.5× | `9.00e-05` |
| 6. `FastFULDCUDA`（CUDA `float4` eager） | 150.26 ms | 32.9× | `9.00e-05` |
| **7. `FastFULDCUDA` + CUDA Graph（FP32）** | **56.29 ms** | **87.8×** | `9.00e-05` |

#### Part B：纯优化器单步微基准（对比 PyTorch 原生 `SGD(fused=True)`）
| 参数规模 | `SGD(fused=True)` | `FastFULDCUDA` CUDA (`a=1.75`) | `FastFULDCUDA` Triton (`a=1.75`) | 相对 `SGD(fused)` |
|---|---:|---:|---:|---:|
| 335K（MNIST MLP） | 0.083 ms (80.8 GB/s) | 0.092 ms (73.1 GB/s) | 0.097 ms (69.3 GB/s) | `0.90×` (`a=2.0`: **1.22×**) |
| 10.0M（10 张量） | 0.856 ms (232.7 GB/s) | **0.822 ms (242.3 GB/s)** | 0.829 ms (240.4 GB/s) | **1.04×** |
| 100.7M（16 张量） | 8.764 ms (229.7 GB/s) | **8.304 ms (242.4 GB/s)** | 8.329 ms (241.7 GB/s) | **1.06×** |

#### Part C：10,000 步完整 MNIST 端到端训练
- `PyTorch SGD(fused=True)` eager：`15.30 s`（`1.53 ms/step`）| 测试精度 `97.50%`
- `PyTorch SGD(fused=True)` + CUDA Graph：`3.03 s`（`0.30 ms/step`）| 测试精度 `97.51%`
- `FastFULDCUDA` eager：`14.89 s`（`1.49 ms/step`）| 测试精度 `98.10%`
- **`FastFULDCUDA` + CUDA Graph（FP32）**：**`2.89 s`**（`0.29 ms/step`，**`5.15×`** vs eager，**`1.05×`** vs Graph SGD，较作者 CPU 版约 **~170×**，`Δw = 0.00e+00`）| 测试精度 **`98.10%`**。

> 完整 56 组 Part D 结果与详细硬件边界说明见 [docs/colab_t4_results.md](docs/colab_t4_results.md)；单卡 T4 之外尚待对应硬件实测的路径为多卡（`cuda:0` 驱动 `cuda:1` 非默认流）与 Ampere+ (`sm_80+`) 原生 BF16 Tensor Core。

---

## 目录结构

```text
fuld_repro/
├── fuld_cuda/                       # 核心包（纯 CUDA / Triton，无外部依赖黑魔法）
│   ├── __init__.py                  # 公开 API 导出
│   ├── rational.py                  # 无极点 (3,4) 阶有理逼近与纯 PyTorch 基线
│   └── optimizer.py                 # CUDA C++17 float4 / Triton 内核与 FastFULDCUDA
├── experiments/
│   ├── exp1_quartic_sampler.py      # §4.1 1D 四次势 CUDA 采样器 + 精确 quad 指标 + CPU 对照
│   └── exp2_mnist_bench.py          # §4.2 CUDAGraphFULDRunner + Part A–D 完整基准
├── tests/
│   └── test_cuda_suite.py           # CPU 契约 + 高低 β 积分 + CUDA C++ / Triton 实机测试
├── third_party/fuld/                # 未修改的原作者参考实现（SGD_fm.py、MATLAB 脚本，GPL-3.0）
├── notebooks/
│   └── FULD_NVIDIA_CUDA_Colab.ipynb # 自包含 Google Colab 一键运行笔记本
└── docs/
    ├── colab_t4_results.md          # Tesla T4 实机验证与基准完整数据
    ├── codex_review_r3.md           # Round 3 代码审签报告
    └── codex_idea_review.md         # 延伸研究方向（重尾动力学 & 小 batch 文本）文献与方法审评
```

---

## 快速开始

### 环境要求
- Python 3.10+，PyTorch 2.11+（支持 CUDA 12.x / 13.x），`numpy`，`scipy`，`torchvision`，`pytest`，`ninja`（用于 `torch.utils.cpp_extension.load_inline` 编译），可选 `triton`。

### 运行测试与基准（NVIDIA GPU 主机）

```bash
# 1. 运行完整单元测试（无 GPU 时自动跳过实机 CUDA/Triton 用例）
pytest -v tests/test_cuda_suite.py

# 2. 运行 §4.1 1D 采样实验（200k 链 x 2k 步 = 4 亿步）
python3 experiments/exp1_quartic_sampler.py

# 3. 运行 §4.2 MNIST 基准（MNIST 数据集将自动下载到 data/）
python3 experiments/exp2_mnist_bench.py
```

> 如需在 Part A 中一并对比原作者 `SGD_fm` 的 32 MB 查表基线，可在运行前生成 `precomputed_grads/1.7500.mat`（使用 FFT，约 0.7 秒生成，最大误差 `< 2e-7`；也可以直接使用 [notebooks/FULD_NVIDIA_CUDA_Colab.ipynb](notebooks/FULD_NVIDIA_CUDA_Colab.ipynb) 在 Google Colab 免费 T4 GPU 上一键运行全部实验）。

### 作为 PyTorch 优化器直接调用

```python
import torch
from fuld_cuda import FastFULDCUDA

model = ...  # 任意 float32 CUDA 模型
opt = FastFULDCUDA(
    model.parameters(),
    alp=1.75,
    lr=0.1,
    gam=0.1,
    mode="author",        # "author" 或 "paper"
    fuse_zero_grad=True,  # 单次内核融合清零梯度
    backend="auto",       # "auto" (优先 CUDA C++ float4) / "cuda" / "triton" / "cpu_ref"
)
opt.zero_grad(set_to_none=False)  # 绑定静态 flat_g 视图后进入零拷贝快路径

for x, y in loader:
    loss = criterion(model(x), y)
    loss.backward()
    opt.step()            # 1 次内核发射完成更新 + 清梯度，可直接纳入 torch.cuda.CUDAGraph
```

---

## 致谢与许可说明
- 原论文参考代码位于 [third_party/fuld/](third_party/fuld/)，取自 [umutsimsekli/fuld](https://github.com/umutsimsekli/fuld) 并保留其原有 `GPL-3.0` 许可证（仅作基准对照，未作修改）。
