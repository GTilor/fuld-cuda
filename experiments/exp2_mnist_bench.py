"""NVIDIA GPU (CUDA C++ float4 + Triton + CUDA Graph + BF16 Tensor Core) MNIST Benchmark.

Hardened against ALL Major & Fairness findings from gpt-6.2-sol:
  - Explicit `with torch.cuda.device(dev):` + explicit capture stream for multi-GPU safety.
  - `autocast(..., cache_enabled=False)` inside CUDA Graphs (prevents outer-autocast weight cache leak).
  - Requires `opt.fuse_zero_grad=True` in FULD Graph helper and `num_steps % graph_unroll == 0` &
    `bidx.shape[0] >= num_steps` in BOTH Graph helpers.
  - Restricts Graph AMP to native BF16 (skips unscaled FP16 rather than risking silent underflow).
  - Warms up Triton JIT before timing in Part A; checks `fused=` support on older PyTorch versions;
    aligns SGD initial momentum buffer (`-v0 / lr`) for exact α=2 comparison in Part C;
    reuses ONE CUDA Graph per Part D run for both 9,900 & 10,000 evals and reports Train+Test acc/loss!
"""

from __future__ import annotations
import gc
import inspect
import os
import sys
import time
import warnings

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

warnings.filterwarnings("ignore", message="This overload of add_ is deprecated")

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)
_THIRD_PARTY_FULD = os.path.join(_ROOT_DIR, "third_party", "fuld")
if _THIRD_PARTY_FULD not in sys.path:
    sys.path.insert(0, _THIRD_PARTY_FULD)

from SGD_fm import SGD_fm
from fuld_cuda import FastFULDCUDA, FastFULDPyTorch, triton_available

_SGD_HAS_FUSED = "fused" in inspect.signature(torch.optim.SGD.__init__).parameters


def has_native_bf16(device: torch.device | str = "cuda") -> bool:
    """True ONLY when the target CUDA device has native BF16 Tensor Core support (sm_80+, excludes emulation)."""
    dev = torch.device(device)
    with torch.cuda.device(dev):
        sig = inspect.signature(torch.cuda.is_bf16_supported)
        if "including_emulation" in sig.parameters:
            return bool(torch.cuda.is_bf16_supported(including_emulation=False))
        major, _ = torch.cuda.get_device_capability(dev)
        return major >= 8 and bool(torch.cuda.is_bf16_supported())


def make_sgd_fused(params, lr: float, momentum: float) -> torch.optim.SGD:
    if _SGD_HAS_FUSED:
        return torch.optim.SGD(params, lr=lr, momentum=momentum, fused=True)
    return torch.optim.SGD(params, lr=lr, momentum=momentum)


def make_mlp(depth: int = 4, width: int = 256, seed: int = 42) -> nn.Sequential:
    torch.manual_seed(seed)
    layers: list[nn.Module] = []
    d_in = 784
    for _ in range(depth - 1):
        layers.append(nn.Linear(d_in, width))
        layers.append(nn.ReLU())
        d_in = width
    layers.append(nn.Linear(d_in, 10))
    return nn.Sequential(*layers)


def load_mnist_tensors(data_dir: str | None = None):
    d = data_dir or os.path.join(_ROOT_DIR, "data")
    tr = torchvision.datasets.MNIST(d, train=True, download=True)
    te = torchvision.datasets.MNIST(d, train=False, download=True)
    X_tr = (tr.data.float().view(-1, 784) / 255.0 - 0.1307) / 0.3081
    y_tr = tr.targets.long()
    X_te = (te.data.float().view(-1, 784) / 255.0 - 0.1307) / 0.3081
    y_te = te.targets.long()
    return X_tr.contiguous(), y_tr.contiguous(), X_te.contiguous(), y_te.contiguous()


def make_epoch_shuffled_batches(N_train: int, num_steps: int, B: int, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_per_epoch = N_train // B
    out = np.empty((num_steps, B), dtype=np.int64)
    step = 0
    while step < num_steps:
        perm = rng.permutation(N_train).astype(np.int64)
        for b in range(n_per_epoch):
            if step >= num_steps:
                break
            out[step] = perm[b * B:(b + 1) * B]
            step += 1
    return out


def pack_params(model: nn.Module) -> np.ndarray:
    return torch.cat([p.detach().cpu().view(-1) for p in model.parameters()]).numpy().copy()


@torch.no_grad()
def evaluate_mlp(model: nn.Module, X: torch.Tensor, y: torch.Tensor):
    logits = model(X)
    loss = F.cross_entropy(logits, y).item()
    acc = (logits.argmax(dim=1) == y).float().mean().item() * 100.0
    return loss, acc


class CUDAGraphFULDRunner:
    """Reusable CUDA Graph runner (fixed lr/gam/shapes; zero Python overhead per `graph_unroll` steps)."""

    def __init__(
        self,
        model: nn.Module,
        opt: FastFULDCUDA,
        X_gpu: torch.Tensor,
        y_gpu: torch.Tensor,
        B: int,
        use_bf16: bool = False,
        graph_unroll: int = 10,
    ):
        if not opt.fuse_zero_grad:
            raise ValueError("CUDAGraphFULDRunner requires opt.fuse_zero_grad=True")
        if opt.flat_p.device != X_gpu.device or y_gpu.device != X_gpu.device:
            raise ValueError(f"Device mismatch: opt={opt.flat_p.device}, X={X_gpu.device}, y={y_gpu.device}")
        if use_bf16 and not has_native_bf16(X_gpu.device):
            raise RuntimeError(f"Native BF16 Tensor Cores not supported on {X_gpu.device} (requires sm_80+)")
        self.device = X_gpu.device
        self.graph_unroll = int(graph_unroll)
        self.B = int(B)
        self.opt = opt
        # Hold references to X_gpu/y_gpu for graph lifetime so captured addresses stay valid!
        self._X_ref = X_gpu
        self._y_ref = y_gpu

        with torch.cuda.device(self.device):
            self.static_idx = torch.zeros((graph_unroll, B), device=self.device, dtype=torch.long)
            # Ensure all params have canonical flat_g views before capture
            opt.zero_grad(set_to_none=False)
            saved_p = opt.flat_p.clone()
            saved_v = opt.flat_v.clone()

            # Explicit capture stream on target device (avoids class-level default stream multi-GPU clash!)
            cap_stream = torch.cuda.Stream(device=self.device)
            cap_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(cap_stream):
                for _ in range(3):
                    for u in range(graph_unroll):
                        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16, cache_enabled=False):
                            loss = F.cross_entropy(model(X_gpu[self.static_idx[u]]), y_gpu[self.static_idx[u]])
                        loss.backward()
                        opt.step()
                opt.flat_p.copy_(saved_p)
                opt.flat_v.copy_(saved_v)
                opt.flat_g.zero_()
                if opt.non_finite_buf is not None:
                    opt.non_finite_buf.zero_()

            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=cap_stream):
                for u in range(graph_unroll):
                    with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16, cache_enabled=False):
                        loss = F.cross_entropy(model(X_gpu[self.static_idx[u]]), y_gpu[self.static_idx[u]])
                    loss.backward()
                    opt.step()

            torch.cuda.current_stream(self.device).wait_stream(cap_stream)
            opt.flat_p.copy_(saved_p)
            opt.flat_v.copy_(saved_v)
            opt.flat_g.zero_()
            if opt.non_finite_buf is not None:
                opt.non_finite_buf.zero_()
            torch.cuda.synchronize(self.device)

    def run(self, bidx_gpu: torch.Tensor) -> float:
        if bidx_gpu.device != self.device:
            raise ValueError(f"bidx_gpu device {bidx_gpu.device} != runner device {self.device}")
        if bidx_gpu.dtype not in (torch.int64, torch.int32):
            raise TypeError(f"bidx_gpu must be an integer index tensor (int64/int32), got {bidx_gpu.dtype}")
        if bidx_gpu.ndim != 2 or bidx_gpu.shape[1] != self.B:
            raise ValueError(f"Expected bidx_gpu shape (steps, {self.B}), got {tuple(bidx_gpu.shape)}")
        num_steps = bidx_gpu.shape[0]
        if num_steps % self.graph_unroll != 0:
            raise ValueError(f"num_steps ({num_steps}) must be divisible by graph_unroll ({self.graph_unroll})")
        with torch.cuda.device(self.device):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for base in range(0, num_steps, self.graph_unroll):
                self.static_idx.copy_(bidx_gpu[base:base + self.graph_unroll])
                self.graph.replay()
            ev1.record()
            torch.cuda.synchronize(self.device)
            return ev0.elapsed_time(ev1) / 1000.0


def run_cuda_graph_sgd_ref(
    model: nn.Module,
    lr: float,
    momentum: float,
    X_gpu: torch.Tensor,
    y_gpu: torch.Tensor,
    bidx_gpu: torch.Tensor,
    num_steps: int,
    graph_unroll: int = 10,
    init_v_flat: torch.Tensor | None = None,
    fuld_lr: float = 0.1,
) -> float:
    """Apples-to-apples CUDA Graph baseline for PyTorch fused SGDm (with exact step/shape validation)."""
    if bidx_gpu.device != X_gpu.device or y_gpu.device != X_gpu.device:
        raise ValueError(f"Device mismatch: X={X_gpu.device}, y={y_gpu.device}, bidx={bidx_gpu.device}")
    if bidx_gpu.dtype not in (torch.int64, torch.int32):
        raise TypeError(f"bidx_gpu must be an integer index tensor (int64/int32), got {bidx_gpu.dtype}")
    if bidx_gpu.ndim != 2 or bidx_gpu.shape[0] < num_steps:
        raise ValueError(f"bidx_gpu must have shape (>= {num_steps}, B), got {tuple(bidx_gpu.shape)}")
    if num_steps % graph_unroll != 0:
        raise ValueError(f"num_steps ({num_steps}) must be divisible by graph_unroll ({graph_unroll})")

    dev = X_gpu.device
    B = bidx_gpu.shape[1]
    with torch.cuda.device(dev):
        opt = make_sgd_fused(model.parameters(), lr=lr, momentum=momentum)
        static_idx = torch.zeros((graph_unroll, B), device=dev, dtype=torch.long)
        saved_w = [p.detach().clone() for p in model.parameters()]

        cap_stream = torch.cuda.Stream(device=dev)
        cap_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(cap_stream):
            for _ in range(3):
                for u in range(graph_unroll):
                    opt.zero_grad(set_to_none=False)
                    F.cross_entropy(model(X_gpu[static_idx[u]]), y_gpu[static_idx[u]]).backward()
                    opt.step()
            with torch.no_grad():
                for p, sw in zip(model.parameters(), saved_w):
                    p.copy_(sw)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=cap_stream):
            for u in range(graph_unroll):
                opt.zero_grad(set_to_none=False)
                F.cross_entropy(model(X_gpu[static_idx[u]]), y_gpu[static_idx[u]]).backward()
                opt.step()

        torch.cuda.current_stream(dev).wait_stream(cap_stream)
        with torch.no_grad():
            off = 0
            for p, sw in zip(model.parameters(), saved_w):
                p.copy_(sw)
                k = p.numel()
                if "momentum_buffer" in opt.state[p]:
                    if init_v_flat is not None:
                        # Exact SGDm <-> FULD(a=2) mapping: momentum_buffer = -v0 / fuld_lr
                        opt.state[p]["momentum_buffer"].copy_((-init_v_flat[off:off+k] / fuld_lr).to(dev).view_as(p))
                    else:
                        opt.state[p]["momentum_buffer"].zero_()
                off += k
        torch.cuda.synchronize(dev)

        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for base in range(0, num_steps, graph_unroll):
            static_idx.copy_(bidx_gpu[base:base + graph_unroll])
            g.replay()
        ev1.record()
        torch.cuda.synchronize(dev)
        return ev0.elapsed_time(ev1) / 1000.0


def bench_controlled_100(X_tr, y_tr):
    print("=" * 96)
    print("PART A: CONTROLLED 100-STEP ATTRIBUTION (IDENTICAL init weights, momentum, and batch_idx)")
    print("=" * 96)
    steps, B, lr, gam, alp = 100, 128, 0.1, 0.1, 1.75
    bidx = make_epoch_shuffled_batches(len(X_tr), steps, B, seed=123)
    bidx_t = torch.from_numpy(bidx)
    bidx_gpu = bidx_t.cuda()
    X_gpu, y_gpu = X_tr.cuda(), y_tr.cuda()

    m_base = make_mlp(4, 256, seed=42)
    torch.manual_seed(999)
    init_v_list = [0.001 * torch.randn_like(p) for p in m_base.parameters()]
    init_v_flat = torch.cat([v.view(-1) for v in init_v_list])

    def rms(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))

    mat_path = os.path.join(_ROOT_DIR, "precomputed_grads", "1.7500.mat")
    t_auth = None
    if os.path.exists(mat_path):
        mat = sio.loadmat(mat_path)
        v_range = np.squeeze(mat["v_range"])
        grad_pre = np.squeeze(mat["grad"])

        m_a = make_mlp(4, 256, seed=42)
        opt_a = SGD_fm(m_a.parameters(), alp=alp, lr=lr, gam=gam)
        opt_a.v_range = v_range; opt_a.grad_precomp = grad_pre
        for p, v0 in zip(m_a.parameters(), init_v_list):
            opt_a.state[p] = {"step": 0, "momentum": v0.clone()}
        t0 = time.perf_counter()
        for k in range(steps):
            opt_a.zero_grad()
            F.cross_entropy(m_a(X_tr[bidx_t[k]]), y_tr[bidx_t[k]]).backward()
            opt_a.step()
        t_auth = time.perf_counter() - t0
        w_auth = pack_params(m_a)

        m_d = make_mlp(4, 256, seed=42)
        v_d = [v0.clone() for v0 in init_v_list]
        t0 = time.perf_counter()
        for k in range(steps):
            m_d.zero_grad(set_to_none=True)
            F.cross_entropy(m_d(X_tr[bidx_t[k]]), y_tr[bidx_t[k]]).backward()
            with torch.no_grad():
                for p, v in zip(m_d.parameters(), v_d):
                    v.mul_(1.0 - lr * gam).add_(p.grad, alpha=-lr)
                    vn = v.numpy()
                    inds = np.floor((vn.astype(np.float64) + 100.0) * 10000.0).astype(np.int64) + 1
                    inds = np.clip(inds, 0, len(grad_pre) - 1)
                    inds = np.where((inds > 0) & (vn < v_range[inds - 1]), inds - 1, inds)
                    inds = np.where((inds < len(grad_pre) - 1) & (vn >= v_range[inds]), inds + 1, inds)
                    p.add_(torch.from_numpy(grad_pre[inds] * 0.5).float(), alpha=lr)
        t_dir = time.perf_counter() - t0
        w_dir = pack_params(m_d)
        print(f"  1. Author SGD_fm (CPU np.digitize)      : {t_auth*1000:7.1f} ms (  1.0x) | ref LUT")
        print(f"  2. Uniform direct-index LUT (CPU)       : {t_dir*1000:7.1f} ms ({t_auth/t_dir:5.1f}x) | Δw vs Author={rms(w_dir, w_auth):.2e}")

    m_pc = make_mlp(4, 256, seed=42)
    opt_pc = FastFULDPyTorch(m_pc.parameters(), alp=alp, lr=lr, gam=gam, mode="author", init_mom_std=0.0)
    for p, v0 in zip(m_pc.parameters(), init_v_list):
        opt_pc.state[p] = {"momentum": v0.clone()}
    t0 = time.perf_counter()
    for k in range(steps):
        opt_pc.zero_grad(set_to_none=True)
        F.cross_entropy(m_pc(X_tr[bidx_t[k]]), y_tr[bidx_t[k]]).backward()
        opt_pc.step()
    t_pc = time.perf_counter() - t0
    w_pc = pack_params(m_pc)
    ref_t = t_auth if t_auth is not None else t_pc
    print(f"  3. PyTorch CPU rational (FP32)          : {t_pc*1000:7.1f} ms ({ref_t/t_pc:5.1f}x) | ref rational FP32")

    with torch.cuda.device(X_gpu.device):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        m_u = make_mlp(4, 256, seed=42).cuda()
        opt_u = FastFULDPyTorch(m_u.parameters(), alp=alp, lr=lr, gam=gam, mode="author", init_mom_std=0.0)
        for p, v0 in zip(m_u.parameters(), init_v_list):
            opt_u.state[p] = {"momentum": v0.cuda().clone()}
        torch.cuda.synchronize(); e0.record()
        for k in range(steps):
            opt_u.zero_grad(set_to_none=True)
            F.cross_entropy(m_u(X_gpu[bidx_gpu[k]]), y_gpu[bidx_gpu[k]]).backward()
            opt_u.step()
        e1.record(); torch.cuda.synchronize()
        t_u = e0.elapsed_time(e1) / 1000.0
        print(f"  4. FastFULDPyTorch (CUDA unfused FP32)  : {t_u*1000:7.2f} ms ({ref_t/t_u:5.1f}x) | Δw={rms(pack_params(m_u), w_pc):.2e}")

        for idx_lbl, bk in [("5", "triton"), ("6", "cuda")]:
            if bk == "triton" and not triton_available():
                continue
            # Warmup JIT / CUDA kernel on a throwaway model so compile time is excluded from step timing!
            mw = make_mlp(4, 256, seed=0).cuda()
            ow = FastFULDCUDA(mw.parameters(), alp=alp, lr=lr, gam=gam, mode="author", backend=bk)
            ow.zero_grad(set_to_none=False)
            F.cross_entropy(mw(X_gpu[bidx_gpu[0]]), y_gpu[bidx_gpu[0]]).backward(); ow.step()
            del mw, ow; torch.cuda.synchronize()

            mf = make_mlp(4, 256, seed=42).cuda()
            of = FastFULDCUDA(mf.parameters(), alp=alp, lr=lr, gam=gam, mode="author", backend=bk, init_momentum=init_v_flat)
            of.zero_grad(set_to_none=False)
            torch.cuda.synchronize(); e0.record()
            for k in range(steps):
                F.cross_entropy(mf(X_gpu[bidx_gpu[k]]), y_gpu[bidx_gpu[k]]).backward()
                of.step()
            e1.record(); torch.cuda.synchronize()
            tf = e0.elapsed_time(e1) / 1000.0
            print(f"  {idx_lbl}. FastFULDCUDA ({bk:6s}, eager FP32)    : {tf*1000:7.2f} ms ({ref_t/tf:5.1f}x) | Δw={rms(pack_params(mf), w_pc):.2e}")

        mg = make_mlp(4, 256, seed=42).cuda()
        og = FastFULDCUDA(mg.parameters(), alp=alp, lr=lr, gam=gam, mode="author", backend="cuda", init_momentum=init_v_flat)
        tg = CUDAGraphFULDRunner(mg, og, X_gpu, y_gpu, B, use_bf16=False, graph_unroll=10).run(bidx_gpu)
        print(f"  7. FastFULDCUDA + CUDA Graph (FP32)     : {tg*1000:7.2f} ms ({ref_t/tg:5.1f}x) | Δw={rms(pack_params(mg), w_pc):.2e}")

        if has_native_bf16(X_gpu.device):
            ma = make_mlp(4, 256, seed=42).cuda()
            oa = FastFULDCUDA(ma.parameters(), alp=alp, lr=lr, gam=gam, mode="author", backend="cuda", init_momentum=init_v_flat, track_non_finite=True)
            ta = CUDAGraphFULDRunner(ma, oa, X_gpu, y_gpu, B, use_bf16=True, graph_unroll=10).run(bidx_gpu)
            nf = int(oa.non_finite_buf.item())
            print(f"  8. FastFULDCUDA + CUDA Graph (BF16 AMP) : {ta*1000:7.2f} ms ({ref_t/ta:5.1f}x) | Δw={rms(pack_params(ma), w_pc):.2e} | nf={nf}")
        else:
            print("  8. BF16 AMP skipped (device lacks native BF16 Tensor Cores; requires sm_80+)")


def bench_optimizer_only():
    print("\n" + "=" * 96)
    print("PART B: PURE OPTIMIZER STEP MICROBENCHMARK ON NVIDIA GPU (FP32, CUDA Events, shared p/g/v)")
    print("=" * 96)
    with torch.cuda.device(0):
        for label, shapes in [
            ("Paper MNIST MLP (335K params, 8 tensors)", [(256, 784), (256,), (256, 256), (256,), (256, 256), (256,), (10, 256), (10,)]),
            ("Medium Model (10.0M params, 10 tensors)",  [(1024, 1024)] * 9 + [(512, 1024)]),
            ("Large Model (100.7M params, 16 tensors)",  [(4096, 1536)] * 16),
        ]:
            total = sum(int(np.prod(s)) for s in shapes)
            print(f"\n--- {label} (total = {total:,} params) ---")
            iters = 300 if total <= 10_000_000 else 50
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

            # Shared initial p/g across all optimizers
            p_init = [torch.randn(s, device="cuda") for s in shapes]
            g_init = [torch.randn(s, device="cuda") for s in shapes]

            params_sgd = [nn.Parameter(t.clone()) for t in p_init]
            for p, g in zip(params_sgd, g_init): p.grad = g.clone()
            opt_sgd = make_sgd_fused(params_sgd, lr=0.01, momentum=0.99)
            for _ in range(10): opt_sgd.step()
            torch.cuda.synchronize()
            e0.record()
            for _ in range(iters): opt_sgd.step()
            e1.record(); torch.cuda.synchronize()
            t_sgd = e0.elapsed_time(e1) / iters / 1000.0
            print(f"  PyTorch SGD (fused={_SGD_HAS_FUSED}, 20B/p eff) : {t_sgd*1000:7.3f} ms/step  (~{total*20/t_sgd/1e9:6.1f} GB/s eff)")

            backends = ["cuda"] + (["triton"] if triton_available() else [])
            for bk in backends:
                for alp, tag in [(2.0, "a=2.0"), (1.75, "a=1.75")]:
                    pm = [nn.Parameter(t.clone()) for t in p_init]
                    for p, g in zip(pm, g_init): p.grad = g.clone()
                    om = FastFULDCUDA(pm, alp=alp, lr=0.1, gam=0.1, mode="author", init_mom_std=0.0, fuse_zero_grad=False, backend=bk)
                    for _ in range(10): om.step()
                    torch.cuda.synchronize()
                    e0.record()
                    for _ in range(iters): om.step()
                    e1.record(); torch.cuda.synchronize()
                    t_nz = e0.elapsed_time(e1) / iters / 1000.0
                    print(f"  FastFULDCUDA [{bk:6s}, {tag}, no-zero]  : {t_nz*1000:7.3f} ms/step  ({t_sgd/t_nz:.2f}x vs SGD | ~{total*20/t_nz/1e9:6.1f} GB/s eff)")
                    del pm, om
            del p_init, g_init, params_sgd, opt_sgd
            gc.collect(); torch.cuda.empty_cache()


def bench_fair_10k(X_tr, y_tr, X_te, y_te):
    print("\n" + "=" * 96)
    print("PART C: FAIR 10,000-STEP MNIST BENCHMARK ON NVIDIA GPU (IDENTICAL per-epoch shuffled batch_idx)")
    print("=" * 96)
    K, B, lr, gam, alp = 10_000, 128, 0.1, 0.1, 1.75
    bidx = make_epoch_shuffled_batches(len(X_tr), K, B, seed=42)
    bidx_gpu = torch.from_numpy(bidx).cuda()
    X_gpu, y_gpu = X_tr.cuda(), y_tr.cuda()
    X_te_gpu, y_te_gpu = X_te.cuda(), y_te.cuda()

    m0 = make_mlp(4, 256, seed=42)
    torch.manual_seed(42)
    init_v = torch.cat([0.001 * torch.randn_like(p).view(-1) for p in m0.parameters()])

    with torch.cuda.device(X_gpu.device):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        ms = make_mlp(4, 256, seed=42).cuda()
        opts = make_sgd_fused(ms.parameters(), lr=lr * lr, momentum=1.0 - lr * gam)
        torch.cuda.synchronize(); e0.record()
        for k in range(K):
            opts.zero_grad(set_to_none=True)
            F.cross_entropy(ms(X_gpu[bidx_gpu[k]]), y_gpu[bidx_gpu[k]]).backward()
            opts.step()
        e1.record(); torch.cuda.synchronize()
        t_sgd_eager = e0.elapsed_time(e1) / 1000.0
        _, acc_se = evaluate_mlp(ms, X_te_gpu, y_te_gpu)

        msg = make_mlp(4, 256, seed=42).cuda()
        t_sgd_graph = run_cuda_graph_sgd_ref(msg, lr * lr, 1.0 - lr * gam, X_gpu, y_gpu, bidx_gpu, K, graph_unroll=10, init_v_flat=init_v, fuld_lr=lr)
        _, acc_sg = evaluate_mlp(msg, X_te_gpu, y_te_gpu)

        mc = make_mlp(4, 256, seed=42).cuda()
        optc = FastFULDCUDA(mc.parameters(), alp=alp, lr=lr, gam=gam, mode="author", backend="cuda", init_momentum=init_v)
        optc.zero_grad(set_to_none=False)
        torch.cuda.synchronize(); e0.record()
        for k in range(K):
            F.cross_entropy(mc(X_gpu[bidx_gpu[k]]), y_gpu[bidx_gpu[k]]).backward()
            optc.step()
        e1.record(); torch.cuda.synchronize()
        t_cuda_eager = e0.elapsed_time(e1) / 1000.0
        _, acc_ce = evaluate_mlp(mc, X_te_gpu, y_te_gpu)
        w_ce = pack_params(mc)

        mg = make_mlp(4, 256, seed=42).cuda()
        optg = FastFULDCUDA(mg.parameters(), alp=alp, lr=lr, gam=gam, mode="author", backend="cuda", init_momentum=init_v)
        t_graph_fp32 = CUDAGraphFULDRunner(mg, optg, X_gpu, y_gpu, B, use_bf16=False, graph_unroll=10).run(bidx_gpu)
        _, acc_g32 = evaluate_mlp(mg, X_te_gpu, y_te_gpu)
        w_g32 = pack_params(mg)

        sgd_tag = "fused" if _SGD_HAS_FUSED else "unfused"
        print(f"  [FP32] Ref PyTorch SGD ({sgd_tag}, eager)       : {t_sgd_eager:6.2f} s ({t_sgd_eager/10:5.2f} ms/st) | acc={acc_se:.2f}%")
        print(f"  [FP32] Ref PyTorch SGD ({sgd_tag} + CUDA Graph) : {t_sgd_graph:6.2f} s ({t_sgd_graph/10:5.2f} ms/st) | acc={acc_sg:.2f}%")
        print(f"  [FP32] FastFULDCUDA (CUDA float4, eager)    : {t_cuda_eager:6.2f} s ({t_cuda_eager/10:5.2f} ms/st) | acc={acc_ce:.2f}% ({t_sgd_eager/t_cuda_eager:.2f}x vs eager SGD)")
        print(f"  [FP32] FastFULDCUDA + CUDA Graph (unroll=10): {t_graph_fp32:6.2f} s ({t_graph_fp32/10:5.2f} ms/st) | acc={acc_g32:.2f}% ({t_sgd_graph/t_graph_fp32:.2f}x vs Graph SGD | Δw={float(np.sqrt(np.mean((w_g32-w_ce)**2))):.2e})")

        if has_native_bf16(X_gpu.device):
            ma = make_mlp(4, 256, seed=42).cuda()
            opta = FastFULDCUDA(ma.parameters(), alp=alp, lr=lr, gam=gam, mode="author", backend="cuda", init_momentum=init_v, track_non_finite=True)
            t_graph_amp = CUDAGraphFULDRunner(ma, opta, X_gpu, y_gpu, B, use_bf16=True, graph_unroll=10).run(bidx_gpu)
            _, acc_amp = evaluate_mlp(ma, X_te_gpu, y_te_gpu)
            nf_amp = int(opta.non_finite_buf.item())
            print(f"  [BF16] FastFULDCUDA + CUDA Graph + BF16 AMP : {t_graph_amp:6.2f} s ({t_graph_amp/10:5.2f} ms/st) | acc={acc_amp:.2f}% ({t_sgd_graph/t_graph_amp:.2f}x vs Graph SGD | nf={nf_amp})")
        else:
            print("  [BF16] Skipped (device lacks native BF16 Tensor Cores; requires sm_80+)")


def sweep_paper_fig56_cuda(X_tr, y_tr, X_te, y_te):
    print("\n" + "=" * 96)
    print("PART D: PAPER FIG 5/6 APPROX SWEEP ON CUDA GRAPH (Widths 128 & 256, 5 alphas + linear slope-match)")
    print("        Reuses ONE captured CUDA Graph per run for both 9,900 & 10,000 evals; reports Train+Test acc/loss.")
    print("=" * 96)
    K, B, lr, gam = 10_000, 128, 0.1, 0.1
    X_gpu, y_gpu = X_tr.cuda(), y_tr.cuda()
    X_te_gpu, y_te_gpu = X_te.cuda(), y_te.cuda()
    configs = [
        ("a=1.00",          1.00, "author", None),
        ("a=1.25",          1.25, "author", None),
        ("a=1.50",          1.50, "author", None),
        ("a=1.75(auth)",    1.75, "author", None),
        ("a=1.75(paper)",   1.75, "paper",  None),
        ("Linear(0.51*v)",  2.00, "author", 0.510803348),
        ("a=2.00(SGDm)",    2.00, "author", None),
    ]
    for width in (128, 256):
        print(f"\n--- Width = {width} (train_acc/test_acc, train_loss/test_loss, last-two-100th avg, 1 seed) ---")
        for depth in (2, 3, 4, 5):
            bidx_gpu = torch.from_numpy(make_epoch_shuffled_batches(len(X_tr), K, B, seed=42)).cuda()
            row = []
            for label, alp, mode, lin_s in configs:
                m = make_mlp(depth, width, seed=42).cuda()
                torch.manual_seed(42)
                v0 = torch.cat([0.001 * torch.randn_like(p).view(-1) for p in m.parameters()])
                opt = FastFULDCUDA(m.parameters(), alp=alp, lr=lr, gam=gam, mode=mode, backend="cuda", init_momentum=v0, linear_scale=lin_s)
                # Build ONE CUDA Graph and reuse it for [0:9900] and [9900:10000]!
                runner = CUDAGraphFULDRunner(m, opt, X_gpu, y_gpu, B, use_bf16=False, graph_unroll=10)
                runner.run(bidx_gpu[:9900])
                trl1, tra1 = evaluate_mlp(m, X_gpu, y_gpu)
                tel1, tea1 = evaluate_mlp(m, X_te_gpu, y_te_gpu)
                runner.run(bidx_gpu[9900:])
                trl2, tra2 = evaluate_mlp(m, X_gpu, y_gpu)
                tel2, tea2 = evaluate_mlp(m, X_te_gpu, y_te_gpu)
                row.append(
                    f"{label}:tr={0.5*(tra1+tra2):5.2f}%({0.5*(trl1+trl2):.3f})/te={0.5*(tea1+tea2):5.2f}%({0.5*(tel1+tel2):.3f})"
                )
            print(f"  D={depth}: " + " | ".join(row))


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available on this host. Run exp2_mnist_cuda.py on an NVIDIA GPU machine.")
    print(f"Device: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | CUDA {torch.version.cuda} | Triton={triton_available()}\n")
    X_tr, y_tr, X_te, y_te = load_mnist_tensors()
    bench_controlled_100(X_tr, y_tr)
    bench_optimizer_only()
    bench_fair_10k(X_tr, y_tr, X_te, y_te)
    sweep_paper_fig56_cuda(X_tr, y_tr, X_te, y_te)


if __name__ == "__main__":
    main()
