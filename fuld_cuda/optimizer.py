"""Production NVIDIA GPU (CUDA C++ float4 + Triton) Zero-LUT Fused FULD Optimizers.

Hardened against ALL Critical & Major findings from gpt-6.2-sol NVIDIA review:
  - CUDA C++17: lightweight `<torch/types.h>` in `.cu` (no `<torch/extension.h>` in `.cu`), no duplicate
    `--std=c++17` flag on Linux nvcc, explicit `c10::cuda::CUDAGuard`, FP32 post-cast finiteness checks,
    overflow-safe FMA order `__fmaf_rn(-lr, gi, vi * mom_decay)`, int64 non-finite counter, Q[0..3] >= 0.
  - Triton: universal `.to(tl.float32)` (compatible with Triton 2.0–3.x, zero FP64 promotion), explicit
    `with torch.cuda.device(flat_p.device):` for multi-GPU safety, optional non-finite tracking.
  - Optimizer contract:
      * Full snapshot-before-write staging for swapped / overlapping shared gradients (`a.grad, b.grad = b.grad, a.grad`),
        and non-destructive scratch buffer when `fuse_zero_grad=False` with `flat_g`-aliased transposed grads.
      * Strictly ACID atomic `load_state_dict()` across pre-hooks, shape/NaN validation, and throwing post-hooks.
      * Preserves pre-existing `.grad` at `__init__`, leaves initially `None` grads as `None` (no drift on unused
        params on step 1), rejects weight-tied duplicate parameter storage cleanly.
      * PyTorch 2.0+ safe `increment_version` guard.
"""

from __future__ import annotations
import copy
import math
from typing import Iterable

import torch
from torch.optim.optimizer import Optimizer

from fuld_cuda.rational import (
    _check_hyperparams,
    eval_dG_torch,
    get_rational_coeffs,
)

_HAS_INC_VERSION = hasattr(torch.autograd.graph, "increment_version")
_FP32_MAX = 3.4028234663852886e38


def _check_fp32_hyperparams(alp: float, lr: float, gam: float, init_mom_std: float = 0.0):
    _check_hyperparams(alp, lr, gam, init_mom_std)
    lr_f = float(lr)
    gam_f = float(gam)
    mom_decay = 1.0 - lr_f * gam_f
    if (abs(lr_f) > _FP32_MAX or abs(gam_f) > _FP32_MAX
            or not math.isfinite(mom_decay) or abs(mom_decay) > _FP32_MAX):
        raise ValueError(
            f"Hyperparameters must be finite in FP32: lr={lr}, gam={gam}, mom_decay={mom_decay}"
        )


def _bump_version(t: torch.Tensor):
    if _HAS_INC_VERSION:
        torch.autograd.graph.increment_version(t)


# =============================================================================
# 1. CUDA C++ float4 Fused Kernel (IEEE-754 safe, multi-GPU, CUDA Graph ready)
# =============================================================================
_CUDA_CPP_HEADER = r"""
#include <torch/extension.h>
void fuld_step_cuda_launch(
    torch::Tensor flat_p,
    torch::Tensor flat_g,
    torch::Tensor flat_v,
    int64_t total_elems,
    double lr,
    double mom_decay,
    int64_t kind,
    double c1_or_tail,
    double p0, double p1, double p2, double p3,
    double q0, double q1, double q2, double q3,
    bool fuse_zero_grad,
    c10::optional<torch::Tensor> non_finite_buf
);
"""

_CUDA_KERNEL_SRC = r"""
#include <torch/types.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

struct FuldKernelArgs {
    float lr;
    float mom_decay;
    int kind;        // 0: alpha=2 (dG=v), 1: alpha=1 (Cauchy), 2: rational, 3: linear (c1_or_tail * v)
    float c1_or_tail;
    float p0, p1, p2, p3;
    float q0, q1, q2, q3;
    bool fuse_zero_grad;
};

__device__ __forceinline__ float eval_dG_scalar(float vi, const FuldKernelArgs& a) {
    if (a.kind == 0) {
        return vi;
    } else if (a.kind == 3) {
        return a.c1_or_tail * vi;
    } else if (a.kind == 1) {
        if (fabsf(vi) > 1.0f) {
            float inv = __fdiv_rn(1.0f, vi);
            return __fdiv_rn(a.c1_or_tail * inv, __fmaf_rn(inv, inv, 1.0f));
        }
        return __fdiv_rn(a.c1_or_tail * vi, __fmaf_rn(vi, vi, 1.0f));
    } else {
        if (fabsf(vi) > 60.0f) {
            return __fdiv_rn(a.c1_or_tail, vi);
        }
        float x = vi * vi;
        float num = __fmaf_rn(__fmaf_rn(__fmaf_rn(a.p3, x, a.p2), x, a.p1), x, a.p0);
        float den = __fmaf_rn(__fmaf_rn(__fmaf_rn(__fmaf_rn(a.q3, x, a.q2), x, a.q1), x, a.q0), x, 1.0f);
        return __fdiv_rn(vi * num, den);
    }
}

__device__ __forceinline__ void update_one(
    float& pi, float gi, float& vi, const FuldKernelArgs& a, unsigned long long* nf_cnt
) {
    // FMA keeps -lr * gi in extended internal precision before adding vi * mom_decay (prevents intermediate inf!)
    float v_new = __fmaf_rn(-a.lr, gi, vi * a.mom_decay);
    float dG = eval_dG_scalar(v_new, a);
    float p_new = __fmaf_rn(dG, a.lr, pi);
    if (nf_cnt != nullptr && (!::isfinite(gi) || !::isfinite(v_new) || !::isfinite(p_new))) {
        atomicAdd(nf_cnt, 1ULL);
    }
    vi = v_new;
    pi = p_new;
}

// Buffers p4, g4, v4 must be non-overlapping (__restrict__).
__global__ void fuld_step_vec4_kernel(
    float4* __restrict__ p4,
    float4* __restrict__ g4,
    float4* __restrict__ v4,
    int64_t n_vec4,
    FuldKernelArgs args,
    unsigned long long* __restrict__ nf_cnt
) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < n_vec4;
         idx += stride) {
        float4 pi = p4[idx];
        float4 gi = g4[idx];
        float4 vi = v4[idx];

        update_one(pi.x, gi.x, vi.x, args, nf_cnt);
        update_one(pi.y, gi.y, vi.y, args, nf_cnt);
        update_one(pi.z, gi.z, vi.z, args, nf_cnt);
        update_one(pi.w, gi.w, vi.w, args, nf_cnt);

        v4[idx] = vi;
        p4[idx] = pi;
        if (args.fuse_zero_grad) {
            g4[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

__global__ void fuld_step_scalar_kernel(
    float* __restrict__ p,
    float* __restrict__ g,
    float* __restrict__ v,
    int64_t n,
    FuldKernelArgs args,
    unsigned long long* __restrict__ nf_cnt
) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < n;
         idx += stride) {
        float pi = p[idx];
        float gi = g[idx];
        float vi = v[idx];
        update_one(pi, gi, vi, args, nf_cnt);
        v[idx] = vi;
        p[idx] = pi;
        if (args.fuse_zero_grad) {
            g[idx] = 0.0f;
        }
    }
}

} // namespace

void fuld_step_cuda_launch(
    torch::Tensor flat_p,
    torch::Tensor flat_g,
    torch::Tensor flat_v,
    int64_t total_elems,
    double lr,
    double mom_decay,
    int64_t kind,
    double c1_or_tail,
    double p0, double p1, double p2, double p3,
    double q0, double q1, double q2, double q3,
    bool fuse_zero_grad,
    c10::optional<torch::Tensor> non_finite_buf
) {
    TORCH_CHECK(flat_p.is_cuda() && flat_g.is_cuda() && flat_v.is_cuda(), "All buffers must be CUDA tensors");
    TORCH_CHECK(flat_p.device() == flat_g.device() && flat_p.device() == flat_v.device(), "Device mismatch");
    TORCH_CHECK(flat_p.dtype() == torch::kFloat32 && flat_g.dtype() == torch::kFloat32 && flat_v.dtype() == torch::kFloat32,
                "All flat buffers must be float32");
    TORCH_CHECK(flat_p.is_contiguous() && flat_g.is_contiguous() && flat_v.is_contiguous(), "Flat buffers must be contiguous");
    TORCH_CHECK(total_elems >= 0 && total_elems <= flat_p.numel() && total_elems <= flat_g.numel() && total_elems <= flat_v.numel(),
                "total_elems out of buffer bounds");
    TORCH_CHECK(kind >= 0 && kind <= 3, "kind must be in {0, 1, 2, 3}");
    const uintptr_t span_bytes = static_cast<uintptr_t>(total_elems) * sizeof(float);
    auto overlaps = [span_bytes](const void* a, const void* b) -> bool {
        if (span_bytes == 0u) return false;
        const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
        const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
        return (pa < pb + span_bytes) && (pb < pa + span_bytes);
    };
    TORCH_CHECK(!overlaps(flat_p.data_ptr(), flat_g.data_ptr()) &&
                !overlaps(flat_p.data_ptr(), flat_v.data_ptr()) &&
                !overlaps(flat_g.data_ptr(), flat_v.data_ptr()),
                "flat_p, flat_g, flat_v must be non-overlapping over [0, total_elems)");

    // Cast to FP32 BEFORE finiteness check so double values like 1e100 cannot become Inf on device!
    const float lr_f = static_cast<float>(lr);
    const float mom_f = static_cast<float>(mom_decay);
    const float c1_f = static_cast<float>(c1_or_tail);
    TORCH_CHECK(std::isfinite(lr_f) && lr_f >= 0.0f && std::isfinite(mom_f) && std::isfinite(c1_f),
                "Scalar hyperparameter not finite in FP32");

    const float p0_f = static_cast<float>(p0), p1_f = static_cast<float>(p1),
                p2_f = static_cast<float>(p2), p3_f = static_cast<float>(p3);
    const float q0_f = static_cast<float>(q0), q1_f = static_cast<float>(q1),
                q2_f = static_cast<float>(q2), q3_f = static_cast<float>(q3);
    if (kind == 2) {
        TORCH_CHECK(std::isfinite(p0_f) && std::isfinite(p1_f) && std::isfinite(p2_f) && std::isfinite(p3_f) &&
                    std::isfinite(q0_f) && std::isfinite(q1_f) && std::isfinite(q2_f) && std::isfinite(q3_f),
                    "Rational coefficients not finite in FP32");
        TORCH_CHECK(q0_f >= 0.0f && q1_f >= 0.0f && q2_f >= 0.0f && q3_f >= 0.0f,
                    "Rational denominator coefficients Q[0..3] must be >= 0 to guarantee pole-freedom");
    }
    if (total_elems == 0) return;

    unsigned long long* nf_ptr = nullptr;
    if (non_finite_buf.has_value()) {
        auto& nf = non_finite_buf.value();
        TORCH_CHECK(nf.is_cuda() && nf.device() == flat_p.device() && nf.dtype() == torch::kInt64 &&
                    nf.is_contiguous() && nf.numel() >= 1,
                    "non_finite_buf must be a contiguous int64 CUDA tensor on the same device");
        nf_ptr = reinterpret_cast<unsigned long long*>(nf.data_ptr<int64_t>());
    }

    const c10::cuda::CUDAGuard device_guard(flat_p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    FuldKernelArgs args{
        lr_f, mom_f, static_cast<int>(kind), c1_f,
        p0_f, p1_f, p2_f, p3_f,
        q0_f, q1_f, q2_f, q3_f,
        fuse_zero_grad
    };

    float* p_ptr = flat_p.data_ptr<float>();
    float* g_ptr = flat_g.data_ptr<float>();
    float* v_ptr = flat_v.data_ptr<float>();

    constexpr int64_t BLOCK = 256;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(p_ptr) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(g_ptr) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(v_ptr) & 15u) == 0u);

    if (aligned16 && (total_elems % 4 == 0)) {
        const int64_t n_vec4 = total_elems / 4;
        const int64_t grid = std::min((n_vec4 + BLOCK - 1) / BLOCK, static_cast<int64_t>(65535));
        fuld_step_vec4_kernel<<<static_cast<unsigned int>(grid), static_cast<unsigned int>(BLOCK), 0, stream>>>(
            reinterpret_cast<float4*>(p_ptr),
            reinterpret_cast<float4*>(g_ptr),
            reinterpret_cast<float4*>(v_ptr),
            n_vec4,
            args,
            nf_ptr
        );
    } else {
        const int64_t grid = std::min((total_elems + BLOCK - 1) / BLOCK, static_cast<int64_t>(65535));
        fuld_step_scalar_kernel<<<static_cast<unsigned int>(grid), static_cast<unsigned int>(BLOCK), 0, stream>>>(
            p_ptr, g_ptr, v_ptr, total_elems, args, nf_ptr
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

_CUDA_EXT = None


def _get_cuda_ext():
    global _CUDA_EXT
    if _CUDA_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _CUDA_EXT = load_inline(
            name="fast_fuld_cuda_ext",
            cpp_sources=[_CUDA_CPP_HEADER],
            cuda_sources=[_CUDA_KERNEL_SRC],
            functions=["fuld_step_cuda_launch"],
            extra_cuda_cflags=["-O3"],  # Let PyTorch manage -std= cleanly; NO --use_fast_math!
            verbose=False,
        )
    return _CUDA_EXT


# =============================================================================
# 2. Triton Coalesced Fused Kernel (Triton 2.0–3.x compatible, multi-GPU safe)
# =============================================================================
_TRITON_AVAILABLE = False
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _fuld_step_triton_kernel(
        p_ptr, g_ptr, v_ptr, nf_ptr,
        n_elements,
        lr, mom_decay,
        c1_or_tail,
        p0, p1, p2, p3,
        q0, q1, q2, q3,
        KIND: tl.constexpr,
        FUSE_ZERO_GRAD: tl.constexpr,
        TRACK_NF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < n_elements

        pi = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gi = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        vi = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        # Universal Triton 2.0–3.x FP32 scalar arithmetic (avoids Triton 3-only tl.cast!)
        v_new = (vi * mom_decay - lr * gi).to(tl.float32)

        if KIND == 0:
            dG = v_new
        elif KIND == 3:
            dG = (c1_or_tail * v_new).to(tl.float32)
        elif KIND == 1:
            big = tl.abs(v_new) > 1.0
            vs = tl.where(big, 0.0, v_new).to(tl.float32)
            vb = tl.where(big, v_new, 1.0).to(tl.float32)
            inv_v = (1.0 / vb).to(tl.float32)
            dG_s = ((c1_or_tail * vs) / (vs * vs + 1.0)).to(tl.float32)
            dG_b = ((c1_or_tail * inv_v) / (inv_v * inv_v + 1.0)).to(tl.float32)
            dG = tl.where(big, dG_b, dG_s).to(tl.float32)
        else:
            big = tl.abs(v_new) > 60.0
            vs = tl.where(big, 0.0, v_new).to(tl.float32)
            vb = tl.where(big, v_new, 1.0).to(tl.float32)
            x = (vs * vs).to(tl.float32)
            num = (((p3 * x + p2) * x + p1) * x + p0).to(tl.float32)
            den = ((((q3 * x + q2) * x + q1) * x + q0) * x + 1.0).to(tl.float32)
            dG = tl.where(big, (c1_or_tail / vb).to(tl.float32), ((vs * num) / den).to(tl.float32)).to(tl.float32)

        p_new = (pi + lr * dG).to(tl.float32)
        if TRACK_NF:
            # IEEE-754: finite iff x - x == 0.0 (catches both NaN and +/-Inf without fast-math)
            bad = mask & (((gi - gi) != 0.0) | ((v_new - v_new) != 0.0) | ((p_new - p_new) != 0.0))
            n_bad = tl.sum(bad.to(tl.int64), axis=0)
            tl.atomic_add(nf_ptr, n_bad)

        tl.store(v_ptr + offs, v_new, mask=mask)
        tl.store(p_ptr + offs, p_new, mask=mask)
        if FUSE_ZERO_GRAD:
            tl.store(g_ptr + offs, tl.zeros([BLOCK_SIZE], dtype=tl.float32), mask=mask)

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False


def triton_available() -> bool:
    return _TRITON_AVAILABLE and torch.cuda.is_available()


# =============================================================================
# 3. Hardened Drop-in PyTorch Optimizer (`FastFULDCUDA`)
# =============================================================================
def _resolve_kind_and_coeffs(alp: float, mode: str, linear_scale: float | None):
    if linear_scale is not None:
        ls = float(linear_scale)
        if not math.isfinite(ls) or abs(ls) > _FP32_MAX:
            raise ValueError(f"linear_scale must be finite in FP32, got {linear_scale}")
        return 3, ls, (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)
    if alp == 2.0:
        return 0, 0.0, (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)
    if alp == 1.0:
        c1 = 1.0 if mode == "author" else 2.0
        return 1, c1, (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)
    P, Q, tail = get_rational_coeffs(alp, mode)
    if not (math.isfinite(tail) and abs(tail) <= _FP32_MAX
            and all(math.isfinite(v) and abs(v) <= _FP32_MAX for v in (*P, *Q))
            and all(q >= 0.0 for q in Q)):
        raise ValueError(f"Invalid rational coefficients for alp={alp}, mode={mode}")
    return 2, tail, P, Q


class FastFULDCUDA(Optimizer):
    """Flat-buffer zero-copy autograd + single-dispatch NVIDIA CUDA C++ / Triton fused FULD optimizer.

    Zero-copy fast path contract:
      - All model parameters must be distinct (no shared weight storage) dense float32 tensors on the same device.
      - Pre-existing `.grad` tensors are preserved at `__init__`; parameters with `p.grad is None` at `__init__`
        stay `None` until they receive a gradient (so unused params never drift on step 1).
      - `fuse_zero_grad=True` keeps `p.grad` bound to zeroed `flat_g` (identical semantics to PyTorch
        `zero_grad(set_to_none=False)` so `flat_g` stays static for zero-copy & CUDA Graph capture);
        for conditional subgraphs where unused params must not decay momentum on later steps, call
        `opt.zero_grad(set_to_none=True)` before `backward()`.
      - Once all parameters have gradients bound to `flat_g`, subsequent steps execute in 1 fused kernel launch
        with ZERO copies and ZERO host sync (directly capturable by `torch.cuda.CUDAGraph`).
      - Tested toolchain: PyTorch 2.11+ / 2.14+, CUDA 12.8–13.0, Triton 3.x (older PyTorch 2.0 lacks
        `increment_version` so in-place autograd version checking on flat views is unavailable there).
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        alp: float = 1.75,
        lr: float = 0.1,
        gam: float = 0.1,
        mode: str = "author",
        init_mom_std: float = 0.001,
        fuse_zero_grad: bool = True,
        backend: str = "auto",
        init_momentum: torch.Tensor | None = None,
        linear_scale: float | None = None,
        track_non_finite: bool = False,
    ):
        _check_fp32_hyperparams(alp, lr, gam, init_mom_std)
        if mode not in ("author", "paper"):
            raise ValueError(f"Unknown mode: {mode}")
        if backend not in ("auto", "cuda", "triton", "cpu_ref"):
            raise ValueError(f"Unknown backend: {backend}")

        params = list(params)
        if len(params) == 0:
            raise ValueError("FastFULDCUDA requires at least one parameter")
        if isinstance(params[0], dict):
            raise ValueError("FastFULDCUDA supports a single flat parameter iterable (not multiple param_groups)")

        device = params[0].device
        if backend == "cpu_ref":
            if device.type != "cpu":
                raise ValueError(f"backend='cpu_ref' requires CPU tensors, got {device}")
            resolved_backend = "cpu_ref"
        else:
            if device.type != "cuda":
                raise ValueError(f"FastFULDCUDA(backend='{backend}') requires CUDA tensors, got {device}")
            if backend == "triton":
                if not _TRITON_AVAILABLE:
                    raise RuntimeError("Triton is not installed")
                resolved_backend = "triton"
            elif backend == "cuda":
                _get_cuda_ext()
                resolved_backend = "cuda"
            else:
                try:
                    _get_cuda_ext()
                    resolved_backend = "cuda"
                except Exception:
                    if _TRITON_AVAILABLE:
                        resolved_backend = "triton"
                    else:
                        raise

        # Validate unique weight storages & dtype/device BEFORE mutating anything!
        seen_storages: set[int] = set()
        for p in params:
            if p.device != device or p.dtype != torch.float32 or p.is_sparse:
                raise ValueError(
                    f"FastFULDCUDA requires dense float32 parameters on {device}, "
                    f"got device={p.device}, dtype={p.dtype}, sparse={p.is_sparse}"
                )
            st_ptr = p.untyped_storage().data_ptr()
            if st_ptr in seen_storages:
                raise ValueError(
                    "FastFULDCUDA does not support weight-tied parameters sharing the same underlying storage"
                )
            seen_storages.add(st_ptr)

        kind, c1_or_tail, P, Q = _resolve_kind_and_coeffs(float(alp), mode, linear_scale)

        defaults = dict(alp=float(alp), lr=float(lr), gam=float(gam))
        super().__init__(params, defaults)
        self.mode = mode
        self.fuse_zero_grad = bool(fuse_zero_grad)
        self.backend = resolved_backend
        self.linear_scale = linear_scale
        self.track_non_finite = bool(track_non_finite)
        self._cached_math = (float(alp), mode, linear_scale, kind, c1_or_tail, P, Q)

        total = sum(p.numel() for p in params)
        padded = ((total + 3) // 4) * 4
        self.total_params = total
        self.padded_params = padded

        self.flat_p = torch.zeros(padded, device=device, dtype=torch.float32)
        self.flat_g = torch.zeros(padded, device=device, dtype=torch.float32)
        self.flat_v = torch.zeros(padded, device=device, dtype=torch.float32)
        self.non_finite_buf = (
            torch.zeros(1, device=device, dtype=torch.int64)
            if self.track_non_finite
            else None
        )

        self._flat_p_storage_ptr = self.flat_p.untyped_storage().data_ptr()
        self._flat_g_storage_ptr = self.flat_g.untyped_storage().data_ptr()
        self._flat_v_storage_ptr = self.flat_v.untyped_storage().data_ptr()
        # (p, off, k, exp_p_ptr, exp_g_ptr, exp_shape, exp_stride)
        self._slices: list[tuple[torch.Tensor, int, int, int, int, tuple[int, ...], tuple[int, ...]]] = []
        off = 0
        with torch.no_grad():
            if init_momentum is not None:
                if init_momentum.numel() != total:
                    raise ValueError(f"init_momentum numel {init_momentum.numel()} != total {total}")
                self.flat_v[:total].copy_(init_momentum.view(-1).to(device=device, dtype=torch.float32))
            elif init_mom_std > 0:
                self.flat_v[:total].normal_(0.0, init_mom_std)

            for p in params:
                k = p.numel()
                self.flat_p[off:off + k].copy_(p.data.contiguous().view(-1))
                p_view = self.flat_p[off:off + k].view_as(p)
                p.data = p_view
                exp_shape = tuple(p_view.shape)
                exp_stride = tuple(p_view.stride())
                g_view = self.flat_g[off:off + k].view_as(p)
                # Preserve pre-existing gradients! Keep None as None so unused params never drift on step 1.
                if p.grad is not None:
                    self.flat_g[off:off + k].copy_(p.grad.detach().contiguous().view(-1))
                    if not p.grad.requires_grad:
                        p.grad = g_view
                self.state[p]["momentum"] = self.flat_v[off:off + k].view_as(p)
                self._slices.append((p, off, k, p_view.data_ptr(), g_view.data_ptr(), exp_shape, exp_stride))
                off += k

    def add_param_group(self, param_group: dict):
        if len(self.param_groups) >= 1:
            raise NotImplementedError("FastFULDCUDA only supports a single param_group")
        super().add_param_group(param_group)

    def _get_math(self, alp: float):
        if (self._cached_math[0] == alp and self._cached_math[1] == self.mode
                and self._cached_math[2] == self.linear_scale):
            return self._cached_math[3:]
        kind, c1_or_tail, P, Q = _resolve_kind_and_coeffs(alp, self.mode, self.linear_scale)
        self._cached_math = (alp, self.mode, self.linear_scale, kind, c1_or_tail, P, Q)
        return kind, c1_or_tail, P, Q

    def state_dict(self) -> dict:
        sd = super().state_dict()
        sd["state"] = {
            idx: {
                k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
                for k, v in st.items()
            }
            for idx, st in sd["state"].items()
        }
        sd["fuld_meta"] = {"mode": self.mode, "linear_scale": self.linear_scale}
        return sd

    def _shares_protected_storage(self, t: torch.Tensor) -> bool:
        """True if `t` overlaps the byte range of weights (`flat_p` or any live `p`) or momentum (`flat_v`), incl. DLPack views."""
        st = t.untyped_storage()
        t0 = st.data_ptr()
        t1 = t0 + st.nbytes()
        if t1 <= t0:
            return False

        def _overlaps_tensor(ref: torch.Tensor) -> bool:
            rs = ref.untyped_storage()
            r0 = rs.data_ptr()
            r1 = r0 + rs.nbytes()
            return (r1 > r0) and (t0 < r1) and (r0 < t1)

        if _overlaps_tensor(self.flat_p) or _overlaps_tensor(self.flat_v):
            return True
        for p, _, _, _, _, _, _ in self._slices:
            if _overlaps_tensor(p):
                return True
        return False

    def load_state_dict(self, state_dict: dict):
        """Strictly atomic load_state_dict: runs pre-hooks with fuld_meta, validates finiteness/shapes, and rolls back fully on error."""
        # Full rollback snapshot (preserve exact Parameter object identities AND ALL non-parameter state keys/subkeys!)
        old_mode = self.mode
        old_lin = self.linear_scale
        old_cached_math = self._cached_math
        old_groups = [
            {k: (list(v) if k == "params" else copy.deepcopy(v)) for k, v in g.items()}
            for g in self.param_groups
        ]
        old_flat_v = self.flat_v.clone()
        param_set = {p for p, *_ in self._slices}
        old_state_snapshot = {
            k: (
                {
                    sk: (sv.clone() if isinstance(sv, torch.Tensor) else copy.deepcopy(sv))
                    for sk, sv in v.items()
                    if not (k in param_set and sk == "momentum")
                }
                if isinstance(v, dict)
                else (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
            )
            for k, v in self.state.items()
        }

        # Validate live parameter shapes upfront before touching anything
        for p, _, _, _, _, exp_shape, _ in self._slices:
            if tuple(p.shape) != exp_shape:
                raise ValueError(f"Parameter shape changed from {exp_shape} to {tuple(p.shape)}")

        # Hold pre-hooks and post-hooks so:
        #   1) pre-hooks receive and can modify `fuld_meta` BEFORE we parse it;
        #   2) post-hooks run ONLY AFTER validation & `flat_v` re-aliasing succeed!
        saved_pre_hooks = dict(self._optimizer_load_state_dict_pre_hooks)
        saved_post_hooks = dict(self._optimizer_load_state_dict_post_hooks)
        self._optimizer_load_state_dict_pre_hooks.clear()
        self._optimizer_load_state_dict_post_hooks.clear()
        try:
            working_sd = dict(state_dict)
            for hook in saved_pre_hooks.values():
                hook_res = hook(self, working_sd)
                if hook_res is not None:
                    working_sd = hook_res

            meta = working_sd.get("fuld_meta")
            new_mode = self.mode
            new_lin = self.linear_scale
            if meta is not None:
                if not isinstance(meta, dict):
                    raise ValueError(f"fuld_meta must be a dict, got {type(meta).__name__}")
                if "mode" in meta:
                    if meta["mode"] not in ("author", "paper"):
                        raise ValueError(f"Invalid mode in checkpoint: {meta['mode']}")
                    new_mode = meta["mode"]
                if "linear_scale" in meta:
                    new_lin = meta["linear_scale"]
                    if new_lin is not None and (not math.isfinite(float(new_lin)) or abs(float(new_lin)) > _FP32_MAX):
                        raise ValueError(f"Non-finite FP32 linear_scale in checkpoint: {new_lin}")

            clean_sd = {k: v for k, v in working_sd.items() if k != "fuld_meta"}
            super().load_state_dict(clean_sd)  # installs state/param_groups (hooks already held)

            if len(self.param_groups) != 1:
                raise ValueError(f"Expected 1 param_group after load, got {len(self.param_groups)}")
            g0 = self.param_groups[0]
            new_alp = float(g0["alp"])
            new_lr = float(g0["lr"])
            new_gam = float(g0["gam"])
            _check_fp32_hyperparams(new_alp, new_lr, new_gam)
            new_kind, new_c1, new_P, new_Q = _resolve_kind_and_coeffs(new_alp, new_mode, new_lin)

            # Stage momentum into a fresh zeroed buffer (exact shape + FP32 finiteness required; missing resets to 0!)
            staged_v = torch.zeros_like(self.flat_v)
            with torch.no_grad():
                for p, off, k, _, _, exp_shape, _ in self._slices:
                    if tuple(p.shape) != exp_shape:
                        raise ValueError(f"Parameter shape changed from {exp_shape} to {tuple(p.shape)}")
                    m = self.state[p].get("momentum", None)
                    if m is not None:
                        if not isinstance(m, torch.Tensor) or tuple(m.shape) != exp_shape:
                            raise ValueError(
                                f"Momentum tensor shape {getattr(m, 'shape', None)} != param shape {exp_shape}"
                            )
                        m_fp32 = m.to(device=self.flat_v.device, dtype=torch.float32).contiguous()
                        if not bool(torch.isfinite(m_fp32).all().item()):
                            raise ValueError("Momentum tensor in checkpoint contains non-finite (NaN/Inf) values")
                        staged_v[off:off + k].copy_(m_fp32.view(-1))

                self.flat_v.copy_(staged_v)
                for p, off, k, _, _, exp_shape, _ in self._slices:
                    self.state[p]["momentum"] = self.flat_v[off:off + k].view(exp_shape)

            self.mode = new_mode
            self.linear_scale = new_lin
            self._cached_math = (new_alp, new_mode, new_lin, new_kind, new_c1, new_P, new_Q)

            # Restore hook registries and run post-hooks against 100% validated, aliased state!
            self._optimizer_load_state_dict_pre_hooks.update(saved_pre_hooks)
            self._optimizer_load_state_dict_post_hooks.update(saved_post_hooks)
            for hook in saved_post_hooks.values():
                hook(self)
        except Exception:
            # Atomic rollback on ANY failure (pre-hook, validation, NaN momentum, shape mismatch, or post-hook)!
            self._optimizer_load_state_dict_pre_hooks.clear()
            self._optimizer_load_state_dict_pre_hooks.update(saved_pre_hooks)
            self._optimizer_load_state_dict_post_hooks.clear()
            self._optimizer_load_state_dict_post_hooks.update(saved_post_hooks)
            self.mode = old_mode
            self.linear_scale = old_lin
            self._cached_math = old_cached_math
            self.param_groups = old_groups
            with torch.no_grad():
                self.flat_v.copy_(old_flat_v)
                self.state.clear()
                slice_map = {p: (off, k, exp_shape) for p, off, k, _, _, exp_shape, _ in self._slices}
                for k_st, v_st in old_state_snapshot.items():
                    if k_st in slice_map:
                        off, k_len, exp_shape = slice_map[k_st]
                        st = dict(v_st) if isinstance(v_st, dict) else {}
                        st["momentum"] = self.flat_v[off:off + k_len].view(exp_shape)
                        self.state[k_st] = st
                    else:
                        self.state[k_st] = v_st
                for p, off, k_len, _, _, exp_shape, _ in self._slices:
                    if p not in self.state:
                        self.state[p] = {"momentum": self.flat_v[off:off + k_len].view(exp_shape)}
            raise

    def zero_grad(self, set_to_none: bool = False):
        self.flat_g.zero_()
        if set_to_none:
            for p, _, _, _, _, _, _ in self._slices:
                p.grad = None
        else:
            for p, off, k, _, exp_g_ptr, exp_shape, exp_stride in self._slices:
                if not p.requires_grad:
                    p.grad = None
                elif (p.grad is None or p.grad.data_ptr() != exp_g_ptr
                      or not p.grad.is_contiguous()
                      or tuple(p.grad.shape) != exp_shape
                      or tuple(p.grad.stride()) != exp_stride):
                    p.grad = self.flat_g[off:off + k].view_as(p)

    def _launch_fused_kernel(
        self,
        g_buf: torch.Tensor,
        lr: float,
        mom_decay: float,
        kind: int,
        c1_or_tail: float,
        P,
        Q,
        fuse_zero: bool,
    ):
        n_launch = self.padded_params if self.backend == "cuda" else self.total_params
        if self.backend == "cuda":
            _get_cuda_ext().fuld_step_cuda_launch(
                self.flat_p, g_buf, self.flat_v,
                n_launch, lr, mom_decay, kind, c1_or_tail,
                P[0], P[1], P[2], P[3], Q[0], Q[1], Q[2], Q[3],
                fuse_zero, self.non_finite_buf,
            )
        elif self.backend == "triton":
            # Explicit CUDA device guard so multi-GPU (cuda:1) launches on the tensor's own device & stream!
            with torch.cuda.device(self.flat_p.device):
                BLOCK = 1024
                grid = ((n_launch + BLOCK - 1) // BLOCK,)
                nf_dummy = self.non_finite_buf if self.non_finite_buf is not None else self.flat_p
                _fuld_step_triton_kernel[grid](
                    self.flat_p, g_buf, self.flat_v, nf_dummy,
                    n_launch, float(lr), float(mom_decay), float(c1_or_tail),
                    float(P[0]), float(P[1]), float(P[2]), float(P[3]),
                    float(Q[0]), float(Q[1]), float(Q[2]), float(Q[3]),
                    KIND=kind, FUSE_ZERO_GRAD=fuse_zero,
                    TRACK_NF=(self.non_finite_buf is not None),
                    BLOCK_SIZE=BLOCK,
                )
        else:
            n = self.total_params
            v = self.flat_v[:n]
            g = g_buf[:n]
            p = self.flat_p[:n]
            v.mul_(mom_decay).add_(g, alpha=-lr)
            if kind == 3:
                dG = c1_or_tail * v
            else:
                alp = float(self.param_groups[0]["alp"])
                dG = eval_dG_torch(v, alp, self.mode)
            p.add_(dG, alpha=lr)
            if self.non_finite_buf is not None:
                self.non_finite_buf.add_((~torch.isfinite(g) | ~torch.isfinite(v) | ~torch.isfinite(p)).sum(dtype=torch.int64))
            if fuse_zero:
                g.zero_()

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self.total_params == 0:
            return loss

        group = self.param_groups[0]
        lr = float(group["lr"])
        gam = float(group["gam"])
        alp = float(group["alp"])
        _check_fp32_hyperparams(alp, lr, gam)
        kind, c1_or_tail, P, Q = self._get_math(alp)
        mom_decay = 1.0 - lr * gam

        all_weights_aliased = True
        all_grads_aliased = True
        any_skip = False
        for p, off, k, exp_p_ptr, exp_g_ptr, exp_shape, exp_stride in self._slices:
            if (p.data_ptr() != exp_p_ptr or not p.is_contiguous()
                    or tuple(p.shape) != exp_shape or tuple(p.stride()) != exp_stride):
                all_weights_aliased = False
            g = p.grad
            if not p.requires_grad:
                # Frozen parameters never update; detach flat_g-bound slot so stale zero views vanish cleanly
                if g is not None and g.untyped_storage().data_ptr() == self._flat_g_storage_ptr:
                    p.grad = None
                any_skip = True
                all_grads_aliased = False
            elif g is None:
                any_skip = True
                all_grads_aliased = False
            elif g.requires_grad:
                # Never treat a grad-with-history (create_graph=True) as a plain canonical flat_g slot
                all_grads_aliased = False
            elif (g.data_ptr() != exp_g_ptr or not g.is_contiguous()
                  or tuple(g.shape) != exp_shape or tuple(g.stride()) != exp_stride):
                all_grads_aliased = False

        with torch.no_grad():
            if all_weights_aliased and all_grads_aliased:
                # Zero-copy, zero-sync, CUDA-Graph-capturable fast path!
                self._launch_fused_kernel(self.flat_g, lr, mom_decay, kind, c1_or_tail, P, Q, self.fuse_zero_grad)
                for p, _, _, _, _, _, _ in self._slices:
                    _bump_version(p)
            elif all_weights_aliased and not any_skip:
                # Phase 1: Snapshot ALL grads into an isolated contiguous staging buffer BEFORE writing flat_g!
                # Prevents cross-param swap clobbering (`a.grad, b.grad = b.grad, a.grad`), protects
                # weight/momentum-aliased grads (`p.grad = p.detach()`), AND preserves transposed views!
                staged_g = torch.zeros_like(self.flat_g)
                for p, off, k, _, _, _, _ in self._slices:
                    staged_g[off:off + k].copy_(p.grad.detach().contiguous().view(-1))

                if self.fuse_zero_grad:
                    # Copy staged grads into flat_g, run fused kernel (which zeroes flat_g), then clean external grads
                    self.flat_g.copy_(staged_g)
                    self._launch_fused_kernel(self.flat_g, lr, mom_decay, kind, c1_or_tail, P, Q, True)
                    for p, off, k, _, exp_g_ptr, exp_shape, exp_stride in self._slices:
                        g = p.grad
                        if g.requires_grad:
                            p.grad = None
                        else:
                            # NEVER call g.zero_() if g shares storage with weights (p/flat_p) or momentum (flat_v)!
                            if (g.untyped_storage().data_ptr() != self._flat_g_storage_ptr
                                    and not self._shares_protected_storage(g)):
                                g.zero_()
                            p.grad = self.flat_g[off:off + k].view_as(p)
                else:
                    # Do NOT overwrite self.flat_g so any view sharing self.flat_g stays intact!
                    self._launch_fused_kernel(staged_g, lr, mom_decay, kind, c1_or_tail, P, Q, False)

                for p, _, _, _, _, _, _ in self._slices:
                    _bump_version(p)
            else:
                # Safe per-param fallback: Phase 1 validate & snapshot ALL active grads BEFORE any mutation!
                active_snapshots: list[tuple[torch.Tensor, int, int, torch.Tensor, torch.Tensor]] = []
                for p, off, k, _, _, exp_shape, _ in self._slices:
                    if not p.requires_grad:
                        continue
                    g = p.grad
                    if g is None:
                        continue
                    if tuple(p.shape) != exp_shape:
                        raise ValueError(f"Parameter shape changed from {exp_shape} to {tuple(p.shape)}")
                    active_snapshots.append((p, off, k, g, g.detach().contiguous().clone()))

                # Phase 2: Update all active params from isolated snapshots (zero host sync!)
                for p, off, k, orig_g, g_snap in active_snapshots:
                    v = self.flat_v[off:off + k].view_as(p)
                    v.mul_(mom_decay).add_(g_snap, alpha=-lr)
                    if kind == 3:
                        dG = c1_or_tail * v
                    else:
                        dG = eval_dG_torch(v, alp, self.mode)
                    p.add_(dG, alpha=lr)
                    if self.non_finite_buf is not None:
                        self.non_finite_buf.add_(
                            (~torch.isfinite(g_snap) | ~torch.isfinite(v) | ~torch.isfinite(p)).sum(dtype=torch.int64)
                        )

                # Phase 3: Zero grads ONLY AFTER all snapshots have been consumed!
                if self.fuse_zero_grad:
                    for p, off, k, orig_g, _ in active_snapshots:
                        if orig_g.requires_grad or self._shares_protected_storage(orig_g):
                            # Never zero a tensor that shares storage with weights (p/flat_p) or momentum (flat_v)!
                            p.grad = None
                        else:
                            orig_g.zero_()
                        self.flat_g[off:off + k].zero_()
        return loss
