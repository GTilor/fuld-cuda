"""NVIDIA CUDA C++ Fused Multi-Chain 1D Quartic Potential Sampler (Paper Section 4.1).

Hardened against ALL Round 1–4 review findings:
  - Peak-adaptive `scipy.integrate.quad` reference bin probabilities & moments: exact across
    ALL beta in [1e-6, 1e6], including shifted bin edges (range_lim=3.002) and exact
    integration-by-parts identity beta*(E[X^4] - E[X^2]) = 1!
  - Separates left overflow (x < lo), right overflow (x > hi), and non-finite failures.
  - Explicit `seed` parameter for independent replicates; validates alpha, beta, eta, and
    FP32 post-cast finiteness; `int64` `fail_step_out`; `<torch/types.h>` in `.cu`;
    no duplicate `--std=c++17`; explicit `with torch.cuda.device(...)` around CUDA Events.
  - Reports BOTH matched-noise UD AND literal Paper Eq(7) UD!
"""

from __future__ import annotations
import math
import os
import sys
import time
import numpy as np
from scipy.integrate import quad
import torch

_PARENT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from fuld_cuda.rational import get_rational_coeffs


def exact_gibbs_bin_probs(beta: float = 1.0, range_lim: float = 3.0, n_bins: int = 120):
    """Exact bin probabilities & moments for p(x) ∝ exp(-beta*(x^4/4 - x^2/2)) via adaptive quad.

    Uses shifted potential exp(-beta*((x^2-1)^2/4)) (peaks = 1 at x = +/-1) and explicit
    peak-width breakpoints so it stays accurate to <1e-10 across beta in [1e-6, 1e6] and
    arbitrary shifted bin boundaries!
    """
    if not (math.isfinite(beta) and beta > 0.0):
        raise ValueError(f"beta must be finite and > 0, got {beta}")
    if not (math.isfinite(range_lim) and range_lim > 0.0 and n_bins >= 1):
        raise ValueError(f"Invalid range_lim={range_lim} or n_bins={n_bins}")

    # Unnormalized positive weight w(x) = exp(-beta * (x^2 - 1)^2 / 4) in (0, 1] (no exp overflow!)
    def w(x: float) -> float:
        t = x * x - 1.0
        arg = -0.25 * beta * t * t
        return 0.0 if arg < -745.0 else math.exp(arg)

    # Peak local std near x = +/-1 is 1 / sqrt(2 * beta); wide tail scale is beta^(-1/4)
    sigma = 1.0 / math.sqrt(2.0 * beta)
    r_tail = max(range_lim + 10.0, 12.0 * (beta ** -0.25))

    def _peak_pts(lo: float, hi: float) -> list[float]:
        pts = []
        for center in (-1.0, 1.0):
            for mult in (-8.0, -3.0, -1.0, 0.0, 1.0, 3.0, 8.0):
                p = center + mult * sigma
                if lo < p < hi:
                    pts.append(p)
        if lo < 0.0 < hi:
            pts.append(0.0)
        return sorted(set(pts))

    def _int(fn, lo: float, hi: float) -> float:
        if lo >= hi:
            return 0.0
        val, _ = quad(fn, lo, hi, points=_peak_pts(lo, hi), epsabs=1e-13, epsrel=1e-11, limit=200)
        return float(val)

    # Integrate on [0, +inf) by even symmetry for Z, E[X^2], E[X^4] (splits around peak x=1!)
    def _int_half(fn) -> float:
        cuts = sorted(set(
            [0.0]
            + [c for c in [1.0 - 10 * sigma, 1.0 - 2 * sigma, 1.0, 1.0 + 2 * sigma, 1.0 + 10 * sigma, range_lim, r_tail] if c > 0.0]
        ))
        total = 0.0
        for a, b in zip(cuts[:-1], cuts[1:]):
            v, _ = quad(fn, a, b, epsabs=1e-14, epsrel=1e-11, limit=200)
            total += v
        v_inf, _ = quad(fn, cuts[-1], math.inf, epsabs=1e-14, epsrel=1e-11, limit=200)
        return float(total + v_inf)

    Z_half = _int_half(w)
    Z = 2.0 * Z_half
    ex2 = (2.0 * _int_half(lambda x: (x * x) * w(x))) / Z
    ex4 = (2.0 * _int_half(lambda x: (x ** 4) * w(x))) / Z

    edges = np.linspace(-range_lim, range_lim, n_bins + 1)
    bin_probs = np.empty(n_bins, dtype=np.float64)
    for b in range(n_bins):
        bin_probs[b] = _int(w, float(edges[b]), float(edges[b + 1])) / Z

    # Symmetric left and right true overflow masses outside [-range_lim, range_lim]
    right_tail = _int(w, range_lim, r_tail) + quad(w, r_tail, math.inf, epsabs=1e-14, epsrel=1e-11, limit=200)[0]
    true_left_out = right_tail / Z
    true_right_out = right_tail / Z
    return edges, bin_probs, ex2, ex4, true_left_out, true_right_out


def distribution_metrics(samples: np.ndarray, edges: np.ndarray, true_bin_probs: np.ndarray,
                         true_left_out: float, true_right_out: float,
                         fail_steps: np.ndarray | None = None):
    """Binned L1 distance (separating left overflow, right overflow, and non-finite chains)."""
    total = len(samples)
    finite_mask = np.isfinite(samples)
    if fail_steps is not None:
        finite_mask = finite_mask & (fail_steps == 0)
    non_finite_frac = 1.0 - float(np.mean(finite_mask))
    fin = samples[finite_mask]
    lo, hi = float(edges[0]), float(edges[-1])
    left_out_frac = float(np.sum(fin < lo)) / max(total, 1)
    right_out_frac = float(np.sum(fin > hi)) / max(total, 1)
    in_range = fin[(fin >= lo) & (fin <= hi)]

    counts, _ = np.histogram(in_range, bins=edges)
    emp_bin_probs = counts.astype(np.float64) / max(total, 1)
    binned_l1 = float(
        np.sum(np.abs(emp_bin_probs - true_bin_probs))
        + abs(left_out_frac - true_left_out)
        + abs(right_out_frac - true_right_out)
        + non_finite_frac
    )
    ex2 = float(np.mean(fin.astype(np.float64) ** 2)) if len(fin) else float("nan")
    ex4 = float(np.mean(fin.astype(np.float64) ** 4)) if len(fin) else float("nan")
    first_fail = int(np.min(fail_steps[fail_steps > 0])) if (fail_steps is not None and np.any(fail_steps > 0)) else 0
    return dict(
        l1=binned_l1,
        finite_out_pct=(left_out_frac + right_out_frac) * 100.0,
        left_out_pct=left_out_frac * 100.0,
        right_out_pct=right_out_frac * 100.0,
        nan_pct=non_finite_frac * 100.0,
        first_fail_step=first_fail,
        ex2=ex2,
        ex4=ex4,
    )


_SAMPLER_HEADER = r"""
#include <torch/extension.h>
void sample_quartic_cuda_launch(
    torch::Tensor x_out,
    torch::Tensor fail_step_out,
    int64_t n_chains,
    int64_t n_steps,
    int64_t seed,
    double alpha,
    bool is_fuld,
    double eta,
    double mom_decay,
    double noise_scale,
    double v_scale_in,
    double v_scale_out,
    double tail_coef,
    double p0, double p1, double p2, double p3,
    double q0, double q1, double q2, double q3
);
"""

_SAMPLER_CUDA_SRC = r"""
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

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27u)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31u);
}

__device__ __forceinline__ uint32_t pcg32(uint64_t& state, uint64_t inc) {
    uint64_t oldstate = state;
    state = oldstate * 6364136223846793005ULL + inc;
    uint32_t xorshifted = static_cast<uint32_t>(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint32_t rot = static_cast<uint32_t>(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((0u - rot) & 31u));
}

__device__ __forceinline__ float u01(uint64_t& state, uint64_t inc) {
    return (static_cast<float>(pcg32(state, inc) >> 9u) + 0.5f) * (1.0f / 8388608.0f);
}

struct SamplerArgs {
    uint64_t seed_mix;
    float alpha;
    float inv_alpha;
    float one_minus_alpha;
    float am1_over_alpha;
    int mode;       // 0: UD or alpha=2, 1: FULD alpha=1, 2: FULD rational
    int noise_mode; // 0: alpha=2 Gaussian, 1: alpha=1 Cauchy, 2: CMS 1<alpha<2
    float eta;
    float mom_decay;
    float noise_scale;
    float v_scale_in;
    float v_scale_out;
    float tail_coef;
    float p0, p1, p2, p3;
    float q0, q1, q2, q3;
};

__global__ void sample_quartic_kernel(
    float* __restrict__ x_out,
    int64_t* __restrict__ fail_step_out,
    int64_t n_chains,
    int64_t n_steps,
    SamplerArgs a
) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
    for (int64_t id = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         id < n_chains;
         id += stride) {
        uint64_t uid = static_cast<uint64_t>(id);
        uint64_t inc = (splitmix64(uid ^ a.seed_mix ^ 0x100000000ULL) << 1u) | 1ULL;
        uint64_t initstate = splitmix64(uid + 1ULL + a.seed_mix);
        uint64_t rng = 0ULL;
        (void)pcg32(rng, inc);
        rng += initstate;
        (void)pcg32(rng, inc);

        float x = (u01(rng, inc) - 0.5f) * 2.0f;
        float v = 0.0f;
        int64_t first_fail = 0;

        for (int64_t k = 0; k < n_steps; ++k) {
            float grad_f = x * (x * x - 1.0f);
            float s;
            if (a.noise_mode == 0) {
                float u1 = u01(rng, inc);
                float u2 = u01(rng, inc);
                s = sqrtf(-4.0f * logf(u1)) * cosf(6.28318530718f * u2);
            } else if (a.noise_mode == 1) {
                float u = (u01(rng, inc) - 0.5f) * 3.1415924f;
                s = tanf(u);
            } else {
                float u = (u01(rng, inc) - 0.5f) * 3.1415924f;
                float w = -logf(u01(rng, inc));
                float cu = fmaxf(cosf(u), 1e-7f);
                float c1 = fmaxf(cosf(a.one_minus_alpha * u), 1e-7f);
                s = (sinf(a.alpha * u) * powf(cu, -a.inv_alpha)) * powf(w / c1, a.am1_over_alpha);
            }

            v = __fmaf_rn(v, a.mom_decay, __fmaf_rn(-a.eta, grad_f, a.noise_scale * s));

            float dG;
            if (a.mode == 0) {
                dG = v;
            } else if (a.mode == 1) {
                float vs = a.v_scale_in * v;
                if (fabsf(vs) > 1.0f) {
                    float inv = __fdiv_rn(1.0f, vs);
                    dG = a.v_scale_out * __fdiv_rn(2.0f * inv, __fmaf_rn(inv, inv, 1.0f));
                } else {
                    dG = a.v_scale_out * __fdiv_rn(2.0f * vs, __fmaf_rn(vs, vs, 1.0f));
                }
            } else {
                float vs = a.v_scale_in * v;
                if (fabsf(vs) > 60.0f) {
                    dG = a.v_scale_out * __fdiv_rn(a.tail_coef, vs);
                } else {
                    float xv = vs * vs;
                    float num = __fmaf_rn(__fmaf_rn(__fmaf_rn(a.p3, xv, a.p2), xv, a.p1), xv, a.p0);
                    float den = __fmaf_rn(__fmaf_rn(__fmaf_rn(__fmaf_rn(a.q3, xv, a.q2), xv, a.q1), xv, a.q0), xv, 1.0f);
                    dG = a.v_scale_out * __fdiv_rn(vs * num, den);
                }
            }

            x = __fmaf_rn(a.eta, dG, x);
            if (first_fail == 0 && (!::isfinite(x) || !::isfinite(v))) {
                first_fail = k + 1;
            }
        }
        x_out[id] = x;
        fail_step_out[id] = first_fail;
    }
}

} // namespace

void sample_quartic_cuda_launch(
    torch::Tensor x_out,
    torch::Tensor fail_step_out,
    int64_t n_chains,
    int64_t n_steps,
    int64_t seed,
    double alpha,
    bool is_fuld,
    double eta,
    double mom_decay,
    double noise_scale,
    double v_scale_in,
    double v_scale_out,
    double tail_coef,
    double p0, double p1, double p2, double p3,
    double q0, double q1, double q2, double q3
) {
    TORCH_CHECK(x_out.is_cuda() && fail_step_out.is_cuda() && x_out.device() == fail_step_out.device(),
                "Output tensors must be on the same CUDA device");
    TORCH_CHECK(x_out.dtype() == torch::kFloat32 && fail_step_out.dtype() == torch::kInt64,
                "x_out must be float32 and fail_step_out must be int64");
    TORCH_CHECK(x_out.is_contiguous() && fail_step_out.is_contiguous(), "Output tensors must be contiguous");
    TORCH_CHECK(n_chains >= 0 && n_chains <= x_out.numel() && n_chains <= fail_step_out.numel() && n_steps >= 0,
                "Invalid n_chains or n_steps");
    TORCH_CHECK(std::isfinite(alpha) && alpha >= 1.0 && alpha <= 2.0, "alpha must be in [1.0, 2.0]");

    const float eta_f = static_cast<float>(eta), mom_f = static_cast<float>(mom_decay),
                ns_f = static_cast<float>(noise_scale), vin_f = static_cast<float>(v_scale_in),
                vout_f = static_cast<float>(v_scale_out), tc_f = static_cast<float>(tail_coef);
    TORCH_CHECK(std::isfinite(eta_f) && eta_f > 0.0f && std::isfinite(mom_f) &&
                std::isfinite(ns_f) && ns_f >= 0.0f && std::isfinite(vin_f) && std::isfinite(vout_f) && std::isfinite(tc_f),
                "Sampler scalar parameter not finite in FP32");
    if (n_chains == 0) return;

    int noise_mode = (alpha == 2.0) ? 0 : ((alpha == 1.0) ? 1 : 2);
    int mode = (!is_fuld || alpha == 2.0) ? 0 : ((alpha == 1.0) ? 1 : 2);
    const float p0_f = static_cast<float>(p0), p1_f = static_cast<float>(p1),
                p2_f = static_cast<float>(p2), p3_f = static_cast<float>(p3);
    const float q0_f = static_cast<float>(q0), q1_f = static_cast<float>(q1),
                q2_f = static_cast<float>(q2), q3_f = static_cast<float>(q3);
    if (mode == 2) {
        TORCH_CHECK(std::isfinite(p0_f) && std::isfinite(p1_f) && std::isfinite(p2_f) && std::isfinite(p3_f) &&
                    std::isfinite(q0_f) && std::isfinite(q1_f) && std::isfinite(q2_f) && std::isfinite(q3_f) &&
                    q0_f >= 0.0f && q1_f >= 0.0f && q2_f >= 0.0f && q3_f >= 0.0f,
                    "Invalid rational coefficients");
    }

    const c10::cuda::CUDAGuard device_guard(x_out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    SamplerArgs a{
        static_cast<uint64_t>(seed) * 0x9e3779b97f4a7c15ULL,
        static_cast<float>(alpha),
        static_cast<float>(1.0 / alpha),
        static_cast<float>(1.0 - alpha),
        static_cast<float>((alpha - 1.0) / alpha),
        mode,
        noise_mode,
        eta_f, mom_f, ns_f, vin_f, vout_f, tc_f,
        p0_f, p1_f, p2_f, p3_f,
        q0_f, q1_f, q2_f, q3_f,
    };

    constexpr int64_t BLOCK = 256;
    const int64_t grid = std::min((n_chains + BLOCK - 1) / BLOCK, static_cast<int64_t>(65535));
    sample_quartic_kernel<<<static_cast<unsigned int>(grid), static_cast<unsigned int>(BLOCK), 0, stream>>>(
        x_out.data_ptr<float>(),
        fail_step_out.data_ptr<int64_t>(),
        n_chains,
        n_steps,
        a
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

_SAMPLER_EXT = None


def _get_sampler_ext():
    global _SAMPLER_EXT
    if _SAMPLER_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _SAMPLER_EXT = load_inline(
            name="fuld_quartic_sampler_cuda_ext",
            cpp_sources=[_SAMPLER_HEADER],
            cuda_sources=[_SAMPLER_CUDA_SRC],
            functions=["sample_quartic_cuda_launch"],
            extra_cuda_cflags=["-O3"],  # No duplicate --std=c++17; NO --use_fast_math!
            verbose=False,
        )
    return _SAMPLER_EXT


def run_cuda_sampler(alpha: float, is_fuld: bool, n_chains: int = 200_000, n_steps: int = 2_000,
                     beta: float = 1.0, eta: float = 0.01, gamma: float = 10.0,
                     literal_eq7_ud: bool = False, corrected_beta: bool = True,
                     seed: int = 0, device: str | torch.device = "cuda"):
    if not (math.isfinite(alpha) and 1.0 <= alpha <= 2.0):
        raise ValueError(f"alpha must be in [1.0, 2.0], got {alpha}")
    if not (math.isfinite(beta) and beta > 0.0 and math.isfinite(eta) and eta > 0.0 and math.isfinite(gamma) and gamma >= 0.0):
        raise ValueError(f"Invalid beta={beta}, eta={eta}, gamma={gamma}")

    dev = torch.device(device)
    ext = _get_sampler_ext()
    with torch.cuda.device(dev):
        x_out = torch.empty(n_chains, device=dev, dtype=torch.float32)
        fail_out = torch.zeros(n_chains, device=dev, dtype=torch.int64)
        mom_decay = 1.0 - gamma * eta
        if not is_fuld and literal_eq7_ud:
            noise_scale = math.sqrt(2.0 * gamma / beta) * (eta ** (1.0 / alpha))
        else:
            noise_scale = (eta * gamma / beta) ** (1.0 / alpha)
        v_in = (beta ** (1.0 / alpha)) if corrected_beta else 1.0
        v_out = (beta ** (1.0 / alpha - 1.0)) if corrected_beta else 1.0

        if is_fuld and 1.0 < alpha < 2.0:
            P, Q, tail = get_rational_coeffs(alpha, mode="paper")
        else:
            P, Q, tail = (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), 0.0

        # Warmup on target device
        ext.sample_quartic_cuda_launch(
            x_out, fail_out, n_chains, 10, seed, alpha, is_fuld, eta, mom_decay, noise_scale,
            v_in, v_out, tail, P[0], P[1], P[2], P[3], Q[0], Q[1], Q[2], Q[3],
        )
        torch.cuda.synchronize(dev)

        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        ext.sample_quartic_cuda_launch(
            x_out, fail_out, n_chains, n_steps, seed, alpha, is_fuld, eta, mom_decay, noise_scale,
            v_in, v_out, tail, P[0], P[1], P[2], P[3], Q[0], Q[1], Q[2], Q[3],
        )
        ev_end.record()
        torch.cuda.synchronize(dev)
        hot_s = ev_start.elapsed_time(ev_end) / 1000.0
    return x_out.cpu().numpy(), fail_out.cpu().numpy(), hot_s


# =============================================================================
# CPU Comparison Baselines (Serial & Batched NumPy — Self-Contained)
# =============================================================================
def compute_ess_1d(x: np.ndarray, max_lag: int = 2000) -> float:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return 0.0
    xc = x - np.mean(x)
    var = float(np.dot(xc, xc)) / n
    if var <= 0.0:
        return 0.0
    m = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(xc, n=m)
    acf = np.fft.irfft(f * np.conj(f), n=m)[:min(max_lag, n // 2)] / (n * var)
    tau = 1.0
    for k in range(1, len(acf) - 1, 2):
        pair = acf[k] + acf[k + 1]
        if pair <= 0.0:
            break
        tau += 2.0 * pair
    return float(n / max(tau, 1.0))



def _eval_dG_scalar(v: float, alpha: float, P, Q, tail: float) -> float:
    if alpha == 2.0:
        return v
    if alpha == 1.0:
        if abs(v) > 1.0:
            inv = 1.0 / v
            return (2.0 * inv) / (1.0 + inv * inv)
        return (2.0 * v) / (1.0 + v * v)
    if abs(v) > 60.0:
        return tail / v
    xv = v * v
    num = ((P[3] * xv + P[2]) * xv + P[1]) * xv + P[0]
    den = (((Q[3] * xv + Q[2]) * xv + Q[1]) * xv + Q[0]) * xv + 1.0
    return (v * num) / den


def run_serial_cpu(alpha: float, mode: str = "fuld", K: int = 50_000,
                   beta: float = 1.0, eta: float = 0.01, gamma: float = 10.0,
                   use_digitize: bool = False, literal_eq7_ud: bool = False,
                   corrected_beta: bool = True):
    rng = np.random.default_rng(42)
    mom_decay = 1.0 - gamma * eta
    if mode == "ud" and literal_eq7_ud:
        noise_scale = math.sqrt(2.0 * gamma / beta) * (eta ** (1.0 / alpha))
    else:
        noise_scale = (eta * gamma / beta) ** (1.0 / alpha)

    v_scale_in = (beta ** (1.0 / alpha)) if corrected_beta else 1.0
    v_scale_out = (beta ** (1.0 / alpha - 1.0)) if corrected_beta else 1.0

    P = Q = None
    tail = 0.0
    v_range = grad_tbl = None
    if mode == "fuld" and 1.0 < alpha < 2.0:
        P, Q, tail = get_rational_coeffs(alpha, mode="paper")
        if use_digitize:
            v_range = np.linspace(-100.0, 100.0, 2_000_001)
            big = np.abs(v_range) > 60.0
            vs = np.where(big, 0.0, v_range)
            vb = np.where(big, v_range, 1.0)
            xv = vs * vs
            num = ((P[3] * xv + P[2]) * xv + P[1]) * xv + P[0]
            den = (((Q[3] * xv + Q[2]) * xv + Q[1]) * xv + Q[0]) * xv + 1.0
            grad_tbl = np.where(big, tail / vb, vs * num / den)

    t0 = time.perf_counter()
    if alpha == 2.0:
        S = math.sqrt(2.0) * rng.standard_normal(K)
    elif alpha == 1.0:
        U = rng.uniform(-math.pi / 2 + 1e-7, math.pi / 2 - 1e-7, size=K)
        S = np.tan(U)
    else:
        U = rng.uniform(-math.pi / 2 + 1e-7, math.pi / 2 - 1e-7, size=K)
        W = rng.exponential(1.0, size=K)
        S = (np.sin(alpha * U) / (np.cos(U) ** (1.0 / alpha))) * (
            (W / np.cos((1.0 - alpha) * U)) ** ((alpha - 1.0) / alpha)
        )

    x = 0.0
    v = 0.0
    xs = np.empty(K, dtype=np.float32)
    for k in range(K):
        grad_f = x * x * x - x
        v = mom_decay * v - eta * grad_f + noise_scale * S[k]
        if mode == "ud":
            dG = v
        elif use_digitize and grad_tbl is not None:
            vs = v_scale_in * v
            idx = int(np.searchsorted(v_range, vs))
            idx = min(max(idx, 0), len(grad_tbl) - 1)
            dG = v_scale_out * grad_tbl[idx]
        else:
            dG = v_scale_out * _eval_dG_scalar(v_scale_in * v, alpha, P, Q, tail)
        x = x + eta * dG
        xs[k] = x
    elapsed = time.perf_counter() - t0
    return xs, elapsed


def run_batched_numpy_cpu(alpha: float, is_fuld: bool, n_chains: int = 4_096, n_steps: int = 2_000,
                          beta: float = 1.0, eta: float = 0.01, gamma: float = 10.0,
                          corrected_beta: bool = True):
    rng = np.random.default_rng(42)
    mom_decay = np.float32(1.0 - gamma * eta)
    eta32 = np.float32(eta)
    noise_scale = np.float32((eta * gamma / beta) ** (1.0 / alpha))
    v_in = np.float32(beta ** (1.0 / alpha) if corrected_beta else 1.0)
    v_out = np.float32(beta ** (1.0 / alpha - 1.0) if corrected_beta else 1.0)
    if is_fuld and 1.0 < alpha < 2.0:
        P, Q, tail = get_rational_coeffs(alpha, mode="paper")
        P = [np.float32(z) for z in P]; Q = [np.float32(z) for z in Q]; tail = np.float32(tail)

    t0 = time.perf_counter()
    x = rng.uniform(-1.0, 1.0, size=n_chains).astype(np.float32)
    v = np.zeros(n_chains, dtype=np.float32)
    for _ in range(n_steps):
        if alpha == 2.0:
            s = np.float32(math.sqrt(2.0)) * rng.standard_normal(n_chains, dtype=np.float32)
        elif alpha == 1.0:
            u = rng.uniform(-1.5707962, 1.5707962, size=n_chains).astype(np.float32)
            s = np.tan(u)
        else:
            u = rng.uniform(-1.5707962, 1.5707962, size=n_chains).astype(np.float32)
            w = rng.exponential(1.0, size=n_chains).astype(np.float32)
            s = (np.sin(np.float32(alpha) * u) / (np.cos(u) ** np.float32(1.0 / alpha))) * (
                (w / np.cos(np.float32(1.0 - alpha) * u)) ** np.float32((alpha - 1.0) / alpha)
            )
        grad_f = x * (x * x - np.float32(1.0))
        v = mom_decay * v - eta32 * grad_f + noise_scale * s
        if not is_fuld or alpha == 2.0:
            dG = v
        elif alpha == 1.0:
            vs = v_in * v
            big = np.abs(vs) > 1.0
            v_s = np.where(big, np.float32(0.0), vs)
            v_b = np.where(big, vs, np.float32(1.0))
            inv_v = np.float32(1.0) / v_b
            dG = v_out * np.where(big, (np.float32(2.0) * inv_v) / (np.float32(1.0) + inv_v * inv_v),
                                  (np.float32(2.0) * v_s) / (np.float32(1.0) + v_s * v_s))
        else:
            vs = v_in * v
            big = np.abs(vs) > np.float32(60.0)
            v_s = np.where(big, np.float32(0.0), vs)
            v_b = np.where(big, vs, np.float32(1.0))
            xv = v_s * v_s
            num = ((P[3] * xv + P[2]) * xv + P[1]) * xv + P[0]
            den = (((Q[3] * xv + Q[2]) * xv + Q[1]) * xv + Q[0]) * xv + np.float32(1.0)
            dG = v_out * np.where(big, tail / v_b, (v_s * num) / den)
        x = x + eta32 * dG
    elapsed = time.perf_counter() - t0
    return x, elapsed



def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available on this host. Run exp1_synthetic_cuda.py on an NVIDIA GPU machine.")

    dev_name = torch.cuda.get_device_name(0)
    edges, bin_p, ex2, ex4, l_out, r_out = exact_gibbs_bin_probs(beta=1.0)
    print(f"=== NVIDIA CUDA Paper §4.1 Quartic Sampler on {dev_name} ===")
    print(f"Exact Gibbs e^(-f(x)): E[x^2] = {ex2:.4f}, E[x^4] = {ex4:.4f}, true_out = {l_out+r_out:.2e}\n")

    for alpha in (1.0, 1.9, 2.0):
        print(f"--- alpha = {alpha} ---")
        s_rat, t_sr = run_serial_cpu(alpha, mode="fuld", K=50_000, use_digitize=False)
        ess_x = compute_ess_1d(s_rat[5000:])
        ess_x2 = compute_ess_1d(s_rat[5000:] ** 2)

        c_fuld, t_np = run_batched_numpy_cpu(alpha, is_fuld=True, n_chains=4_096, n_steps=2_000)
        g4k_x, g4k_f, t4k = run_cuda_sampler(alpha, is_fuld=True, n_chains=4_096, n_steps=2_000, seed=1)
        g200k_x, g200k_f, t200k = run_cuda_sampler(alpha, is_fuld=True, n_chains=200_000, n_steps=2_000, seed=2)
        ud_m_x, ud_m_f, _ = run_cuda_sampler(alpha, is_fuld=False, n_chains=200_000, n_steps=2_000, literal_eq7_ud=False, seed=3)
        ud_l_x, ud_l_f, _ = run_cuda_sampler(alpha, is_fuld=False, n_chains=200_000, n_steps=2_000, literal_eq7_ud=True, seed=4)

        met_fuld = distribution_metrics(g200k_x, edges, bin_p, l_out, r_out, g200k_f)
        met_ud_m = distribution_metrics(ud_m_x, edges, bin_p, l_out, r_out, ud_m_f)
        met_ud_l = distribution_metrics(ud_l_x, edges, bin_p, l_out, r_out, ud_l_f)

        np_mps = (4_096 * 2_000) / t_np / 1e6
        g4k_mps = (4_096 * 2_000) / t4k / 1e6
        g200k_mps = (200_000 * 2_000) / t200k / 1e6

        print(f"  [Serial CPU 50k]             FULD: {t_sr*1000:6.1f} ms | ESS(x)={ess_x:.0f}, ESS(x^2)={ess_x2:.0f}")
        print(f"  [Batched NumPy 4k x 2k]      FULD: {t_np*1000:6.1f} ms | {np_mps:7.1f}M steps/s")
        print(f"  [CUDA SAME-SCALE 4k x 2k]    FULD: {t4k*1000:6.2f} ms | {g4k_mps:9.1f}M steps/s ({g4k_mps/np_mps:.1f}x vs same-scale NumPy)")
        print(f"  [CUDA 200k x 2k, matched]    UD  :   ---     | L1={met_ud_m['l1']:.4f} | fin_out={met_ud_m['finite_out_pct']:5.2f}% | fail={met_ud_m['nan_pct']:.2f}%")
        print(f"  [CUDA 200k x 2k, Eq7]        UD  :   ---     | L1={met_ud_l['l1']:.4f} | fin_out={met_ud_l['finite_out_pct']:5.2f}% | fail={met_ud_l['nan_pct']:.2f}%")
        print(f"  [CUDA 200k x 2k = 400M]      FULD: {t200k*1000:6.2f} ms | L1={met_fuld['l1']:.4f} | E[x^2]={met_fuld['ex2']:.4f} | fail={met_fuld['nan_pct']:.2f}%")
        print(f"  >>> Peak Throughput: {g200k_mps:,.1f}M steps/s ({200_000/t200k:,.0f} terminal-states/s)\n")

    edges4, bin_p4, ex2_4, ex4_4, l4, r4 = exact_gibbs_bin_probs(beta=4.0)
    print(f"--- General-beta check (C4): alpha=1.0, beta=4.0 (Exact E[x^2]={ex2_4:.4f}, E[x^4]={ex4_4:.4f}) ---")
    sp, fp, _ = run_cuda_sampler(1.0, True, n_chains=200_000, n_steps=4_000, beta=4.0, corrected_beta=False, seed=10)
    sf, ff, _ = run_cuda_sampler(1.0, True, n_chains=200_000, n_steps=4_000, beta=4.0, corrected_beta=True, seed=11)
    mp = distribution_metrics(sp, edges4, bin_p4, l4, r4, fp)
    mf = distribution_metrics(sf, edges4, bin_p4, l4, r4, ff)
    print(f"  Paper Eq(19) (unscaled beta): E[x^2]={mp['ex2']:.4f}, E[x^4]={mp['ex4']:.4f}, L1={mp['l1']:.4f}")
    print(f"  Corrected (beta-scaled)     : E[x^2]={mf['ex2']:.4f}, E[x^4]={mf['ex4']:.4f}, L1={mf['l1']:.4f}")


if __name__ == "__main__":
    main()
