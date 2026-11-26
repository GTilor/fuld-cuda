"""Pole-free degree-(3,4) rational approximation of fractional drift ∇G_α(v) and pure-PyTorch baseline.

Highlights:
  - Strictly pole-free denominator Q(x) >= 1 for all x >= 0 (q_k >= 0).
  - Exact C^0 continuity splice at |v| = 60 to analytical heavy-tail asymptote c_tail / v.
  - Verified max_abs_err stored per cached entry and enforced on cache hits.
  - Overflow-safe pre-masked evaluation (eval_dG_torch) and FastFULDPyTorch baseline.
"""

from __future__ import annotations
import math
from typing import Iterable, Tuple

import numpy as np
import torch
from torch.optim.optimizer import Optimizer

V_CUT = 60.0
X_CUT = V_CUT * V_CUT  # 3600.0

# Verified strictly pole-free (q_k >= 0 -> Q(x) >= 1), C^0-continuous-at-|v|=60 rational fits.
# Format: (mode, float(alp)) -> (P, Q, tail_coef, verified_max_abs_err)
RATIONAL_COEFFS: dict[tuple[str, float], tuple[tuple[float, ...], tuple[float, ...], float, float]] = {
    ("author", 1.75): (
        (0.510803348, 0.006681404, 0.003923941, 0.001019664),
        (0.095612585, 0.033643068, 0.000807786, 0.001298915),
        (1.0 + 1.75) / (2.0 * 1.75),
        2.0e-4,
    ),
    ("paper", 1.75): (
        (1.106722776, 0.007812274, 0.003280786, 0.000510322),
        (0.058361089, 0.012713271, 0.000210765, 0.000185844),
        1.0 + 1.75,
        5.5e-4,
    ),
    ("paper", 1.82): (
        (1.074401927, -0.013313805, 0.001823239, 0.000306500),
        (0.022801801, 0.007114840, 0.000000000, 0.000108867),
        1.0 + 1.82,
        2.0e-3,
    ),
    ("paper", 1.9): (
        (1.054288138, -0.031095957, 0.001139987, 0.000175458),
        (0.000000000, 0.001421415, 0.000000000, 0.000060611),
        1.0 + 1.9,
        8.6e-3,
    ),
}


def _check_hyperparams(alp: float, lr: float, gam: float, init_mom_std: float = 0.0):
    if not (math.isfinite(lr) and lr >= 0.0):
        raise ValueError(f"lr must be finite and >= 0, got {lr}")
    if not (math.isfinite(gam) and gam >= 0.0):
        raise ValueError(f"gam must be finite and >= 0, got {gam}")
    if not (math.isfinite(alp) and 1.0 <= alp <= 2.0):
        raise ValueError(f"alp must be finite and in [1.0, 2.0], got {alp}")
    if not (math.isfinite(init_mom_std) and init_mom_std >= 0.0):
        raise ValueError(f"init_mom_std must be finite and >= 0, got {init_mom_std}")


def _validate_rational(
    p: Tuple[float, ...],
    q: Tuple[float, ...],
    tail_coef: float,
    v_ref: np.ndarray,
    y_ref: np.ndarray,
    max_abs_err: float = 1e-2,
) -> Tuple[bool, float, str]:
    """Verify denominator positivity, positive output on (0, V_CUT], C^0 splice, and accuracy."""
    if not (all(np.isfinite(p)) and all(np.isfinite(q))):
        return False, float("inf"), "non-finite coefficients"

    poly_q = [q[3], q[2], q[1], q[0], 1.0]
    while len(poly_q) > 1 and poly_q[0] == 0.0:
        poly_q.pop(0)
    if len(poly_q) > 1:
        roots = np.roots(poly_q)
        if any(abs(rt.imag) < 1e-8 and rt.real >= -1e-9 for rt in roots):
            return False, float("inf"), f"denominator has non-negative real root(s): {roots}"

    x_check = np.linspace(0.0, X_CUT, 20001)
    den_check = (((q[3] * x_check + q[2]) * x_check + q[1]) * x_check + q[0]) * x_check + 1.0
    if float(np.min(den_check)) < 0.5:
        return False, float("inf"), f"denominator too close to zero: min_den={float(np.min(den_check)):.4f}"

    xr = v_ref * v_ref
    num_r = ((p[3] * xr + p[2]) * xr + p[1]) * xr + p[0]
    den_r = (((q[3] * xr + q[2]) * xr + q[1]) * xr + q[0]) * xr + 1.0
    y_pred = v_ref * num_r / den_r
    if np.any(y_pred <= 0.0):
        return False, float("inf"), f"non-positive output on (0, {V_CUT}]: min={float(np.min(y_pred)):.4e}"

    err = float(np.max(np.abs(y_pred - y_ref)))
    if err > max_abs_err:
        return False, err, f"max_abs_err={err:.3e} exceeds tolerance {max_abs_err:.3e}"

    num_c = ((p[3] * X_CUT + p[2]) * X_CUT + p[1]) * X_CUT + p[0]
    den_c = (((q[3] * X_CUT + q[2]) * X_CUT + q[1]) * X_CUT + q[0]) * X_CUT + 1.0
    jump = abs(V_CUT * num_c / den_c - tail_coef / V_CUT)
    if jump > 1e-5:
        return False, err, f"discontinuity at |v|={V_CUT}: jump={jump:.3e}"

    return True, err, "ok"


def get_rational_coeffs(
    alp: float,
    mode: str = "author",
    max_abs_err: float = 1e-2,
) -> Tuple[Tuple[float, ...], Tuple[float, ...], float]:
    if not (math.isfinite(max_abs_err) and max_abs_err > 0.0):
        raise ValueError(f"max_abs_err must be finite and > 0, got {max_abs_err}")
    alp_f = float(alp)
    if not (math.isfinite(alp_f) and 1.0 < alp_f < 2.0):
        raise ValueError(f"get_rational_coeffs requires finite 1 < alp < 2, got {alp_f}")
    if mode not in ("author", "paper"):
        raise ValueError(f"Unknown mode: {mode}")

    key = (mode, alp_f)
    if key in RATIONAL_COEFFS:
        p_c, q_c, tail_c, cached_err = RATIONAL_COEFFS[key]
        if cached_err > max_abs_err:
            raise ValueError(
                f"Cached degree-(3,4) rational fit for mode={mode}, alp={alp_f} has "
                f"verified max_abs_err={cached_err:.3e} > requested tolerance {max_abs_err:.3e}"
            )
        return p_c, q_c, tail_c

    from scipy.interpolate import CubicSpline
    from scipy.optimize import least_squares
    from scipy.stats import levy_stable

    eps = 1e-4
    v_pos = np.unique(np.concatenate([
        np.linspace(0.0, 6.0, 501),
        np.linspace(6.0, 22.0, 301),
        np.linspace(22.0, V_CUT + 5.0, 201),
    ]))
    if mode == "author":
        y = alp_f * v_pos
        g_pos = -(levy_stable.logpdf(y + eps, alp_f, 0.0, scale=1.0)
                  - levy_stable.logpdf(y - eps, alp_f, 0.0, scale=1.0)) / (4.0 * eps)
        tail_coef = (1.0 + alp_f) / (2.0 * alp_f)
    else:
        sc = (1.0 / alp_f) ** (1.0 / alp_f)
        g_pos = -(levy_stable.logpdf(v_pos + eps, alp_f, 0.0, scale=sc)
                  - levy_stable.logpdf(v_pos - eps, alp_f, 0.0, scale=sc)) / (2.0 * eps)
        tail_coef = 1.0 + alp_f
    g_pos[0] = 0.0

    cs = CubicSpline(
        np.concatenate([-v_pos[:0:-1], v_pos]),
        np.concatenate([-g_pos[:0:-1], g_pos]),
        bc_type="natural",
    )
    v_fit = np.unique(np.concatenate([np.linspace(0.01, 10.0, 1500), np.linspace(10.0, V_CUT, 1500)]))
    y_fit = cs(v_fit)
    x = v_fit * v_fit

    # Independent verification points (directly from scipy, NOT on spline knot grid)
    v_ver = np.array([0.05, 0.23, 0.77, 1.31, 2.45, 4.8, 9.5, 18.0, 35.0, 55.0, 59.9])
    if mode == "author":
        yv = alp_f * v_ver
        y_ver = -(levy_stable.logpdf(yv + eps, alp_f, 0.0, scale=1.0)
                  - levy_stable.logpdf(yv - eps, alp_f, 0.0, scale=1.0)) / (4.0 * eps)
    else:
        sc = (1.0 / alp_f) ** (1.0 / alp_f)
        y_ver = -(levy_stable.logpdf(v_ver + eps, alp_f, 0.0, scale=sc)
                  - levy_stable.logpdf(v_ver - eps, alp_f, 0.0, scale=sc)) / (2.0 * eps)

    def unpack(c: np.ndarray) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        p0, p1, p2 = float(c[0]), float(c[1]), float(c[2])
        q0, q1, q2, q3 = float(c[3]), float(c[4]), float(c[5]), float(c[6])
        Q_cut = 1.0 + X_CUT * (q0 + X_CUT * (q1 + X_CUT * (q2 + X_CUT * q3)))
        p3 = ((tail_coef / X_CUT) * Q_cut - (p0 + X_CUT * (p1 + X_CUT * p2))) / (X_CUT ** 3)
        return (p0, p1, p2, float(p3)), (q0, q1, q2, q3)

    def eval_rat(c: np.ndarray) -> np.ndarray:
        p, q = unpack(c)
        num = ((p[3] * x + p[2]) * x + p[1]) * x + p[0]
        den = (((q[3] * x + q[2]) * x + q[1]) * x + q[0]) * x + 1.0
        return v_fit * num / den

    lb = np.array([-np.inf, -np.inf, -np.inf, 0.0, 0.0, 0.0, 1e-12])
    ub = np.full(7, np.inf)
    best = None
    for init_q in (0.05, 0.005, 0.5):
        c0 = np.array([1.0, 0.0, 0.0, init_q, init_q * 0.1, init_q * 0.01, init_q * 0.001])
        r = least_squares(lambda c: eval_rat(c) - y_fit, c0, bounds=(lb, ub), method="trf", max_nfev=25000)
        if not r.success:
            continue
        p, q = unpack(r.x)
        err = float(np.max(np.abs(eval_rat(r.x) - y_fit)))
        if best is None or err < best[0]:
            best = (err, p, q)

    if best is None:
        raise ValueError(f"Rational fit failed to converge for mode={mode}, alp={alp_f}")

    _, p_best, q_best = best
    ok_grid, err_g, reason_g = _validate_rational(p_best, q_best, tail_coef, v_fit, y_fit, max_abs_err=max_abs_err)
    ok_ind, err_i, reason_i = _validate_rational(p_best, q_best, tail_coef, v_ver, y_ver, max_abs_err=max_abs_err)
    if not (ok_grid and ok_ind):
        raise ValueError(
            f"Refusing to cache unverified degree-(3,4) rational fit for mode={mode}, alp={alp_f}: "
            f"grid=({reason_g}), independent=({reason_i})."
        )

    verified_err = max(err_g, err_i)
    RATIONAL_COEFFS[key] = (p_best, q_best, tail_coef, verified_err)
    return p_best, q_best, tail_coef


def eval_dG_torch(v: torch.Tensor, alp: float, mode: str = "author") -> torch.Tensor:
    """Overflow-safe, FP16-safe pure PyTorch evaluation of ∇G_α(v) on any device."""
    orig_dtype = v.dtype
    vf = v.float() if orig_dtype in (torch.float16, torch.bfloat16) else v

    if alp == 2.0:
        out = vf
    elif alp == 1.0:
        c = 1.0 if mode == "author" else 2.0
        big = vf.abs() > 1.0
        v_small = torch.where(big, torch.zeros_like(vf), vf)
        v_big = torch.where(big, vf, torch.ones_like(vf))
        inv_v = 1.0 / v_big
        out_small = (c * v_small) / (v_small * v_small + 1.0)
        out_big = (c * inv_v) / (1.0 + inv_v * inv_v)
        out = torch.where(big, out_big, out_small)
    else:
        P, Q, tail_coef = get_rational_coeffs(alp, mode)
        big = vf.abs() > V_CUT
        v_small = torch.where(big, torch.zeros_like(vf), vf)
        v_big = torch.where(big, vf, torch.ones_like(vf))
        x = v_small * v_small
        num = ((P[3] * x + P[2]) * x + P[1]) * x + P[0]
        den = (((Q[3] * x + Q[2]) * x + Q[1]) * x + Q[0]) * x + 1.0
        out = torch.where(big, tail_coef / v_big, (v_small * num) / den)

    return out.to(orig_dtype) if orig_dtype != out.dtype else out


class FastFULDPyTorch(Optimizer):
    """Tier 1: Zero-LUT pure PyTorch drop-in replacement for SGD_fm."""

    def __init__(self, params: Iterable[torch.Tensor], alp: float = 1.75, lr: float = 0.1,
                 gam: float = 0.1, mode: str = "author", init_mom_std: float = 0.001):
        _check_hyperparams(alp, lr, gam, init_mom_std)
        if mode not in ("author", "paper"):
            raise ValueError(f"Unknown mode: {mode}")
        defaults = dict(alp=float(alp), lr=float(lr), gam=float(gam))
        super().__init__(params, defaults)
        self.mode = mode
        self.init_mom_std = float(init_mom_std)
        for group in self.param_groups:
            _check_hyperparams(group["alp"], group["lr"], group["gam"])
            if 1.0 < group["alp"] < 2.0:
                get_rational_coeffs(group["alp"], mode)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        with torch.no_grad():
            for group in self.param_groups:
                eta = float(group["lr"])
                gam = float(group["gam"])
                alp = float(group["alp"])
                _check_hyperparams(alp, eta, gam)
                mom_decay = 1.0 - eta * gam
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum"] = self.init_mom_std * torch.randn_like(p)
                    v = state["momentum"]
                    v.mul_(mom_decay).add_(p.grad, alpha=-eta)
                    dG = eval_dG_torch(v, alp, self.mode)
                    p.add_(dG, alpha=eta)
        return loss
