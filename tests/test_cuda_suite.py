"""Test suite for NVIDIA CUDA + Triton FULD suite (pytest-compliant with real pytest.skip on missing GPU).

Covers EVERY Critical & Major finding from gpt-6.2-sol's NVIDIA review:
  - Cross-parameter swapped shared gradients (`a.grad, b.grad = b.grad, a.grad`) in BOTH fused
    and partial `grad=None` fallback paths!
  - Same-param transposed grad under BOTH `fuse_zero_grad=True` AND `fuse_zero_grad=False`
    (verifying preserved `.grad` is NOT overwritten!).
  - ACID atomic `load_state_dict()`: throwing post-hook rolls back `lr`, `mode`, `flat_v` and
    aliasing; `NaN`-injecting pre-hook is caught and rolled back; wrong-shape same-`numel`
    momentum rejected; missing momentum resets to 0.
  - Pre-existing `.grad` preserved at `__init__`, unused param stays `None` (zero drift on step 1),
    weight-tied duplicate parameters rejected cleanly.
  - Peak-adaptive `exact_gibbs_bin_probs` verified at `beta = 1e-6`, `1.0`, `1e6`, shifted
    `range_lim = 3.002`, AND exact integration-by-parts identity `beta * (E[X^4] - E[X^2]) = 1`!
  - Separate CUDA C++ (`float4` + scalar fallback + non-finite injection) and Triton tests
    using real `pytest.skip(...)` when unavailable.
"""

from __future__ import annotations
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from fuld_cuda import FastFULDCUDA, triton_available
from experiments.exp1_quartic_sampler import distribution_metrics, exact_gibbs_bin_probs


def _skip(reason: str):
    try:
        import pytest
        pytest.skip(reason)
    except ImportError:
        raise _LocalSkip(reason)


class _LocalSkip(Exception):
    pass


def _run_optimizer_contracts(device: str, backend: str):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)).to(device)
    opt = FastFULDCUDA(m.parameters(), alp=1.75, lr=0.1, gam=0.1, mode="author", init_mom_std=0.01, backend=backend)
    x = torch.randn(4, 8, device=device)
    y = torch.tensor([0, 1, 2, 3], device=device)

    # 0. Init preserves pre-existing .grad AND leaves None grads as None (unused param doesn't drift on step 1!)
    pa0 = nn.Parameter(torch.zeros(4, device=device))
    pb0 = nn.Parameter(torch.zeros(4, device=device))
    pa0.grad = torch.ones(4, device=device)
    opt0 = FastFULDCUDA([pa0, pb0], alp=2.0, lr=0.1, gam=0.0, init_mom_std=0.0, backend=backend)
    opt0.flat_v.fill_(1.0)
    assert pb0.grad is None
    opt0.step()
    assert torch.allclose(pa0.data, torch.full((4,), 0.09, device=device), atol=1e-6)  # v=1-0.1=0.9 -> p=0.09
    assert torch.equal(pb0.data, torch.zeros(4, device=device)), "Unused param drifted on step 1!"

    # 0b. Weight-tied duplicate parameters rejected cleanly
    pt = nn.Parameter(torch.ones(4, device=device))
    pt_alias = nn.Parameter(pt.data)
    try:
        FastFULDCUDA([pt, pt_alias], backend=backend)
        raise AssertionError("Expected ValueError for weight-tied parameters")
    except ValueError:
        pass

    # 1. Consecutive state_dict() #1 -> step -> state_dict() #2
    sd1 = opt.state_dict()
    v1_ref = opt.flat_v[:opt.total_params].clone()
    F.cross_entropy(m(x), y).backward()
    opt.step()
    sd2 = opt.state_dict()
    v2_ref = opt.flat_v[:opt.total_params].clone()
    assert not torch.allclose(v1_ref, v2_ref)
    assert torch.allclose(sd1["state"][0]["momentum"].view(-1), v1_ref[:m[0].weight.numel()])
    assert torch.allclose(sd2["state"][0]["momentum"].view(-1), v2_ref[:m[0].weight.numel()])

    # 2. ACID atomic load_state_dict(): (a) throwing post-hook rolls back EVERYTHING (incl. non-param state["global"]["momentum"]!)
    opt.state["global"] = {"tag": 42, "momentum": torch.tensor([9.0], device=device)}
    good_sd = opt.state_dict()
    good_sd["param_groups"][0]["lr"] = 0.25
    good_sd["fuld_meta"]["mode"] = "paper"
    v_before = opt.flat_v.clone()
    lr_before = opt.param_groups[0]["lr"]
    mode_before = opt.mode

    def bad_post_hook(_opt):
        raise RuntimeError("boom in post-hook")

    h_post = opt.register_load_state_dict_post_hook(bad_post_hook)
    try:
        opt.load_state_dict(good_sd)
        raise AssertionError("Expected RuntimeError from post-hook")
    except RuntimeError:
        pass
    finally:
        h_post.remove()
    assert opt.mode == mode_before and opt.param_groups[0]["lr"] == lr_before
    assert torch.equal(opt.flat_v, v_before)
    assert opt.state[m[0].weight]["momentum"].data_ptr() == opt.flat_v.data_ptr()
    assert opt.state.get("global", {}).get("tag") == 42
    assert torch.equal(opt.state.get("global", {}).get("momentum"), torch.tensor([9.0], device=device)), "Non-param state['global']['momentum'] lost on rollback!"

    # 2b. ACID atomic load_state_dict(): (b) NaN-injecting pre-hook (lr AND momentum) caught & rolled back!
    def bad_pre_hook_lr(_opt, sd):
        sd = dict(sd)
        sd["param_groups"] = [dict(sd["param_groups"][0], lr=float("nan"))]
        return sd

    h_pre = opt.register_load_state_dict_pre_hook(bad_pre_hook_lr)
    try:
        opt.load_state_dict(good_sd)
        raise AssertionError("Expected ValueError from NaN-injecting pre-hook")
    except ValueError:
        pass
    finally:
        h_pre.remove()
    assert opt.mode == mode_before and opt.param_groups[0]["lr"] == lr_before
    assert torch.equal(opt.flat_v, v_before)

    # Same-shape NaN momentum injected by pre-hook MUST be rejected!
    def bad_pre_hook_mom(_opt, sd):
        sd = dict(sd)
        sd["state"] = {k: dict(v) if isinstance(v, dict) else v for k, v in sd["state"].items()}
        sd["state"][0]["momentum"] = torch.full_like(sd["state"][0]["momentum"], float("nan"))
        return sd

    h_pre_m = opt.register_load_state_dict_pre_hook(bad_pre_hook_mom)
    try:
        opt.load_state_dict(good_sd)
        raise AssertionError("Expected ValueError for NaN momentum tensor")
    except ValueError:
        pass
    finally:
        h_pre_m.remove()
    assert torch.equal(opt.flat_v, v_before) and opt.state.get("global", {}).get("tag") == 42

    # Pre-hook modifying fuld_meta ("mode" & "linear_scale") MUST take effect!
    def meta_pre_hook(_opt, sd):
        sd = dict(sd)
        sd["fuld_meta"] = {"mode": "paper", "linear_scale": 0.5}
        return sd

    h_pre_meta = opt.register_load_state_dict_pre_hook(meta_pre_hook)
    try:
        opt.load_state_dict(sd2)
    finally:
        h_pre_meta.remove()
    assert opt.mode == "paper" and opt.linear_scale == 0.5
    opt.load_state_dict(sd2)  # restore original author / linear_scale=None
    assert opt.mode == "author" and opt.linear_scale is None

    # 2c. Wrong-shape same-numel momentum rejected, missing momentum resets to 0, & FP32 overflow rejected
    bad_shape_sd = opt.state_dict()
    bad_shape_sd["state"][0]["momentum"] = bad_shape_sd["state"][0]["momentum"].view(-1)
    try:
        opt.load_state_dict(bad_shape_sd)
        raise AssertionError("Expected ValueError for wrong-shape same-numel momentum")
    except ValueError:
        pass
    assert torch.equal(opt.flat_v, v_before)

    # Missing momentum in checkpoint resets flat_v to 0 while keeping aliasing intact
    no_mom_sd = opt.state_dict()
    for st in no_mom_sd["state"].values():
        st.pop("momentum", None)
    opt.load_state_dict(no_mom_sd)
    assert torch.equal(opt.flat_v[:opt.total_params], torch.zeros(opt.total_params, device=device))
    assert opt.state[m[0].weight]["momentum"].data_ptr() == opt.flat_v.data_ptr()
    # Restore sd2 cleanly and verify round-trip
    opt.load_state_dict(sd2)
    assert torch.allclose(opt.flat_v[:opt.total_params], v2_ref)
    assert opt.state[m[0].weight]["momentum"].data_ptr() == opt.flat_v.data_ptr()

    # External param shape mutation before load_state_dict fails cleanly AND rolls back without crashing
    p_mut = nn.Parameter(torch.zeros(2, device=device))
    opt_mut = FastFULDCUDA([p_mut], alp=2.0, lr=0.1, gam=0.0, init_mom_std=0.0, backend=backend)
    sd_mut = opt_mut.state_dict()
    p_mut.data = torch.zeros(3, device=device)
    try:
        opt_mut.load_state_dict(sd_mut)
        raise AssertionError("Expected ValueError for mutated param shape")
    except ValueError:
        pass

    # FP32 overflow hyperparameter rejected across ALL backends
    try:
        FastFULDCUDA([nn.Parameter(torch.zeros(4, device=device))], lr=1e100, backend=backend)
        raise AssertionError("Expected ValueError for FP32-overflowing lr=1e100")
    except ValueError:
        pass

    # 3. CRITICAL #1: Cross-parameter swapped shared gradients (`a.grad, b.grad = b.grad, a.grad`)!
    for include_none in (False, True):
        qa = nn.Parameter(torch.zeros(4, device=device))
        qb = nn.Parameter(torch.zeros(4, device=device))
        plist = [qa, qb, nn.Parameter(torch.zeros(4, device=device))] if include_none else [qa, qb]
        oq = FastFULDCUDA(plist, alp=2.0, lr=0.1, gam=0.0, init_mom_std=0.0, fuse_zero_grad=True, backend=backend)
        oq.zero_grad(set_to_none=False)
        with torch.no_grad():
            qa.grad.fill_(1.0)
            qb.grad.fill_(3.0)
        qa.grad, qb.grad = qb.grad, qa.grad  # swap views sharing flat_g!
        if include_none:
            plist[2].grad = None  # trigger per-param fallback path!
        oq.step()
        assert torch.allclose(qa.data, torch.full((4,), -0.03, device=device), atol=1e-6), f"swapped qa wrong (none={include_none}): {qa.data}"
        assert torch.allclose(qb.data, torch.full((4,), -0.01, device=device), atol=1e-6), f"swapped qb wrong (none={include_none}): {qb.data}"

    # 3b. Cross-slice alias with unused owner (`a.grad = c.grad; c.grad = None`) must still zero `a.grad`!
    xa, xc = nn.Parameter(torch.zeros(4, device=device)), nn.Parameter(torch.zeros(4, device=device))
    ox = FastFULDCUDA([xa, xc], alp=2.0, lr=0.1, gam=0.0, init_mom_std=0.0, fuse_zero_grad=True, backend=backend)
    ox.zero_grad(set_to_none=False)
    with torch.no_grad():
        xc.grad.fill_(5.0)
    xa.grad = xc.grad
    xc.grad = None
    ox.step()
    assert torch.allclose(xa.data, torch.full((4,), -0.05, device=device), atol=1e-6)
    assert torch.equal(xa.grad, torch.zeros(4, device=device)), f"Cross-slice grad not zeroed: {xa.grad}"

    # 3c. R2 CRITICAL #1: Grad aliasing weight (`p.grad = p.detach()`) or momentum (`p.grad = flat_v`)
    # MUST NOT zero weights or momentum on either fused or fallback path!
    for include_none in (False, True):
        pw = nn.Parameter(torch.ones(4, device=device))
        plist = [pw, nn.Parameter(torch.zeros(4, device=device))] if include_none else [pw]
        ow = FastFULDCUDA(plist, alp=2.0, lr=0.1, gam=0.0, init_mom_std=0.0, fuse_zero_grad=True, backend=backend)
        pw.grad = pw.detach()  # shares flat_p storage!
        ow.step()
        assert torch.allclose(pw.data, torch.full((4,), 0.99, device=device), atol=1e-6), f"Weight clobbered (none={include_none}): {pw.data}"

        pv = nn.Parameter(torch.ones(4, device=device))
        plist2 = [pv, nn.Parameter(torch.zeros(4, device=device))] if include_none else [pv]
        ov = FastFULDCUDA(plist2, alp=2.0, lr=0.1, gam=0.0, init_mom_std=0.0, fuse_zero_grad=True, backend=backend)
        with torch.no_grad():
            ov.flat_v[:4].fill_(1.0)
        pv.grad = ov.flat_v[:4]  # shares flat_v storage!
        ov.step()
        # v_new = 1.0 - 0.1*1.0 = 0.9; p_new = 1.0 + 0.1*0.9 = 1.09
        assert torch.allclose(ov.flat_v[:4], torch.full((4,), 0.9, device=device), atol=1e-6), f"Momentum clobbered (none={include_none}): {ov.flat_v[:4]}"
        assert torch.allclose(pv.data, torch.full((4,), 1.09, device=device), atol=1e-6)

        # R3 DLPack-rewrapped offset slice of second param (+16 bytes into flat_p / flat_v)!
        pd1, pd2 = nn.Parameter(torch.ones(4, device=device)), nn.Parameter(torch.ones(4, device=device))
        plist_dl = [pd1, pd2, nn.Parameter(torch.zeros(4, device=device))] if include_none else [pd1, pd2]
        odl = FastFULDCUDA(plist_dl, alp=2.0, lr=0.1, gam=0.0, init_mom_std=0.0, fuse_zero_grad=True, backend=backend)
        pd1.grad = torch.zeros(4, device=device)
        pd2.grad = torch.from_dlpack(pd2.detach())  # storage base shifted +16 bytes from flat_p!
        odl.step()
        assert torch.allclose(pd2.data, torch.full((4,), 0.99, device=device), atol=1e-6), f"DLPack weight clobbered (none={include_none}): {pd2.data}"

        with torch.no_grad():
            odl.flat_v[4:8].fill_(1.0)
        pd1.grad = torch.zeros(4, device=device)
        pd2.grad = torch.from_dlpack(odl.flat_v[4:8])  # storage base shifted +16 bytes from flat_v!
        odl.step()
        assert torch.allclose(odl.flat_v[4:8], torch.full((4,), 0.9, device=device), atol=1e-6), f"DLPack momentum clobbered (none={include_none}): {odl.flat_v[4:8]}"

    # 4. Same-param transposed grad sharing flat_g: BOTH fuse_zero_grad=True AND fuse_zero_grad=False!
    for fz in (True, False):
        p_sq = nn.Parameter(torch.zeros(2, 2, device=device))
        opt_sq = FastFULDCUDA([p_sq], alp=2.0, lr=0.1, gam=0.0, init_mom_std=0.0, fuse_zero_grad=fz, backend=backend)
        opt_sq.zero_grad(set_to_none=False)
        with torch.no_grad():
            p_sq.grad.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device))
        p_sq.grad = p_sq.grad.t()  # [[1,3],[2,4]] sharing flat_g!
        opt_sq.step()
        expected_sq = torch.tensor([[-0.01, -0.03], [-0.02, -0.04]], device=device)
        assert torch.allclose(p_sq.data, expected_sq, atol=1e-6), f"Transposed grad failed (fz={fz}): {p_sq.data}"
        if fz:
            assert torch.equal(p_sq.grad, torch.zeros(2, 2, device=device))
        else:
            # Preserved .grad MUST still equal [[1,3],[2,4]], NOT [[1,2],[3,4]]!
            assert torch.equal(p_sq.grad, torch.tensor([[1.0, 3.0], [2.0, 4.0]], device=device)), f"Preserved transposed grad corrupted: {p_sq.grad}"

    # 5. Mid-run freeze (BOTH flat_g-bound AND external stale grad!) + create_graph=True
    p_frz = nn.Parameter(torch.zeros(4, device=device))
    opt_frz = FastFULDCUDA([p_frz], alp=2.0, lr=0.1, gam=0.0, init_mom_std=0.0, fuse_zero_grad=True, backend=backend)
    opt_frz.zero_grad(set_to_none=False)
    opt_frz.flat_v.fill_(1.0)
    p_frz.requires_grad_(False)
    opt_frz.step()
    assert torch.equal(p_frz.data, torch.zeros(4, device=device)) and p_frz.grad is None

    p_frz_ext = nn.Parameter(torch.ones(4, device=device))
    opt_frz_ext = FastFULDCUDA([p_frz_ext], alp=2.0, lr=0.1, gam=0.0, init_mom_std=0.0, fuse_zero_grad=True, backend=backend)
    opt_frz_ext.flat_v.fill_(1.0)
    p_frz_ext.grad = torch.ones(4, device=device)  # external stale grad!
    p_frz_ext.requires_grad_(False)
    opt_frz_ext.step()
    assert torch.equal(p_frz_ext.data, torch.ones(4, device=device)), "Frozen param with external grad drifted!"

    p_cg = nn.Parameter(torch.ones(4, device=device))
    opt_cg = FastFULDCUDA([p_cg], alp=2.0, lr=0.1, gam=0.0, init_mom_std=0.0, fuse_zero_grad=True, backend=backend)
    p_cg.pow(2).sum().backward(create_graph=True)
    opt_cg.step()
    assert p_cg.grad is None


def test_cpu_contracts():
    _run_optimizer_contracts(device="cpu", backend="cpu_ref")


def test_exact_quad_high_and_low_beta():
    # Integration-by-parts identity for f(x) = x^4/4 - x^2/2: beta * (E[X^4] - E[X^2]) == 1 for ALL beta > 0!
    for beta, rlim in [(1e-6, 3.0), (1.0, 3.0), (1e6, 3.0), (1e6, 3.002)]:
        edges, bp, ex2, ex4, l_out, r_out = exact_gibbs_bin_probs(beta=beta, range_lim=rlim)
        ibp = beta * (ex4 - ex2)
        assert abs(ibp - 1.0) < 1e-7, f"IBP identity failed at beta={beta}: beta*(E[X^4]-E[X^2])={ibp}"
        assert abs(float(np.sum(bp)) + l_out + r_out - 1.0) < 1e-10
        if beta == 1e-6:
            assert 0.925 < (l_out + r_out) < 0.927, f"beta=1e-6 tail mass wrong: {l_out+r_out}"

    # Shifted range_lim=3.002 at beta=1e6 (previously had L1=0.6510!)
    edges_sh, bp_sh, _, _, l_sh, r_sh = exact_gibbs_bin_probs(beta=1e6, range_lim=3.002)
    rng = np.random.default_rng(0)
    sigma = 1.0 / np.sqrt(2e6)
    s_hi = np.concatenate([1.0 + rng.normal(0, sigma, 50000), -1.0 + rng.normal(0, sigma, 50000)])
    m_hi = distribution_metrics(s_hi, edges_sh, bp_sh, l_sh, r_sh)
    assert m_hi["l1"] < 0.02, f"Shifted beta=1e6 L1 too large: {m_hi['l1']}"


def test_cuda_cpp_live():
    if not torch.cuda.is_available():
        _skip("CUDA unavailable")
    _run_optimizer_contracts(device="cuda", backend="cuda")

    # Test BOTH float4 path AND scalar fallback path (by invoking launcher with odd total_elems=17!)
    from fuld_cuda.optimizer import _get_cuda_ext
    ext = _get_cuda_ext()
    p = torch.zeros(17, device="cuda"); g = torch.ones(17, device="cuda"); v = torch.zeros(17, device="cuda")
    nf = torch.zeros(1, device="cuda", dtype=torch.int64)
    ext.fuld_step_cuda_launch(p, g, v, 17, 0.1, 0.99, 0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, True, nf)
    torch.cuda.synchronize()
    assert int(nf.item()) == 0 and torch.allclose(p, torch.full((17,), -0.01, device="cuda"), atol=1e-6)

    # Inject Inf gradient and confirm int64 non_finite counter detects it!
    g_bad = torch.full((16,), float("inf"), device="cuda")
    ext.fuld_step_cuda_launch(p[:16].contiguous(), g_bad, v[:16].contiguous(), 16, 0.1, 0.99, 0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, False, nf)
    torch.cuda.synchronize()
    assert int(nf.item()) >= 16

    # Overlapping buffer slices (buf[:16] vs buf[1:17]) MUST be rejected by C++ launcher!
    buf_ov = torch.zeros(32, device="cuda")
    try:
        ext.fuld_step_cuda_launch(buf_ov[:16], buf_ov[1:17], v[:16].contiguous(), 16, 0.1, 0.99, 0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, False, None)
        raise AssertionError("Expected RuntimeError for overlapping flat buffers")
    except RuntimeError:
        pass

    # FMA overflow protection: decay=1, v=g=2e38, lr=2 -> v_new = -2e38; with p0=2e38 -> p_new = -2e38 (BOTH finite, nf=0!)
    pf = torch.full((4,), 2e38, device="cuda")
    gf = torch.full((4,), 2e38, device="cuda")
    vf = torch.full((4,), 2e38, device="cuda")
    nf2 = torch.zeros(1, device="cuda", dtype=torch.int64)
    ext.fuld_step_cuda_launch(pf, gf, vf, 4, 2.0, 1.0, 0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, False, nf2)
    torch.cuda.synchronize()
    assert int(nf2.item()) == 0
    assert torch.isfinite(vf).all() and torch.allclose(vf, torch.full((4,), -2e38, device="cuda"), rtol=1e-5)
    assert torch.isfinite(pf).all() and torch.allclose(pf, torch.full((4,), -2e38, device="cuda"), rtol=1e-5)

    # CUDA Graph replay matches eager step-by-step
    from experiments.exp2_mnist_bench import CUDAGraphFULDRunner
    torch.manual_seed(7)
    X_g = torch.randn(64, 8, device="cuda")
    y_g = torch.randint(0, 4, (64,), device="cuda")
    bidx = torch.randint(0, 64, (20, 16), device="cuda")
    torch.manual_seed(11)
    m_e = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)).cuda()
    torch.manual_seed(11)
    m_g = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)).cuda()
    v0 = torch.full((sum(t.numel() for t in m_e.parameters()),), 0.01, device="cuda")
    oe = FastFULDCUDA(m_e.parameters(), alp=1.75, lr=0.1, gam=0.1, mode="author", backend="cuda", init_momentum=v0)
    og = FastFULDCUDA(m_g.parameters(), alp=1.75, lr=0.1, gam=0.1, mode="author", backend="cuda", init_momentum=v0)
    oe.zero_grad(set_to_none=False)
    for k in range(20):
        F.cross_entropy(m_e(X_g[bidx[k]]), y_g[bidx[k]]).backward()
        oe.step()
    CUDAGraphFULDRunner(m_g, og, X_g, y_g, 16, use_bf16=False, graph_unroll=10).run(bidx)
    assert torch.allclose(oe.flat_p[:oe.total_params], og.flat_p[:og.total_params], atol=1e-5)
    assert torch.allclose(oe.flat_v[:oe.total_params], og.flat_v[:og.total_params], atol=1e-5)


def test_triton_live():
    if not triton_available():
        _skip("Triton / CUDA unavailable")
    _run_optimizer_contracts(device="cuda", backend="triton")

    # Verify Triton TRACK_NF=True detects injected Inf gradient!
    p_inf = nn.Parameter(torch.zeros(16, device="cuda"))
    opt_inf = FastFULDCUDA([p_inf], alp=1.75, lr=0.1, gam=0.1, backend="triton", track_non_finite=True)
    opt_inf.zero_grad(set_to_none=False)
    with torch.no_grad():
        p_inf.grad.fill_(float("inf"))
    opt_inf.step()
    torch.cuda.synchronize()
    assert int(opt_inf.non_finite_buf.item()) >= 16

    # Verify Triton CUDA Graph replay matches eager step-by-step!
    from experiments.exp2_mnist_bench import CUDAGraphFULDRunner
    torch.manual_seed(7)
    X_g = torch.randn(64, 8, device="cuda")
    y_g = torch.randint(0, 4, (64,), device="cuda")
    bidx = torch.randint(0, 64, (20, 16), device="cuda")
    torch.manual_seed(11)
    m_e = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)).cuda()
    torch.manual_seed(11)
    m_g = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)).cuda()
    v0 = torch.full((sum(t.numel() for t in m_e.parameters()),), 0.01, device="cuda")
    oe = FastFULDCUDA(m_e.parameters(), alp=1.75, lr=0.1, gam=0.1, mode="author", backend="triton", init_momentum=v0)
    og = FastFULDCUDA(m_g.parameters(), alp=1.75, lr=0.1, gam=0.1, mode="author", backend="triton", init_momentum=v0)
    oe.zero_grad(set_to_none=False)
    for k in range(20):
        F.cross_entropy(m_e(X_g[bidx[k]]), y_g[bidx[k]]).backward()
        oe.step()
    CUDAGraphFULDRunner(m_g, og, X_g, y_g, 16, use_bf16=False, graph_unroll=10).run(bidx)
    assert torch.allclose(oe.flat_p[:oe.total_params], og.flat_p[:og.total_params], atol=1e-5)
    assert torch.allclose(oe.flat_v[:oe.total_params], og.flat_v[:og.total_params], atol=1e-5)


def main():
    tests = [
        ("CPU: FastFULDCUDA full contracts (incl. swapped grads & atomic hooks)", test_cpu_contracts),
        ("CPU: Adaptive quad L1 & IBP identity across beta in [1e-6, 1e6]", test_exact_quad_high_and_low_beta),
        ("GPU: Live CUDA C++ float4 + scalar fallback + non-finite", test_cuda_cpp_live),
        ("GPU: Live Triton fused kernel", test_triton_live),
    ]
    passed = skipped = 0
    for name, fn in tests:
        print(f"[RUN] {name} ...")
        try:
            fn()
            print("  PASS")
            passed += 1
        except BaseException as e:
            if type(e).__name__ in ("Skipped", "_LocalSkip"):
                print(f"  SKIP ({e})")
                skipped += 1
            else:
                raise
    print(f"\nSUMMARY: {passed} PASSED, {skipped} SKIPPED.")


if __name__ == "__main__":
    main()
