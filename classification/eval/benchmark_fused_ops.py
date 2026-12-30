from __future__ import annotations

import argparse
import copy
import time

import torch

from models import Tiny, disable_fused_pupil_ops, enable_fused_pupil_ops
from models.butterflow import (
    _dual_gate_cat,
    _single_gate_mul,
    _swiglu_act,
    enable_compiled_block_gates,
    disable_compiled_block_gates,
)
from models.fused_ops import (
    HAS_TRITON,
    fused_analytical_pupil,
    fused_dual_gate_cat,
    fused_local_window_pupil,
    fused_silu_global_pool,
    fused_silu_window_pool,
    fused_single_gate_mul,
    fused_swiglu,
)
from models.spectral import (
    SpectralExpertFilter,
    _silu_global_pool,
    _silu_window_pool,
    enable_compiled_spectral_mask,
    disable_compiled_spectral_mask,
    native_mul,
    response,
)


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    diff = (a.float() - b.float()).abs().max().item()
    denom = max(a.float().abs().max().item(), 1.0)
    return float(diff / denom)


def verify_operator_1(device: torch.device) -> None:
    print("[1/4] Verifying Operator 1: FusedAnalyticalPupil (fwd + 12-param bwd)...")
    torch.manual_seed(42)
    cases = [
        (2, 8, 14, 14, "classification"),
        (2, 8, 7, 7, "classification"),
        (2, 6, 15, 13, "dense"),
        (2, 6, 16, 15, "pan"),
        (1, 4, 28, 28, "classification"),
    ]
    for b, c, h, w, profile in cases:
        x = torch.randn(b, c, h, w, device=device, dtype=torch.float32)
        spec_ref = torch.view_as_real(torch.fft.rfft2(x, dim=(-2, -1))).detach().requires_grad_(True)

        raw_ref = (torch.randn(b, c, 12, 1, 1, device=device, dtype=torch.float32) * 2.5).detach().requires_grad_(True)

        spec_new = spec_ref.detach().clone().requires_grad_(True)
        raw_new = raw_ref.detach().clone().requires_grad_(True)

        gx, gy = SpectralExpertFilter._frequency_grid(h, w, device)
        amp, phi = response(raw_ref, gx, gy, w % 2 == 0, profile)
        y_ref = native_mul(spec_ref, amp, phi)
        y_new = fused_analytical_pupil(spec_new, raw_new, h, w, profile)

        g_out = torch.randn_like(y_ref)
        y_ref.backward(g_out)
        y_new.backward(g_out)

        fwd_err = _rel_err(y_ref, y_new)
        dz_err = _rel_err(spec_ref.grad, spec_new.grad)
        dp_err = _rel_err(raw_ref.grad, raw_new.grad)
        print(f"  shape=({b},{c},{h},{w}) profile={profile:<14s} | rel_fwd={fwd_err:.2e}  rel_dZ={dz_err:.2e}  rel_dRaw={dp_err:.2e}")
        assert fwd_err < 2e-5, f"Op1 fwd mismatch: {fwd_err}"
        assert dz_err < 2e-5, f"Op1 dZ mismatch: {dz_err}"
        assert dp_err < 2e-5, f"Op1 dRaw mismatch: {dp_err}"


def verify_operator_2(device: torch.device) -> None:
    print("[2/4] Verifying Operator 2: FusedLocalWindowPupil (zero-cuFFT SRAM fwd + bwd)...")
    torch.manual_seed(123)
    cases = [
        (2, 8, 14, 14, 7, "classification", torch.contiguous_format),
        (2, 8, 14, 14, 7, "classification", torch.channels_last),
        (2, 6, 16, 16, 8, "dense", torch.channels_last),
        (2, 6, 12, 18, 6, "pan", torch.contiguous_format),
    ]
    for b, c, h, w, win, profile, mem_fmt in cases:
        rows, cols = h // win, w // win
        x_ref = torch.randn(b, c, h, w, device=device, dtype=torch.float32).to(memory_format=mem_fmt).detach().requires_grad_(True)
        raw_ref = (torch.randn(b * rows * cols, c, 12, 1, 1, device=device, dtype=torch.float32) * 2.0).detach().requires_grad_(True)

        x_new = x_ref.detach().clone().to(memory_format=mem_fmt).requires_grad_(True)
        raw_new = raw_ref.detach().clone().requires_grad_(True)


        part = x_ref.reshape(b, c, rows, win, cols, win).permute(0, 2, 4, 1, 3, 5).reshape(-1, c, win, win)
        spec = torch.view_as_real(torch.fft.rfft2(part, dim=(-2, -1)))
        gx, gy = SpectralExpertFilter._frequency_grid(win, win, device)
        amp, phi = response(raw_ref, gx, gy, win % 2 == 0, profile)
        filt = torch.fft.irfft2(torch.view_as_complex(native_mul(spec, amp, phi)), s=(win, win), dim=(-2, -1))
        y_ref = filt.view(b, rows, cols, c, win, win).permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)

        y_new = fused_local_window_pupil(x_new, raw_new, win, profile)

        g_out = torch.randn_like(y_ref).to(memory_format=mem_fmt)
        y_ref.backward(g_out)
        y_new.backward(g_out)

        fwd_err = _rel_err(y_ref, y_new)
        dx_err = _rel_err(x_ref.grad, x_new.grad)
        dp_err = _rel_err(raw_ref.grad, raw_new.grad)
        fmt_name = "NHWC" if mem_fmt == torch.channels_last else "NCHW"
        print(f"  win={win} {fmt_name} profile={profile:<14s} | rel_fwd={fwd_err:.2e}  rel_dX={dx_err:.2e}  rel_dRaw={dp_err:.2e}")
        assert fwd_err < 2e-5, f"Op2 fwd mismatch: {fwd_err}"
        assert dx_err < 2e-5, f"Op2 dX mismatch: {dx_err}"
        assert dp_err < 2e-5, f"Op2 dRaw mismatch: {dp_err}"


def verify_operator_3(device: torch.device) -> None:
    print("[3/4] Verifying Operator 3: FusedDualGateCat & FusedSiluPool (fwd + bwd)...")
    torch.manual_seed(77)
    for mem_fmt in (torch.contiguous_format, torch.channels_last):
        loc_r = torch.randn(2, 32, 14, 14, device=device).to(memory_format=mem_fmt).detach().requires_grad_(True)
        glb_r = torch.randn(2, 32, 14, 14, device=device).to(memory_format=mem_fmt).detach().requires_grad_(True)
        gt_r = torch.randn(2, 32, 14, 14, device=device).to(memory_format=mem_fmt).detach().requires_grad_(True)

        loc_n = loc_r.detach().clone().to(memory_format=mem_fmt).requires_grad_(True)
        glb_n = glb_r.detach().clone().to(memory_format=mem_fmt).requires_grad_(True)
        gt_n = gt_r.detach().clone().to(memory_format=mem_fmt).requires_grad_(True)

        y_ref = _dual_gate_cat(loc_r, glb_r, gt_r)
        y_new = fused_dual_gate_cat(loc_n, glb_n, gt_n)
        g_out = torch.randn_like(y_ref).to(memory_format=mem_fmt)
        y_ref.backward(g_out)
        y_new.backward(g_out)

        assert _rel_err(y_ref, y_new) < 1e-5
        assert _rel_err(loc_r.grad, loc_n.grad) < 1e-5
        assert _rel_err(glb_r.grad, glb_n.grad) < 1e-5
        assert _rel_err(gt_r.grad, gt_n.grad) < 1e-5


        p_r = torch.randn(2, 24, 14, 14, device=device).to(memory_format=mem_fmt).detach().requires_grad_(True)
        p_n = p_r.detach().clone().to(memory_format=mem_fmt).requires_grad_(True)
        og_r, og_n = _silu_global_pool(p_r), fused_silu_global_pool(p_n)
        gg = torch.randn_like(og_r)
        og_r.backward(gg)
        og_n.backward(gg)
        assert _rel_err(og_r, og_n) < 1e-5
        assert _rel_err(p_r.grad, p_n.grad) < 1e-5

        pw_r = torch.randn(2, 24, 14, 14, device=device).to(memory_format=mem_fmt).detach().requires_grad_(True)
        pw_n = pw_r.detach().clone().to(memory_format=mem_fmt).requires_grad_(True)
        ow_r, ow_n = _silu_window_pool(pw_r, 7), fused_silu_window_pool(pw_n, 7)
        gw = torch.randn_like(ow_r)
        ow_r.backward(gw)
        ow_n.backward(gw)
        assert _rel_err(ow_r, ow_n) < 1e-5
        assert _rel_err(pw_r.grad, pw_n.grad) < 1e-5


        sw_r = torch.randn(2, 64, 14, 14, device=device).to(memory_format=mem_fmt).detach().requires_grad_(True)
        sw_n = sw_r.detach().clone().to(memory_format=mem_fmt).requires_grad_(True)
        osw_r, osw_n = _swiglu_act(sw_r), fused_swiglu(sw_n)
        gsw = torch.randn_like(osw_r).to(memory_format=mem_fmt)
        osw_r.backward(gsw)
        osw_n.backward(gsw)
        assert _rel_err(osw_r, osw_n) < 1e-5
        assert _rel_err(sw_r.grad, sw_n.grad) < 1e-5

        sb_r = torch.randn(2, 32, 7, 7, device=device).to(memory_format=mem_fmt).detach().requires_grad_(True)
        sg_r = torch.randn(2, 32, 7, 7, device=device).to(memory_format=mem_fmt).detach().requires_grad_(True)
        sb_n = sb_r.detach().clone().to(memory_format=mem_fmt).requires_grad_(True)
        sg_n = sg_r.detach().clone().to(memory_format=mem_fmt).requires_grad_(True)
        osg_r, osg_n = _single_gate_mul(sb_r, sg_r), fused_single_gate_mul(sb_n, sg_n)
        gsg = torch.randn_like(osg_r).to(memory_format=mem_fmt)
        osg_r.backward(gsg)
        osg_n.backward(gsg)
        assert _rel_err(osg_r, osg_n) < 1e-5
        assert _rel_err(sb_r.grad, sb_n.grad) < 1e-5
        assert _rel_err(sg_r.grad, sg_n.grad) < 1e-5
    print("  DualGateCat + SingleGateMul + SwiGLU + Global/Window SiluPool passed (NCHW & NHWC, fwd + bwd < 1e-5).")


def verify_full_model(device: torch.device) -> None:
    print("[4/4] Verifying End-to-End Pupil-T (Tiny) Full Model Parity (fwd + all param grads)...")
    torch.manual_seed(2026)
    m_ref = Tiny(num_classes=10, variant="tiny", drop_path_rate=0.0).to(device)
    m_new = copy.deepcopy(m_ref)
    disable_fused_pupil_ops(m_ref)
    enable_fused_pupil_ops(m_new)

    x_ref = torch.randn(2, 3, 224, 224, device=device, dtype=torch.float32).to(memory_format=torch.channels_last).requires_grad_(True)
    x_new = x_ref.detach().clone().to(memory_format=torch.channels_last).requires_grad_(True)
    m_ref.to(memory_format=torch.channels_last)
    m_new.to(memory_format=torch.channels_last)

    out_ref = m_ref(x_ref)
    out_new = m_new(x_new)
    g = torch.randn_like(out_ref)
    out_ref.backward(g)
    out_new.backward(g)

    fwd_err = _rel_err(out_ref, out_new)
    dx_err = _rel_err(x_ref.grad, x_new.grad)
    max_pg_err, worst_name = 0.0, ""
    for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_new.named_parameters()):
        if p1.grad is not None and p2.grad is not None:
            err = _rel_err(p1.grad, p2.grad)
            if err > max_pg_err:
                max_pg_err, worst_name = err, n1

    disable_fused_pupil_ops(m_new)
    print(f"  Full Pupil-T | rel_logits={fwd_err:.2e}  rel_dInput={dx_err:.2e}  max_rel_param_grad={max_pg_err:.2e} ({worst_name})")
    assert fwd_err < 5e-5, f"Model fwd mismatch: {fwd_err}"
    assert dx_err < 1e-4, f"Model dInput mismatch: {dx_err}"
    assert max_pg_err < 2e-4, f"Model param grad mismatch: {max_pg_err} at {worst_name}"


def _bench_mode(model: torch.nn.Module, x: torch.Tensor, warmup: int, iters: int, train_step: bool) -> tuple[float, float]:
    from contextlib import nullcontext

    ctx_grad = nullcontext() if train_step else torch.inference_mode()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    with ctx_grad:
        for _ in range(warmup):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = model(x)
            if train_step:
                y.sum().backward()
                model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = model(x)
            if train_step:
                y.sum().backward()
                model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    ips = (x.shape[0] * iters) / dt
    peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return ips, peak_mib


def run_benchmark(sizes: list[int], batch_size: int, warmup: int, iters: int, train_step: bool) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("--bench requires a CUDA GPU (e.g., RTX 5090 / A100).")
    device = torch.device("cuda")
    mode_str = "Train (fwd+bwd)" if train_step else "Infer (fwd)"
    print(f"=== Pupil-T GPU Benchmark | {torch.cuda.get_device_name(0)} | Triton={HAS_TRITON} | {mode_str} | B={batch_size} ===")
    for s in sizes:
        model = Tiny(num_classes=1000, variant="tiny", drop_path_rate=0.0).to(device, memory_format=torch.channels_last)

        for m in model.modules():
            if hasattr(m, "allow_window_pad"):
                m.allow_window_pad = True
        model.train(train_step)
        x = torch.randn(batch_size, 3, s, s, device=device, dtype=torch.bfloat16).to(memory_format=torch.channels_last)

        def run_features(inp):
            h = model.stem(inp)
            for ds, st in zip(model.downsamples, model.stages):
                h = st(ds(h))
            return model.head(model.norm(h.mean(dim=(-2, -1))))


        disable_fused_pupil_ops(model)
        disable_compiled_spectral_mask()
        disable_compiled_block_gates()
        model.forward = run_features
        ips_eager, mem_eager = _bench_mode(model, x, warmup, iters, train_step)


        enable_fused_pupil_ops(model, local_mode="separable")
        ips_sep, mem_sep = _bench_mode(model, x, warmup, iters, train_step)


        enable_fused_pupil_ops(model, local_mode="tf32_dot")
        ips_tf32, mem_tf32 = _bench_mode(model, x, warmup, iters, train_step)

        print(
            f"  size={s:4d} | Eager: {ips_eager:7.1f} img/s ({mem_eager:6.1f} MiB) | "
            f"V3-Sep: {ips_sep:7.1f} img/s ({mem_sep:6.1f} MiB, {ips_sep / ips_eager:4.2f}x, {(1 - mem_sep / mem_eager) * 100:+5.1f}%) | "
            f"V3-TF32: {ips_tf32:7.1f} img/s ({mem_tf32:6.1f} MiB, {ips_tf32 / ips_eager:4.2f}x, {(1 - mem_tf32 / mem_eager) * 100:+5.1f}%)"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="Run strict fwd+bwd parity tests")
    parser.add_argument("--bench", action="store_true", help="Run CUDA throughput & memory benchmark")
    parser.add_argument("--train-step", action="store_true", help="Benchmark fwd+bwd training step")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--sizes", type=int, nargs="+", default=[224, 448, 672, 896])
    args = parser.parse_args()

    if not args.verify and not args.bench:
        args.verify = True

    if args.verify:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        print(f"Running parity suite on device={device} (HAS_TRITON={HAS_TRITON})...")
        verify_operator_1(device)
        verify_operator_2(device)
        verify_operator_3(device)
        verify_full_model(device)
        print("ALL 4 PARITY SUITES PASSED!")

    if args.bench:
        run_benchmark(args.sizes, args.batch_size, args.warmup, args.iters, args.train_step)


if __name__ == "__main__":
    main()
