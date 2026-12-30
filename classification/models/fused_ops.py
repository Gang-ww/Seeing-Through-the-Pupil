from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F

from .spectral import RANGES, decode

try:
    import triton
    import triton.language as tl

    try:
        from triton.language.extra.cuda import libdevice as tl_libdevice
    except Exception:
        from triton.language.extra import libdevice as tl_libdevice

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    tl_libdevice = None
    HAS_TRITON = False

_LN2 = math.log(2.0)
_EPS_R = 1e-12


_PROFILE_BOUNDS: dict[str, Tuple[float, ...]] = {}
for _pname, _prng in RANGES.items():
    _base = RANGES["classification"]
    _flat: list[float] = []
    for _idx in range(5):
        _lo, _hi = _base[_idx]
        _left, _right = _prng[_idx]
        if _idx == 3:
            _lo, _hi, _left, _right = map(math.log, (_lo, _hi, _left, _right))
        _flat.extend((float(_lo), float(_hi), float(_left), float(_right)))
    _PROFILE_BOUNDS[_pname] = tuple(_flat)

_SEP_DFT_CACHE: dict[Tuple[int, str, int | None], Tuple[torch.Tensor, ...]] = {}
_DFT2D_CACHE: dict[Tuple[int, str, int | None], Tuple[torch.Tensor, ...]] = {}


def _get_small_dft_matrices(
    p: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

    key = (p, device.type, device.index)
    cached = _SEP_DFT_CACHE.get(key)
    if cached is not None:
        return cached
    if p < 2 or p > 8:
        raise ValueError(f"FusedLocalWindowPupil supports 2 <= P <= 8, got P={p}")
    pr = p // 2 + 1
    n = torch.arange(p, device=device, dtype=torch.float64)
    kr = torch.arange(pr, device=device, dtype=torch.float64)
    kc = torch.arange(p, device=device, dtype=torch.float64)

    ang_r = 2.0 * math.pi * n[:, None] * kr[None, :] / p
    cr_s, sr_s = torch.cos(ang_r), -torch.sin(ang_r)
    ang_c = 2.0 * math.pi * kc[:, None] * n[None, :] / p
    cc_s, sc_s = torch.cos(ang_c), -torch.sin(ang_c)

    mult_s = torch.full((pr,), 2.0, device=device, dtype=torch.float64)
    mult_s[0] = 1.0
    if p % 2 == 0:
        mult_s[-1] = 1.0
    cinv_s = (mult_s[:, None] * cr_s.t()) / p
    sinv_s = (mult_s[:, None] * sr_s.t()) / p

    cr = torch.zeros((8, 8), device=device, dtype=torch.float32)
    sr = torch.zeros((8, 8), device=device, dtype=torch.float32)
    cc = torch.zeros((8, 8), device=device, dtype=torch.float32)
    sc = torch.zeros((8, 8), device=device, dtype=torch.float32)
    cinv = torch.zeros((8, 8), device=device, dtype=torch.float32)
    sinv = torch.zeros((8, 8), device=device, dtype=torch.float32)
    mult = torch.zeros((8,), device=device, dtype=torch.float32)

    cr[:p, :pr], sr[:p, :pr] = cr_s.float(), sr_s.float()
    cc[:p, :p], sc[:p, :p] = cc_s.float(), sc_s.float()
    cinv[:pr, :p], sinv[:pr, :p] = cinv_s.float(), sinv_s.float()
    mult[:pr] = mult_s.float()

    mats = (cr, sr, cc, sc, cinv, sinv, mult)
    _SEP_DFT_CACHE[key] = mats
    return mats


def _get_2d_dft_matrices(
    p: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:

    key = (p, device.type, device.index)
    cached = _DFT2D_CACHE.get(key)
    if cached is not None:
        return cached
    if p < 2 or p > 8:
        raise ValueError(f"FusedLocalWindowPupil supports 2 <= P <= 8, got P={p}")
    pr = p // 2 + 1
    n_pix, n_freq = p * p, p * pr
    m_freq = 32 if n_freq <= 32 else 64

    y = torch.arange(p, device=device, dtype=torch.float64)
    x = torch.arange(p, device=device, dtype=torch.float64)
    ky = torch.arange(p, device=device, dtype=torch.float64)
    kx = torch.arange(pr, device=device, dtype=torch.float64)

    yy, xx = torch.meshgrid(y, x, indexing="ij")
    kyy, kxx = torch.meshgrid(ky, kx, indexing="ij")
    phase = 2.0 * math.pi * (kyy.reshape(n_freq, 1) * yy.reshape(1, n_pix) + kxx.reshape(n_freq, 1) * xx.reshape(1, n_pix)) / p
    fr_s, fi_s = torch.cos(phase), -torch.sin(phase)

    mult_x = torch.full((pr,), 2.0, device=device, dtype=torch.float64)
    mult_x[0] = 1.0
    if p % 2 == 0:
        mult_x[-1] = 1.0
    mult_s = mult_x.view(1, pr).expand(p, pr).reshape(n_freq)
    scale = (mult_s / (p * p)).view(1, n_freq)

    f2d_r = torch.zeros((m_freq, 64), device=device, dtype=torch.float32)
    f2d_i = torch.zeros((m_freq, 64), device=device, dtype=torch.float32)
    i2d_r = torch.zeros((64, m_freq), device=device, dtype=torch.float32)
    i2d_i = torch.zeros((64, m_freq), device=device, dtype=torch.float32)
    mult_flat = torch.zeros((m_freq,), device=device, dtype=torch.float32)

    f2d_r[:n_freq, :n_pix], f2d_i[:n_freq, :n_pix] = fr_s.float(), fi_s.float()
    i2d_r[:n_pix, :n_freq], i2d_i[:n_pix, :n_freq] = (fr_s.t() * scale).float(), (fi_s.t() * scale).float()
    mult_flat[:n_freq] = mult_s.float()

    mats = (f2d_r, f2d_i, i2d_r, i2d_i, mult_flat, m_freq)
    _DFT2D_CACHE[key] = mats
    return mats


def pack_decoded_params(decoded: Tuple[torch.Tensor, ...]) -> torch.Tensor:

    du, dv, angle, shape, n, tail, gl, gm, gh, bu, bv, alpha = [t.reshape(-1).float() for t in decoded]
    inv_du = du.reciprocal()
    inv_dv = dv.reciprocal()
    co = angle.cos()
    si = angle.sin()
    inv_p = shape.reciprocal()
    two_n = 2.0 * n
    kappa_q = torch.expm1(_LN2 / tail)
    c2_q = torch.log2(kappa_q)
    dc_q_factor = (_LN2 / tail) * (1.0 + kappa_q.reciprocal())
    a0 = gh
    a1 = 2.0 * (gm - gh)
    a2 = gl - 2.0 * gm + gh
    neg_2alpha = -2.0 * alpha
    return torch.stack(
        (inv_du, inv_dv, co, si, shape, inv_p, two_n, tail, c2_q, dc_q_factor, a0, a1, a2, bu, bv, neg_2alpha),
        dim=-1,
    ).contiguous()


if HAS_TRITON:


    @triton.jit
    def _bounded_fwd(t, LO: tl.constexpr, HI: tl.constexpr, LEFT: tl.constexpr, RIGHT: tl.constexpr, IS_LOG: tl.constexpr):
        s = tl.sigmoid(t)
        y = LO + (HI - LO) * s
        if LEFT < LO:
            r_lo = tl.maximum(1.0 - 20.0 * s, 0.0)
            y = y - (LO - LEFT) * (r_lo * r_lo)
        if RIGHT > HI:
            r_hi = tl.maximum(20.0 * s - 19.0, 0.0)
            y = y + (RIGHT - HI) * (r_hi * r_hi)
        if IS_LOG:
            y = tl.exp(y)
        return y

    @triton.jit
    def _bounded_bwd(
        t, dy, LO: tl.constexpr, HI: tl.constexpr, LEFT: tl.constexpr, RIGHT: tl.constexpr, IS_LOG: tl.constexpr
    ):
        s = tl.sigmoid(t)
        dy_ds = HI - LO + 0.0 * s
        if LEFT < LO:
            r_lo = tl.maximum(1.0 - 20.0 * s, 0.0)
            dy_ds = dy_ds + (40.0 * (LO - LEFT)) * r_lo
        if RIGHT > HI:
            r_hi = tl.maximum(20.0 * s - 19.0, 0.0)
            dy_ds = dy_ds + (40.0 * (RIGHT - HI)) * r_hi
        if IS_LOG:
            y = LO + (HI - LO) * s
            if LEFT < LO:
                r_lo = tl.maximum(1.0 - 20.0 * s, 0.0)
                y = y - (LO - LEFT) * (r_lo * r_lo)
            if RIGHT > HI:
                r_hi = tl.maximum(20.0 * s - 19.0, 0.0)
                y = y + (RIGHT - HI) * (r_hi * r_hi)
            dy_ds = dy_ds * tl.exp(y)
        return dy * dy_ds * (s * (1.0 - s))

    @triton.jit
    def _fused_decode_pack_fwd_kernel(
        Raw_ptr,
        P16_ptr,
        BC,
        LO0: tl.constexpr, HI0: tl.constexpr, L0: tl.constexpr, R0: tl.constexpr,
        LO1: tl.constexpr, HI1: tl.constexpr, L1: tl.constexpr, R1: tl.constexpr,
        LO2: tl.constexpr, HI2: tl.constexpr, L2: tl.constexpr, R2: tl.constexpr,
        LO3: tl.constexpr, HI3: tl.constexpr, L3: tl.constexpr, R3: tl.constexpr,
        LO4: tl.constexpr, HI4: tl.constexpr, L4: tl.constexpr, R4: tl.constexpr,
        BLOCK_BC: tl.constexpr,
    ):
        LN2: tl.constexpr = 0.6931471805599453
        bc = tl.program_id(0) * BLOCK_BC + tl.arange(0, BLOCK_BC)
        valid = bc < BC
        rb = Raw_ptr + bc * 12

        du = _bounded_fwd(tl.load(rb + 0, mask=valid, other=0.0).to(tl.float32), LO0, HI0, L0, R0, False)
        dv = _bounded_fwd(tl.load(rb + 1, mask=valid, other=0.0).to(tl.float32), LO0, HI0, L0, R0, False)
        angle = tl.load(rb + 2, mask=valid, other=0.0).to(tl.float32)
        p = _bounded_fwd(tl.load(rb + 3, mask=valid, other=0.0).to(tl.float32), LO1, HI1, L1, R1, False)
        n = _bounded_fwd(tl.load(rb + 4, mask=valid, other=0.0).to(tl.float32), LO2, HI2, L2, R2, False)
        q = _bounded_fwd(tl.load(rb + 5, mask=valid, other=0.0).to(tl.float32), LO3, HI3, L3, R3, True)
        gl = _bounded_fwd(tl.load(rb + 6, mask=valid, other=0.0).to(tl.float32), LO4, HI4, L4, R4, False)
        gm = _bounded_fwd(tl.load(rb + 7, mask=valid, other=0.0).to(tl.float32), LO4, HI4, L4, R4, False)
        gh = _bounded_fwd(tl.load(rb + 8, mask=valid, other=0.0).to(tl.float32), LO4, HI4, L4, R4, False)
        bu = tl.load(rb + 9, mask=valid, other=0.0).to(tl.float32)
        bv = tl.load(rb + 10, mask=valid, other=0.0).to(tl.float32)
        alpha = tl.load(rb + 11, mask=valid, other=0.0).to(tl.float32)

        kappa_q = tl_libdevice.expm1(LN2 / q)
        c2_q = tl.log2(kappa_q)
        dc_q_factor = (LN2 / q) * (1.0 + 1.0 / kappa_q)

        pb = P16_ptr + bc * 16
        tl.store(pb + 0, 1.0 / du, mask=valid)
        tl.store(pb + 1, 1.0 / dv, mask=valid)
        tl.store(pb + 2, tl.cos(angle), mask=valid)
        tl.store(pb + 3, tl.sin(angle), mask=valid)
        tl.store(pb + 4, p, mask=valid)
        tl.store(pb + 5, 1.0 / p, mask=valid)
        tl.store(pb + 6, 2.0 * n, mask=valid)
        tl.store(pb + 7, q, mask=valid)
        tl.store(pb + 8, c2_q, mask=valid)
        tl.store(pb + 9, dc_q_factor, mask=valid)
        tl.store(pb + 10, gh, mask=valid)
        tl.store(pb + 11, 2.0 * (gm - gh), mask=valid)
        tl.store(pb + 12, gl - 2.0 * gm + gh, mask=valid)
        tl.store(pb + 13, bu, mask=valid)
        tl.store(pb + 14, bv, mask=valid)
        tl.store(pb + 15, -2.0 * alpha, mask=valid)

    @triton.jit
    def _fused_decode_bwd_kernel(
        Raw_ptr,
        DDec_ptr,
        DRaw_ptr,
        BC,
        LO0: tl.constexpr, HI0: tl.constexpr, L0: tl.constexpr, R0: tl.constexpr,
        LO1: tl.constexpr, HI1: tl.constexpr, L1: tl.constexpr, R1: tl.constexpr,
        LO2: tl.constexpr, HI2: tl.constexpr, L2: tl.constexpr, R2: tl.constexpr,
        LO3: tl.constexpr, HI3: tl.constexpr, L3: tl.constexpr, R3: tl.constexpr,
        LO4: tl.constexpr, HI4: tl.constexpr, L4: tl.constexpr, R4: tl.constexpr,
        BLOCK_BC: tl.constexpr,
    ):
        bc = tl.program_id(0) * BLOCK_BC + tl.arange(0, BLOCK_BC)
        valid = bc < BC
        rb = Raw_ptr + bc * 12
        db = DDec_ptr + bc * 12
        ob = DRaw_ptr + bc * 12

        tl.store(ob + 0, _bounded_bwd(tl.load(rb + 0, mask=valid, other=0.0).to(tl.float32), tl.load(db + 0, mask=valid, other=0.0), LO0, HI0, L0, R0, False), mask=valid)
        tl.store(ob + 1, _bounded_bwd(tl.load(rb + 1, mask=valid, other=0.0).to(tl.float32), tl.load(db + 1, mask=valid, other=0.0), LO0, HI0, L0, R0, False), mask=valid)
        tl.store(ob + 2, tl.load(db + 2, mask=valid, other=0.0), mask=valid)
        tl.store(ob + 3, _bounded_bwd(tl.load(rb + 3, mask=valid, other=0.0).to(tl.float32), tl.load(db + 3, mask=valid, other=0.0), LO1, HI1, L1, R1, False), mask=valid)
        tl.store(ob + 4, _bounded_bwd(tl.load(rb + 4, mask=valid, other=0.0).to(tl.float32), tl.load(db + 4, mask=valid, other=0.0), LO2, HI2, L2, R2, False), mask=valid)
        tl.store(ob + 5, _bounded_bwd(tl.load(rb + 5, mask=valid, other=0.0).to(tl.float32), tl.load(db + 5, mask=valid, other=0.0), LO3, HI3, L3, R3, True), mask=valid)
        tl.store(ob + 6, _bounded_bwd(tl.load(rb + 6, mask=valid, other=0.0).to(tl.float32), tl.load(db + 6, mask=valid, other=0.0), LO4, HI4, L4, R4, False), mask=valid)
        tl.store(ob + 7, _bounded_bwd(tl.load(rb + 7, mask=valid, other=0.0).to(tl.float32), tl.load(db + 7, mask=valid, other=0.0), LO4, HI4, L4, R4, False), mask=valid)
        tl.store(ob + 8, _bounded_bwd(tl.load(rb + 8, mask=valid, other=0.0).to(tl.float32), tl.load(db + 8, mask=valid, other=0.0), LO4, HI4, L4, R4, False), mask=valid)
        tl.store(ob + 9, tl.load(db + 9, mask=valid, other=0.0), mask=valid)
        tl.store(ob + 10, tl.load(db + 10, mask=valid, other=0.0), mask=valid)
        tl.store(ob + 11, tl.load(db + 11, mask=valid, other=0.0), mask=valid)


    @triton.jit
    def _eval_pupil_point_fwd(
        u, v, inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, a0, a1, a2, bu, bv, neg_2alpha
    ):
        u_r = co * u + si * v
        v_r = co * v - si * u
        x = u_r * inv_du
        y = v_r * inv_dv

        ax = tl.maximum(tl.abs(x), 1e-12)
        ay = tl.maximum(tl.abs(y), 1e-12)
        lx = p * tl.log2(ax)
        ly = p * tl.log2(ay)
        m = tl.maximum(lx, ly)
        log2r = (m + tl.log2(tl.exp2(lx - m) + tl.exp2(ly - m))) * inv_p

        t2 = c2_q + two_n * log2r
        sp2_t = tl.maximum(t2, 0.0) + tl.log2(1.0 + tl.exp2(-tl.abs(t2)))
        low = tl.exp2(-q * sp2_t)
        amp = (a2 * low + a1) * low + a0
        phi = neg_2alpha * tl_libdevice.atan(bu * x + bv * y)
        return amp, phi

    @triton.jit
    def _eval_pupil_point_bwd(
        u, v, d_amp, d_phi,
        inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, dc_q_factor, a1, a2, bu, bv, neg_2alpha,
    ):
        LN2: tl.constexpr = 0.6931471805599453
        u_r = co * u + si * v
        v_r = co * v - si * u
        x = u_r * inv_du
        y = v_r * inv_dv

        abs_x = tl.abs(x)
        abs_y = tl.abs(y)
        ax = tl.maximum(abs_x, 1e-12)
        ay = tl.maximum(abs_y, 1e-12)
        l2_ax = tl.log2(ax)
        l2_ay = tl.log2(ay)
        lx = p * l2_ax
        ly = p * l2_ay
        m = tl.maximum(lx, ly)
        ex = tl.exp2(lx - m)
        ey = tl.exp2(ly - m)
        denom = ex + ey
        log2r = (m + tl.log2(denom)) * inv_p
        wx = ex / denom
        wy = ey / denom

        t2 = c2_q + two_n * log2r
        sp2_t = tl.maximum(t2, 0.0) + tl.log2(1.0 + tl.exp2(-tl.abs(t2)))
        e_neg = tl.exp2(-tl.abs(t2))
        sig_t = tl.where(t2 >= 0.0, 1.0 / (1.0 + e_neg), e_neg / (1.0 + e_neg))
        low = tl.exp2(-q * sp2_t)
        one_m_low = 1.0 - low

        d_gl = d_amp * (low * low)
        d_gm = d_amp * (2.0 * low * one_m_low)
        d_gh = d_amp * (one_m_low * one_m_low)

        d_low = d_amp * (2.0 * a2 * low + a1)
        d_t = d_low * (-q * low * sig_t)
        d_logr = d_t * two_n
        d_n = d_t * (2.0 * LN2 * log2r)
        d_q = d_low * low * (-(LN2 * sp2_t) + sig_t * dc_q_factor)

        d_p = d_logr * (LN2 * (wx * l2_ax + wy * l2_ay - log2r)) * inv_p
        sx = tl.where(x >= 0.0, 1.0, -1.0)
        sy = tl.where(y >= 0.0, 1.0, -1.0)
        d_logr_dx = tl.where(abs_x > 1e-12, wx * sx / ax, 0.0)
        d_logr_dy = tl.where(abs_y > 1e-12, wy * sy / ay, 0.0)

        xi = bu * x + bv * y
        at = tl_libdevice.atan(xi)
        d_alpha = d_phi * (-2.0 * at)
        dphi_dxi = d_phi * (neg_2alpha / (1.0 + xi * xi))
        d_bu = dphi_dxi * x
        d_bv = dphi_dxi * y

        d_x = d_logr * d_logr_dx + dphi_dxi * bu
        d_y = d_logr * d_logr_dy + dphi_dxi * bv

        d_du = -d_x * x * inv_du
        d_dv = -d_y * y * inv_dv
        d_angle = d_x * (v_r * inv_du) - d_y * (u_r * inv_dv)
        return d_du, d_dv, d_angle, d_p, d_n, d_q, d_gl, d_gm, d_gh, d_bu, d_bv, d_alpha


    @triton.jit
    def _fused_pupil_2d_fwd_kernel(
        Z_ptr,
        P16_ptr,
        Y_ptr,
        H,
        W,
        W_r,
        NUM_W_TILES,
        EVEN_H: tl.constexpr,
        EVEN_W: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        bc = tl.program_id(0)
        h_tile = tl.program_id(1)
        w_tile = tl.program_id(2)

        iy = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)[:, None]
        ix = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)[None, :]
        valid = (iy < H) & (ix < W_r)

        p_base = P16_ptr + bc * 16
        inv_du = tl.load(p_base + 0)
        inv_dv = tl.load(p_base + 1)
        co = tl.load(p_base + 2)
        si = tl.load(p_base + 3)
        p = tl.load(p_base + 4)
        inv_p = tl.load(p_base + 5)
        two_n = tl.load(p_base + 6)
        q = tl.load(p_base + 7)
        c2_q = tl.load(p_base + 8)
        a0 = tl.load(p_base + 10)
        a1 = tl.load(p_base + 11)
        a2 = tl.load(p_base + 12)
        bu = tl.load(p_base + 13)
        bv = tl.load(p_base + 14)
        neg_2alpha = tl.load(p_base + 15)

        inv_w = 1.0 / W
        inv_h = 1.0 / H
        half_h = (H + 1) // 2
        u = ix.to(tl.float32) * inv_w
        v = tl.where(iy < half_h, iy, iy - H).to(tl.float32) * inv_h

        amp, phi = _eval_pupil_point_fwd(
            u, v, inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, a0, a1, a2, bu, bv, neg_2alpha
        )
        is_dc_self = (ix == 0) & ((iy == 0) | (EVEN_H & (iy == (H // 2))))
        phi = tl.where(is_dc_self, 0.0, phi)


        if EVEN_W:
            if w_tile == (NUM_W_TILES - 1):
                iy_c = tl.where(iy == 0, 0, H - iy)
                v_c = tl.where(iy_c < half_h, iy_c, iy_c - H).to(tl.float32) * inv_h
                amp_c, phi_c = _eval_pupil_point_fwd(
                    u, v_c, inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, a0, a1, a2, bu, bv, neg_2alpha
                )
                is_nyq = ix == (W_r - 1)
                amp = tl.where(is_nyq, 0.5 * (amp + amp_c), amp)
                phi = tl.where(is_nyq, 0.5 * (phi - phi_c), phi)

        z_idx = ((bc * H + iy) * W_r + ix) * 2
        zr = tl.load(Z_ptr + z_idx, mask=valid, other=0.0)
        zi = tl.load(Z_ptr + z_idx + 1, mask=valid, other=0.0)
        c = tl.cos(phi)
        s = tl.sin(phi)
        tl.store(Y_ptr + z_idx, amp * (zr * c - zi * s), mask=valid)
        tl.store(Y_ptr + z_idx + 1, amp * (zr * s + zi * c), mask=valid)

    @triton.jit
    def _fused_pupil_2d_bwd_kernel(
        Z_ptr,
        DY_ptr,
        P16_ptr,
        DZ_ptr,
        DP12_ptr,
        H,
        W,
        W_r,
        NUM_W_TILES,
        EVEN_H: tl.constexpr,
        EVEN_W: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        bc = tl.program_id(0)
        h_tile = tl.program_id(1)
        w_tile = tl.program_id(2)

        iy = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)[:, None]
        ix = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)[None, :]
        valid = (iy < H) & (ix < W_r)

        p_base = P16_ptr + bc * 16
        inv_du = tl.load(p_base + 0)
        inv_dv = tl.load(p_base + 1)
        co = tl.load(p_base + 2)
        si = tl.load(p_base + 3)
        p = tl.load(p_base + 4)
        inv_p = tl.load(p_base + 5)
        two_n = tl.load(p_base + 6)
        q = tl.load(p_base + 7)
        c2_q = tl.load(p_base + 8)
        dc_q_factor = tl.load(p_base + 9)
        a0 = tl.load(p_base + 10)
        a1 = tl.load(p_base + 11)
        a2 = tl.load(p_base + 12)
        bu = tl.load(p_base + 13)
        bv = tl.load(p_base + 14)
        neg_2alpha = tl.load(p_base + 15)

        inv_w = 1.0 / W
        inv_h = 1.0 / H
        half_h = (H + 1) // 2
        u = ix.to(tl.float32) * inv_w
        v = tl.where(iy < half_h, iy, iy - H).to(tl.float32) * inv_h
        is_dc_self = (ix == 0) & ((iy == 0) | (EVEN_H & (iy == (H // 2))))

        amp, phi = _eval_pupil_point_fwd(
            u, v, inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, a0, a1, a2, bu, bv, neg_2alpha
        )
        phi = tl.where(is_dc_self, 0.0, phi)

        has_nyq = EVEN_W and (w_tile == (NUM_W_TILES - 1))
        if has_nyq:
            iy_c = tl.where(iy == 0, 0, H - iy)
            v_c = tl.where(iy_c < half_h, iy_c, iy_c - H).to(tl.float32) * inv_h
            amp_c, phi_c = _eval_pupil_point_fwd(
                u, v_c, inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, a0, a1, a2, bu, bv, neg_2alpha
            )
            is_nyq = ix == (W_r - 1)
            amp = tl.where(is_nyq, 0.5 * (amp + amp_c), amp)
            phi = tl.where(is_nyq, 0.5 * (phi - phi_c), phi)

        z_idx = ((bc * H + iy) * W_r + ix) * 2
        zr = tl.load(Z_ptr + z_idx, mask=valid, other=0.0)
        zi = tl.load(Z_ptr + z_idx + 1, mask=valid, other=0.0)
        dr = tl.load(DY_ptr + z_idx, mask=valid, other=0.0)
        di = tl.load(DY_ptr + z_idx + 1, mask=valid, other=0.0)

        c = tl.cos(phi)
        s = tl.sin(phi)
        r = zr * c - zi * s
        j = zr * s + zi * c
        tl.store(DZ_ptr + z_idx, amp * (dr * c + di * s), mask=valid)
        tl.store(DZ_ptr + z_idx + 1, amp * (di * c - dr * s), mask=valid)

        d_amp_t = tl.where(valid, dr * r + di * j, 0.0)
        d_phi_t = tl.where(valid & (~is_dc_self), amp * (di * r - dr * j), 0.0)

        if has_nyq:
            is_nyq = ix == (W_r - 1)
            w1 = tl.where(is_nyq, 0.5, 1.0)
            g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11 = _eval_pupil_point_bwd(
                u, v, d_amp_t * w1, d_phi_t * w1,
                inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, dc_q_factor, a1, a2, bu, bv, neg_2alpha,
            )
            iy_c = tl.where(iy == 0, 0, H - iy)
            v_c = tl.where(iy_c < half_h, iy_c, iy_c - H).to(tl.float32) * inv_h
            w2_a = tl.where(is_nyq, 0.5, 0.0)
            w2_p = tl.where(is_nyq, -0.5, 0.0)
            c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11 = _eval_pupil_point_bwd(
                u, v_c, d_amp_t * w2_a, d_phi_t * w2_p,
                inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, dc_q_factor, a1, a2, bu, bv, neg_2alpha,
            )
            g0, g1, g2, g3 = g0 + c0, g1 + c1, g2 + c2, g3 + c3
            g4, g5, g6, g7 = g4 + c4, g5 + c5, g6 + c6, g7 + c7
            g8, g9, g10, g11 = g8 + c8, g9 + c9, g10 + c10, g11 + c11
        else:
            g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11 = _eval_pupil_point_bwd(
                u, v, d_amp_t, d_phi_t,
                inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, dc_q_factor, a1, a2, bu, bv, neg_2alpha,
            )

        s0 = tl.sum(tl.sum(g0, axis=1), axis=0)
        s1 = tl.sum(tl.sum(g1, axis=1), axis=0)
        s2 = tl.sum(tl.sum(g2, axis=1), axis=0)
        s3 = tl.sum(tl.sum(g3, axis=1), axis=0)
        s4 = tl.sum(tl.sum(g4, axis=1), axis=0)
        s5 = tl.sum(tl.sum(g5, axis=1), axis=0)
        s6 = tl.sum(tl.sum(g6, axis=1), axis=0)
        s7 = tl.sum(tl.sum(g7, axis=1), axis=0)
        s8 = tl.sum(tl.sum(g8, axis=1), axis=0)
        s9 = tl.sum(tl.sum(g9, axis=1), axis=0)
        s10 = tl.sum(tl.sum(g10, axis=1), axis=0)
        s11 = tl.sum(tl.sum(g11, axis=1), axis=0)

        out_base = DP12_ptr + bc * 12
        if SINGLE_TILE:
            tl.store(out_base + 0, s0)
            tl.store(out_base + 1, s1)
            tl.store(out_base + 2, s2)
            tl.store(out_base + 3, s3)
            tl.store(out_base + 4, s4)
            tl.store(out_base + 5, s5)
            tl.store(out_base + 6, s6)
            tl.store(out_base + 7, s7)
            tl.store(out_base + 8, s8)
            tl.store(out_base + 9, s9)
            tl.store(out_base + 10, s10)
            tl.store(out_base + 11, s11)
        else:
            tl.atomic_add(out_base + 0, s0)
            tl.atomic_add(out_base + 1, s1)
            tl.atomic_add(out_base + 2, s2)
            tl.atomic_add(out_base + 3, s3)
            tl.atomic_add(out_base + 4, s4)
            tl.atomic_add(out_base + 5, s5)
            tl.atomic_add(out_base + 6, s6)
            tl.atomic_add(out_base + 7, s7)
            tl.atomic_add(out_base + 8, s8)
            tl.atomic_add(out_base + 9, s9)
            tl.atomic_add(out_base + 10, s10)
            tl.atomic_add(out_base + 11, s11)


    @triton.jit
    def _sep_local_pupil_fwd_kernel(
        X_ptr, P16_ptr, Y_ptr,
        Cr_ptr, Sr_ptr, Cc_ptr, Sc_ptr, Cinv_ptr, Sinv_ptr,
        stride_xb, stride_xc, stride_xh, stride_xw,
        stride_yb, stride_yc, stride_yh, stride_yw,
        C, ROWS, COLS,
        P: tl.constexpr, PR: tl.constexpr, EVEN_P: tl.constexpr,
    ):
        win_idx = tl.program_id(0)
        c_idx = tl.program_id(1)
        num_win = ROWS * COLS
        b_idx = win_idx // num_win
        rem = win_idx - b_idx * num_win
        wy = rem // COLS
        wx = rem - wy * COLS
        bc = win_idx * C + c_idx

        r8 = tl.arange(0, 8)
        m_p = r8 < P
        m_pr = r8 < PR
        m_pp = m_p[:, None] & m_p[None, :]
        m_ppr = m_p[:, None] & m_pr[None, :]

        y_coords = wy * P + r8[:, None]
        x_coords = wx * P + r8[None, :]
        x_val = tl.load(
            X_ptr + b_idx * stride_xb + c_idx * stride_xc + y_coords * stride_xh + x_coords * stride_xw,
            mask=m_pp, other=0.0,
        ).to(tl.float32)

        idx8 = r8[:, None] * 8 + r8[None, :]
        Cr = tl.load(Cr_ptr + idx8)
        Sr = tl.load(Sr_ptr + idx8)
        Cc = tl.load(Cc_ptr + idx8)
        Sc = tl.load(Sc_ptr + idx8)
        Cinv = tl.load(Cinv_ptr + idx8)
        Sinv = tl.load(Sinv_ptr + idx8)

        xr = tl.sum(x_val[:, :, None] * Cr[None, :, :], axis=1)
        xi = tl.sum(x_val[:, :, None] * Sr[None, :, :], axis=1)
        zr = tl.sum(Cc[:, :, None] * xr[None, :, :], axis=1) - tl.sum(Sc[:, :, None] * xi[None, :, :], axis=1)
        zi = tl.sum(Sc[:, :, None] * xr[None, :, :], axis=1) + tl.sum(Cc[:, :, None] * xi[None, :, :], axis=1)

        p_base = P16_ptr + bc * 16
        inv_du = tl.load(p_base + 0)
        inv_dv = tl.load(p_base + 1)
        co = tl.load(p_base + 2)
        si = tl.load(p_base + 3)
        p = tl.load(p_base + 4)
        inv_p = tl.load(p_base + 5)
        two_n = tl.load(p_base + 6)
        q = tl.load(p_base + 7)
        c2_q = tl.load(p_base + 8)
        a0 = tl.load(p_base + 10)
        a1 = tl.load(p_base + 11)
        a2 = tl.load(p_base + 12)
        bu = tl.load(p_base + 13)
        bv = tl.load(p_base + 14)
        neg_2alpha = tl.load(p_base + 15)

        inv_P = 1.0 / P
        half_p = (P + 1) // 2
        iy = r8[:, None]
        ix = r8[None, :]
        u = tl.where(m_ppr, ix.to(tl.float32) * inv_P, 0.0)
        v = tl.where(m_ppr, tl.where(iy < half_p, iy, iy - P).to(tl.float32) * inv_P, 0.0)

        amp, phi = _eval_pupil_point_fwd(
            u, v, inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, a0, a1, a2, bu, bv, neg_2alpha
        )
        is_dc_self = (ix == 0) & ((iy == 0) | (EVEN_P & (iy == (P // 2))))
        phi = tl.where(is_dc_self, 0.0, phi)

        if EVEN_P:
            iy_c = tl.where(iy == 0, 0, P - iy)
            v_c = tl.where(m_ppr, tl.where(iy_c < half_p, iy_c, iy_c - P).to(tl.float32) * inv_P, 0.0)
            amp_c, phi_c = _eval_pupil_point_fwd(
                u, v_c, inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, a0, a1, a2, bu, bv, neg_2alpha
            )
            is_nyq = ix == (PR - 1)
            amp = tl.where(is_nyq, 0.5 * (amp + amp_c), amp)
            phi = tl.where(is_nyq, 0.5 * (phi - phi_c), phi)

        amp = tl.where(m_ppr, amp, 0.0)
        phi = tl.where(m_ppr, phi, 0.0)
        cs = tl.cos(phi)
        sn = tl.sin(phi)
        ztr = amp * (zr * cs - zi * sn)
        zti = amp * (zr * sn + zi * cs)

        yr = (tl.sum(Cc[:, :, None] * ztr[None, :, :], axis=1) + tl.sum(Sc[:, :, None] * zti[None, :, :], axis=1)) * inv_P
        yi = (tl.sum(Cc[:, :, None] * zti[None, :, :], axis=1) - tl.sum(Sc[:, :, None] * ztr[None, :, :], axis=1)) * inv_P
        y_val = tl.sum(yr[:, :, None] * Cinv[None, :, :], axis=1) + tl.sum(yi[:, :, None] * Sinv[None, :, :], axis=1)
        tl.store(
            Y_ptr + b_idx * stride_yb + c_idx * stride_yc + y_coords * stride_yh + x_coords * stride_yw,
            y_val.to(Y_ptr.dtype.element_ty), mask=m_pp,
        )

    @triton.jit
    def _sep_local_pupil_bwd_kernel(
        X_ptr, DY_ptr, P16_ptr, DX_ptr, DP12_ptr,
        Cr_ptr, Sr_ptr, Cc_ptr, Sc_ptr, Cinv_ptr, Sinv_ptr, Mult_ptr,
        stride_xb, stride_xc, stride_xh, stride_xw,
        stride_dyb, stride_dyc, stride_dyh, stride_dyw,
        stride_dxb, stride_dxc, stride_dxh, stride_dxw,
        C, ROWS, COLS,
        P: tl.constexpr, PR: tl.constexpr, EVEN_P: tl.constexpr,
    ):
        win_idx = tl.program_id(0)
        c_idx = tl.program_id(1)
        num_win = ROWS * COLS
        b_idx = win_idx // num_win
        rem = win_idx - b_idx * num_win
        wy = rem // COLS
        wx = rem - wy * COLS
        bc = win_idx * C + c_idx

        r8 = tl.arange(0, 8)
        m_p = r8 < P
        m_pr = r8 < PR
        m_pp = m_p[:, None] & m_p[None, :]
        m_ppr = m_p[:, None] & m_pr[None, :]

        y_coords = wy * P + r8[:, None]
        x_coords = wx * P + r8[None, :]
        x_val = tl.load(
            X_ptr + b_idx * stride_xb + c_idx * stride_xc + y_coords * stride_xh + x_coords * stride_xw,
            mask=m_pp, other=0.0,
        ).to(tl.float32)
        dy_val = tl.load(
            DY_ptr + b_idx * stride_dyb + c_idx * stride_dyc + y_coords * stride_dyh + x_coords * stride_dyw,
            mask=m_pp, other=0.0,
        ).to(tl.float32)

        idx8 = r8[:, None] * 8 + r8[None, :]
        Cr = tl.load(Cr_ptr + idx8)
        Sr = tl.load(Sr_ptr + idx8)
        Cc = tl.load(Cc_ptr + idx8)
        Sc = tl.load(Sc_ptr + idx8)
        Cinv = tl.load(Cinv_ptr + idx8)
        Sinv = tl.load(Sinv_ptr + idx8)
        mult = tl.load(Mult_ptr + r8)

        xr = tl.sum(x_val[:, :, None] * Cr[None, :, :], axis=1)
        xi = tl.sum(x_val[:, :, None] * Sr[None, :, :], axis=1)
        zr = tl.sum(Cc[:, :, None] * xr[None, :, :], axis=1) - tl.sum(Sc[:, :, None] * xi[None, :, :], axis=1)
        zi = tl.sum(Sc[:, :, None] * xr[None, :, :], axis=1) + tl.sum(Cc[:, :, None] * xi[None, :, :], axis=1)

        dyr0 = tl.sum(dy_val[:, :, None] * Cr[None, :, :], axis=1)
        dyi0 = tl.sum(dy_val[:, :, None] * Sr[None, :, :], axis=1)
        dy_hat_r = tl.sum(Cc[:, :, None] * dyr0[None, :, :], axis=1) - tl.sum(Sc[:, :, None] * dyi0[None, :, :], axis=1)
        dy_hat_i = tl.sum(Sc[:, :, None] * dyr0[None, :, :], axis=1) + tl.sum(Cc[:, :, None] * dyi0[None, :, :], axis=1)

        p_base = P16_ptr + bc * 16
        inv_du = tl.load(p_base + 0)
        inv_dv = tl.load(p_base + 1)
        co = tl.load(p_base + 2)
        si = tl.load(p_base + 3)
        p = tl.load(p_base + 4)
        inv_p = tl.load(p_base + 5)
        two_n = tl.load(p_base + 6)
        q = tl.load(p_base + 7)
        c2_q = tl.load(p_base + 8)
        dc_q_factor = tl.load(p_base + 9)
        a0 = tl.load(p_base + 10)
        a1 = tl.load(p_base + 11)
        a2 = tl.load(p_base + 12)
        bu = tl.load(p_base + 13)
        bv = tl.load(p_base + 14)
        neg_2alpha = tl.load(p_base + 15)

        inv_P = 1.0 / P
        inv_P2 = inv_P * inv_P
        half_p = (P + 1) // 2
        iy = r8[:, None]
        ix = r8[None, :]
        u = tl.where(m_ppr, ix.to(tl.float32) * inv_P, 0.0)
        v = tl.where(m_ppr, tl.where(iy < half_p, iy, iy - P).to(tl.float32) * inv_P, 0.0)

        amp, phi = _eval_pupil_point_fwd(
            u, v, inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, a0, a1, a2, bu, bv, neg_2alpha
        )
        is_dc_self = (ix == 0) & ((iy == 0) | (EVEN_P & (iy == (P // 2))))
        phi = tl.where(is_dc_self, 0.0, phi)

        if EVEN_P:
            iy_c = tl.where(iy == 0, 0, P - iy)
            v_c = tl.where(m_ppr, tl.where(iy_c < half_p, iy_c, iy_c - P).to(tl.float32) * inv_P, 0.0)
            amp_c, phi_c = _eval_pupil_point_fwd(
                u, v_c, inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, a0, a1, a2, bu, bv, neg_2alpha
            )
            is_nyq = ix == (PR - 1)
            amp = tl.where(is_nyq, 0.5 * (amp + amp_c), amp)
            phi = tl.where(is_nyq, 0.5 * (phi - phi_c), phi)

        amp = tl.where(m_ppr, amp, 0.0)
        phi = tl.where(m_ppr, phi, 0.0)
        cs = tl.cos(phi)
        sn = tl.sin(phi)

        dx_hat_r = amp * (dy_hat_r * cs + dy_hat_i * sn)
        dx_hat_i = amp * (dy_hat_i * cs - dy_hat_r * sn)
        dxr0 = (tl.sum(Cc[:, :, None] * dx_hat_r[None, :, :], axis=1) + tl.sum(Sc[:, :, None] * dx_hat_i[None, :, :], axis=1)) * inv_P
        dxi0 = (tl.sum(Cc[:, :, None] * dx_hat_i[None, :, :], axis=1) - tl.sum(Sc[:, :, None] * dx_hat_r[None, :, :], axis=1)) * inv_P
        dx_val = tl.sum(dxr0[:, :, None] * Cinv[None, :, :], axis=1) + tl.sum(dxi0[:, :, None] * Sinv[None, :, :], axis=1)
        tl.store(
            DX_ptr + b_idx * stride_dxb + c_idx * stride_dxc + y_coords * stride_dxh + x_coords * stride_dxw,
            dx_val.to(DX_ptr.dtype.element_ty), mask=m_pp,
        )

        scale = mult[None, :] * inv_P2
        dr = dy_hat_r * scale
        di = dy_hat_i * scale
        r_rot = zr * cs - zi * sn
        j_rot = zr * sn + zi * cs
        d_amp_t = tl.where(m_ppr, dr * r_rot + di * j_rot, 0.0)
        d_phi_t = tl.where(m_ppr & (~is_dc_self), amp * (di * r_rot - dr * j_rot), 0.0)

        if EVEN_P:
            is_nyq = ix == (PR - 1)
            w1 = tl.where(is_nyq, 0.5, 1.0)
            g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11 = _eval_pupil_point_bwd(
                u, v, d_amp_t * w1, d_phi_t * w1,
                inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, dc_q_factor, a1, a2, bu, bv, neg_2alpha,
            )
            iy_c = tl.where(iy == 0, 0, P - iy)
            v_c = tl.where(m_ppr, tl.where(iy_c < half_p, iy_c, iy_c - P).to(tl.float32) * inv_P, 0.0)
            w2_a = tl.where(is_nyq, 0.5, 0.0)
            w2_p = tl.where(is_nyq, -0.5, 0.0)
            c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11 = _eval_pupil_point_bwd(
                u, v_c, d_amp_t * w2_a, d_phi_t * w2_p,
                inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, dc_q_factor, a1, a2, bu, bv, neg_2alpha,
            )
            g0, g1, g2, g3 = g0 + c0, g1 + c1, g2 + c2, g3 + c3
            g4, g5, g6, g7 = g4 + c4, g5 + c5, g6 + c6, g7 + c7
            g8, g9, g10, g11 = g8 + c8, g9 + c9, g10 + c10, g11 + c11
        else:
            g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11 = _eval_pupil_point_bwd(
                u, v, d_amp_t, d_phi_t,
                inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, dc_q_factor, a1, a2, bu, bv, neg_2alpha,
            )

        out_base = DP12_ptr + bc * 12
        tl.store(out_base + 0, tl.sum(tl.sum(g0, axis=1), axis=0))
        tl.store(out_base + 1, tl.sum(tl.sum(g1, axis=1), axis=0))
        tl.store(out_base + 2, tl.sum(tl.sum(g2, axis=1), axis=0))
        tl.store(out_base + 3, tl.sum(tl.sum(g3, axis=1), axis=0))
        tl.store(out_base + 4, tl.sum(tl.sum(g4, axis=1), axis=0))
        tl.store(out_base + 5, tl.sum(tl.sum(g5, axis=1), axis=0))
        tl.store(out_base + 6, tl.sum(tl.sum(g6, axis=1), axis=0))
        tl.store(out_base + 7, tl.sum(tl.sum(g7, axis=1), axis=0))
        tl.store(out_base + 8, tl.sum(tl.sum(g8, axis=1), axis=0))
        tl.store(out_base + 9, tl.sum(tl.sum(g9, axis=1), axis=0))
        tl.store(out_base + 10, tl.sum(tl.sum(g10, axis=1), axis=0))
        tl.store(out_base + 11, tl.sum(tl.sum(g11, axis=1), axis=0))


    @triton.jit
    def _tf32_local_pupil_fwd_kernel(
        X_ptr, P16_ptr, Y_ptr,
        F2d_r_ptr, F2d_i_ptr, I2d_r_ptr, I2d_i_ptr,
        stride_xb, stride_xc, stride_xh, stride_xw,
        stride_yb, stride_yc, stride_yh, stride_yw,
        C, ROWS, COLS,
        P: tl.constexpr, PR: tl.constexpr, M_FREQ: tl.constexpr, EVEN_P: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        win_idx = tl.program_id(0)
        c_tile = tl.program_id(1)
        num_win = ROWS * COLS
        b_idx = win_idx // num_win
        rem = win_idx - b_idx * num_win
        wy = rem // COLS
        wx = rem - wy * COLS

        c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        m_c = c_offs < C
        bc_offs = win_idx * C + c_offs

        n_pix: tl.constexpr = P * P
        n_freq: tl.constexpr = P * PR
        pix_offs = tl.arange(0, 64)
        freq_offs = tl.arange(0, M_FREQ)
        m_pix = pix_offs < n_pix
        m_freq = freq_offs < n_freq
        m_xc = m_pix[:, None] & m_c[None, :]
        m_fc = m_freq[:, None] & m_c[None, :]

        py = pix_offs // P
        px = pix_offs - py * P
        y_coords = wy * P + py
        x_coords = wx * P + px

        x_mat = tl.load(
            X_ptr + b_idx * stride_xb + y_coords[:, None] * stride_xh + x_coords[:, None] * stride_xw + c_offs[None, :] * stride_xc,
            mask=m_xc, other=0.0,
        ).to(tl.float32)

        f_idx = freq_offs[:, None] * 64 + pix_offs[None, :]
        i_idx = pix_offs[:, None] * M_FREQ + freq_offs[None, :]
        F_r = tl.load(F2d_r_ptr + f_idx)
        F_i = tl.load(F2d_i_ptr + f_idx)
        I_r = tl.load(I2d_r_ptr + i_idx)
        I_i = tl.load(I2d_i_ptr + i_idx)

        zr = tl.dot(F_r, x_mat, input_precision="tf32")
        zi = tl.dot(F_i, x_mat, input_precision="tf32")

        p_base = P16_ptr + bc_offs * 16
        inv_du = tl.load(p_base + 0, mask=m_c, other=1.0)[None, :]
        inv_dv = tl.load(p_base + 1, mask=m_c, other=1.0)[None, :]
        co = tl.load(p_base + 2, mask=m_c, other=1.0)[None, :]
        si = tl.load(p_base + 3, mask=m_c, other=0.0)[None, :]
        p = tl.load(p_base + 4, mask=m_c, other=2.0)[None, :]
        inv_p = tl.load(p_base + 5, mask=m_c, other=0.5)[None, :]
        two_n = tl.load(p_base + 6, mask=m_c, other=2.0)[None, :]
        q = tl.load(p_base + 7, mask=m_c, other=1.0)[None, :]
        c2_q = tl.load(p_base + 8, mask=m_c, other=0.0)[None, :]
        a0 = tl.load(p_base + 10, mask=m_c, other=1.0)[None, :]
        a1 = tl.load(p_base + 11, mask=m_c, other=0.0)[None, :]
        a2 = tl.load(p_base + 12, mask=m_c, other=0.0)[None, :]
        bu = tl.load(p_base + 13, mask=m_c, other=0.0)[None, :]
        bv = tl.load(p_base + 14, mask=m_c, other=0.0)[None, :]
        neg_2alpha = tl.load(p_base + 15, mask=m_c, other=0.0)[None, :]

        inv_P = 1.0 / P
        half_p = (P + 1) // 2
        iy = freq_offs // PR
        ix = freq_offs - iy * PR
        u = tl.where(m_freq, ix.to(tl.float32) * inv_P, 0.0)[:, None]
        v = tl.where(m_freq, tl.where(iy < half_p, iy, iy - P).to(tl.float32) * inv_P, 0.0)[:, None]

        amp, phi = _eval_pupil_point_fwd(
            u, v, inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, a0, a1, a2, bu, bv, neg_2alpha
        )
        is_dc_self = ((ix == 0) & ((iy == 0) | (EVEN_P & (iy == (P // 2)))))[:, None]
        phi = tl.where(is_dc_self, 0.0, phi)

        if EVEN_P:
            iy_c = tl.where(iy == 0, 0, P - iy)
            v_c = tl.where(m_freq, tl.where(iy_c < half_p, iy_c, iy_c - P).to(tl.float32) * inv_P, 0.0)[:, None]
            amp_c, phi_c = _eval_pupil_point_fwd(
                u, v_c, inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, a0, a1, a2, bu, bv, neg_2alpha
            )
            is_nyq = (ix == (PR - 1))[:, None]
            amp = tl.where(is_nyq, 0.5 * (amp + amp_c), amp)
            phi = tl.where(is_nyq, 0.5 * (phi - phi_c), phi)

        amp = tl.where(m_fc, amp, 0.0)
        phi = tl.where(m_fc, phi, 0.0)
        cs = tl.cos(phi)
        sn = tl.sin(phi)
        ztr = amp * (zr * cs - zi * sn)
        zti = amp * (zr * sn + zi * cs)

        y_mat = tl.dot(I_r, ztr, input_precision="tf32") + tl.dot(I_i, zti, input_precision="tf32")
        tl.store(
            Y_ptr + b_idx * stride_yb + y_coords[:, None] * stride_yh + x_coords[:, None] * stride_yw + c_offs[None, :] * stride_yc,
            y_mat.to(Y_ptr.dtype.element_ty), mask=m_xc,
        )

    @triton.jit
    def _tf32_local_pupil_bwd_kernel(
        X_ptr, DY_ptr, P16_ptr, DX_ptr, DP12_ptr,
        F2d_r_ptr, F2d_i_ptr, I2d_r_ptr, I2d_i_ptr, Mult_ptr,
        stride_xb, stride_xc, stride_xh, stride_xw,
        stride_dyb, stride_dyc, stride_dyh, stride_dyw,
        stride_dxb, stride_dxc, stride_dxh, stride_dxw,
        C, ROWS, COLS,
        P: tl.constexpr, PR: tl.constexpr, M_FREQ: tl.constexpr, EVEN_P: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        win_idx = tl.program_id(0)
        c_tile = tl.program_id(1)
        num_win = ROWS * COLS
        b_idx = win_idx // num_win
        rem = win_idx - b_idx * num_win
        wy = rem // COLS
        wx = rem - wy * COLS

        c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        m_c = c_offs < C
        bc_offs = win_idx * C + c_offs

        n_pix: tl.constexpr = P * P
        n_freq: tl.constexpr = P * PR
        pix_offs = tl.arange(0, 64)
        freq_offs = tl.arange(0, M_FREQ)
        m_pix = pix_offs < n_pix
        m_freq = freq_offs < n_freq
        m_xc = m_pix[:, None] & m_c[None, :]
        m_fc = m_freq[:, None] & m_c[None, :]

        py = pix_offs // P
        px = pix_offs - py * P
        y_coords = wy * P + py
        x_coords = wx * P + px

        x_mat = tl.load(
            X_ptr + b_idx * stride_xb + y_coords[:, None] * stride_xh + x_coords[:, None] * stride_xw + c_offs[None, :] * stride_xc,
            mask=m_xc, other=0.0,
        ).to(tl.float32)
        dy_mat = tl.load(
            DY_ptr + b_idx * stride_dyb + y_coords[:, None] * stride_dyh + x_coords[:, None] * stride_dyw + c_offs[None, :] * stride_dyc,
            mask=m_xc, other=0.0,
        ).to(tl.float32)

        f_idx = freq_offs[:, None] * 64 + pix_offs[None, :]
        i_idx = pix_offs[:, None] * M_FREQ + freq_offs[None, :]
        F_r = tl.load(F2d_r_ptr + f_idx)
        F_i = tl.load(F2d_i_ptr + f_idx)
        I_r = tl.load(I2d_r_ptr + i_idx)
        I_i = tl.load(I2d_i_ptr + i_idx)
        mult = tl.load(Mult_ptr + freq_offs)[:, None]

        zr = tl.dot(F_r, x_mat, input_precision="tf32")
        zi = tl.dot(F_i, x_mat, input_precision="tf32")
        dy_hat_r = tl.dot(F_r, dy_mat, input_precision="tf32")
        dy_hat_i = tl.dot(F_i, dy_mat, input_precision="tf32")

        p_base = P16_ptr + bc_offs * 16
        inv_du = tl.load(p_base + 0, mask=m_c, other=1.0)[None, :]
        inv_dv = tl.load(p_base + 1, mask=m_c, other=1.0)[None, :]
        co = tl.load(p_base + 2, mask=m_c, other=1.0)[None, :]
        si = tl.load(p_base + 3, mask=m_c, other=0.0)[None, :]
        p = tl.load(p_base + 4, mask=m_c, other=2.0)[None, :]
        inv_p = tl.load(p_base + 5, mask=m_c, other=0.5)[None, :]
        two_n = tl.load(p_base + 6, mask=m_c, other=2.0)[None, :]
        q = tl.load(p_base + 7, mask=m_c, other=1.0)[None, :]
        c2_q = tl.load(p_base + 8, mask=m_c, other=0.0)[None, :]
        dc_q_factor = tl.load(p_base + 9, mask=m_c, other=0.0)[None, :]
        a0 = tl.load(p_base + 10, mask=m_c, other=1.0)[None, :]
        a1 = tl.load(p_base + 11, mask=m_c, other=0.0)[None, :]
        a2 = tl.load(p_base + 12, mask=m_c, other=0.0)[None, :]
        bu = tl.load(p_base + 13, mask=m_c, other=0.0)[None, :]
        bv = tl.load(p_base + 14, mask=m_c, other=0.0)[None, :]
        neg_2alpha = tl.load(p_base + 15, mask=m_c, other=0.0)[None, :]

        inv_P = 1.0 / P
        inv_P2 = inv_P * inv_P
        half_p = (P + 1) // 2
        iy = freq_offs // PR
        ix = freq_offs - iy * PR
        u = tl.where(m_freq, ix.to(tl.float32) * inv_P, 0.0)[:, None]
        v = tl.where(m_freq, tl.where(iy < half_p, iy, iy - P).to(tl.float32) * inv_P, 0.0)[:, None]

        amp, phi = _eval_pupil_point_fwd(
            u, v, inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, a0, a1, a2, bu, bv, neg_2alpha
        )
        is_dc_self = ((ix == 0) & ((iy == 0) | (EVEN_P & (iy == (P // 2)))))[:, None]
        phi = tl.where(is_dc_self, 0.0, phi)

        if EVEN_P:
            iy_c = tl.where(iy == 0, 0, P - iy)
            v_c = tl.where(m_freq, tl.where(iy_c < half_p, iy_c, iy_c - P).to(tl.float32) * inv_P, 0.0)[:, None]
            amp_c, phi_c = _eval_pupil_point_fwd(
                u, v_c, inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, a0, a1, a2, bu, bv, neg_2alpha
            )
            is_nyq = (ix == (PR - 1))[:, None]
            amp = tl.where(is_nyq, 0.5 * (amp + amp_c), amp)
            phi = tl.where(is_nyq, 0.5 * (phi - phi_c), phi)

        amp = tl.where(m_fc, amp, 0.0)
        phi = tl.where(m_fc, phi, 0.0)
        cs = tl.cos(phi)
        sn = tl.sin(phi)

        dx_hat_r = amp * (dy_hat_r * cs + dy_hat_i * sn)
        dx_hat_i = amp * (dy_hat_i * cs - dy_hat_r * sn)
        dx_mat = tl.dot(I_r, dx_hat_r, input_precision="tf32") + tl.dot(I_i, dx_hat_i, input_precision="tf32")
        tl.store(
            DX_ptr + b_idx * stride_dxb + y_coords[:, None] * stride_dxh + x_coords[:, None] * stride_dxw + c_offs[None, :] * stride_dxc,
            dx_mat.to(DX_ptr.dtype.element_ty), mask=m_xc,
        )

        scale = mult * inv_P2
        dr = dy_hat_r * scale
        di = dy_hat_i * scale
        r_rot = zr * cs - zi * sn
        j_rot = zr * sn + zi * cs
        d_amp_t = tl.where(m_fc, dr * r_rot + di * j_rot, 0.0)
        d_phi_t = tl.where(m_fc & (~is_dc_self), amp * (di * r_rot - dr * j_rot), 0.0)

        if EVEN_P:
            is_nyq = (ix == (PR - 1))[:, None]
            w1 = tl.where(is_nyq, 0.5, 1.0)
            g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11 = _eval_pupil_point_bwd(
                u, v, d_amp_t * w1, d_phi_t * w1,
                inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, dc_q_factor, a1, a2, bu, bv, neg_2alpha,
            )
            iy_c = tl.where(iy == 0, 0, P - iy)
            v_c = tl.where(m_freq, tl.where(iy_c < half_p, iy_c, iy_c - P).to(tl.float32) * inv_P, 0.0)[:, None]
            w2_a = tl.where(is_nyq, 0.5, 0.0)
            w2_p = tl.where(is_nyq, -0.5, 0.0)
            c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11 = _eval_pupil_point_bwd(
                u, v_c, d_amp_t * w2_a, d_phi_t * w2_p,
                inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, dc_q_factor, a1, a2, bu, bv, neg_2alpha,
            )
            g0, g1, g2, g3 = g0 + c0, g1 + c1, g2 + c2, g3 + c3
            g4, g5, g6, g7 = g4 + c4, g5 + c5, g6 + c6, g7 + c7
            g8, g9, g10, g11 = g8 + c8, g9 + c9, g10 + c10, g11 + c11
        else:
            g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11 = _eval_pupil_point_bwd(
                u, v, d_amp_t, d_phi_t,
                inv_du, inv_dv, co, si, p, inv_p, two_n, q, c2_q, dc_q_factor, a1, a2, bu, bv, neg_2alpha,
            )

        out_base = DP12_ptr + bc_offs * 12
        tl.store(out_base + 0, tl.sum(g0, axis=0), mask=m_c)
        tl.store(out_base + 1, tl.sum(g1, axis=0), mask=m_c)
        tl.store(out_base + 2, tl.sum(g2, axis=0), mask=m_c)
        tl.store(out_base + 3, tl.sum(g3, axis=0), mask=m_c)
        tl.store(out_base + 4, tl.sum(g4, axis=0), mask=m_c)
        tl.store(out_base + 5, tl.sum(g5, axis=0), mask=m_c)
        tl.store(out_base + 6, tl.sum(g6, axis=0), mask=m_c)
        tl.store(out_base + 7, tl.sum(g7, axis=0), mask=m_c)
        tl.store(out_base + 8, tl.sum(g8, axis=0), mask=m_c)
        tl.store(out_base + 9, tl.sum(g9, axis=0), mask=m_c)
        tl.store(out_base + 10, tl.sum(g10, axis=0), mask=m_c)
        tl.store(out_base + 11, tl.sum(g11, axis=0), mask=m_c)


    @triton.jit
    def _fused_dual_gate_cat_nhwc_fwd_kernel(Loc_ptr, Glb_ptr, Gate_ptr, Out_ptr, NHW, C, BLOCK_C: tl.constexpr):
        row = tl.program_id(0)
        c_tile = tl.program_id(1)
        c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        valid = c_offs < C
        in_idx = row * C + c_offs
        loc = tl.load(Loc_ptr + in_idx, mask=valid, other=0.0).to(tl.float32)
        glb = tl.load(Glb_ptr + in_idx, mask=valid, other=0.0).to(tl.float32)
        gt = tl.load(Gate_ptr + in_idx, mask=valid, other=0.0).to(tl.float32)
        g = gt * tl.sigmoid(gt)
        out_base = row * (2 * C) + c_offs
        tl.store(Out_ptr + out_base, (loc * g).to(Out_ptr.dtype.element_ty), mask=valid)
        tl.store(Out_ptr + out_base + C, (glb * g).to(Out_ptr.dtype.element_ty), mask=valid)

    @triton.jit
    def _fused_dual_gate_cat_nhwc_bwd_kernel(
        Loc_ptr, Glb_ptr, Gate_ptr, DOut_ptr, DLoc_ptr, DGlb_ptr, DGate_ptr, NHW, C, BLOCK_C: tl.constexpr
    ):
        row = tl.program_id(0)
        c_tile = tl.program_id(1)
        c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        valid = c_offs < C
        in_idx = row * C + c_offs
        out_base = row * (2 * C) + c_offs
        loc = tl.load(Loc_ptr + in_idx, mask=valid, other=0.0).to(tl.float32)
        glb = tl.load(Glb_ptr + in_idx, mask=valid, other=0.0).to(tl.float32)
        gt = tl.load(Gate_ptr + in_idx, mask=valid, other=0.0).to(tl.float32)
        dloc_out = tl.load(DOut_ptr + out_base, mask=valid, other=0.0).to(tl.float32)
        dglb_out = tl.load(DOut_ptr + out_base + C, mask=valid, other=0.0).to(tl.float32)
        sig = tl.sigmoid(gt)
        g = gt * sig
        dg_dgt = sig * (1.0 + gt * (1.0 - sig))
        d_g = dloc_out * loc + dglb_out * glb
        tl.store(DLoc_ptr + in_idx, (dloc_out * g).to(DLoc_ptr.dtype.element_ty), mask=valid)
        tl.store(DGlb_ptr + in_idx, (dglb_out * g).to(DGlb_ptr.dtype.element_ty), mask=valid)
        tl.store(DGate_ptr + in_idx, (d_g * dg_dgt).to(DGate_ptr.dtype.element_ty), mask=valid)

    @triton.jit
    def _fused_swiglu_nhwc_fwd_kernel(X_ptr, Out_ptr, NHW, H_dim, BLOCK_H: tl.constexpr):
        row = tl.program_id(0)
        h_tile = tl.program_id(1)
        h_offs = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        valid = h_offs < H_dim
        in_base = row * (2 * H_dim) + h_offs
        val = tl.load(X_ptr + in_base, mask=valid, other=0.0).to(tl.float32)
        gt = tl.load(X_ptr + in_base + H_dim, mask=valid, other=0.0).to(tl.float32)
        tl.store(Out_ptr + row * H_dim + h_offs, (val * gt * tl.sigmoid(gt)).to(Out_ptr.dtype.element_ty), mask=valid)

    @triton.jit
    def _fused_swiglu_nhwc_bwd_kernel(X_ptr, DOut_ptr, DX_ptr, NHW, H_dim, BLOCK_H: tl.constexpr):
        row = tl.program_id(0)
        h_tile = tl.program_id(1)
        h_offs = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        valid = h_offs < H_dim
        in_base = row * (2 * H_dim) + h_offs
        val = tl.load(X_ptr + in_base, mask=valid, other=0.0).to(tl.float32)
        gt = tl.load(X_ptr + in_base + H_dim, mask=valid, other=0.0).to(tl.float32)
        dout = tl.load(DOut_ptr + row * H_dim + h_offs, mask=valid, other=0.0).to(tl.float32)
        sig = tl.sigmoid(gt)
        g = gt * sig
        dg = sig * (1.0 + gt * (1.0 - sig))
        tl.store(DX_ptr + in_base, (dout * g).to(DX_ptr.dtype.element_ty), mask=valid)
        tl.store(DX_ptr + in_base + H_dim, (dout * val * dg).to(DX_ptr.dtype.element_ty), mask=valid)

    @triton.jit
    def _fused_single_gate_fwd_kernel(B_ptr, G_ptr, Out_ptr, N, BLOCK_N: tl.constexpr):
        offs = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        valid = offs < N
        bv = tl.load(B_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        gt = tl.load(G_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        tl.store(Out_ptr + offs, (bv * gt * tl.sigmoid(gt)).to(Out_ptr.dtype.element_ty), mask=valid)

    @triton.jit
    def _fused_single_gate_bwd_kernel(B_ptr, G_ptr, DOut_ptr, DB_ptr, DG_ptr, N, BLOCK_N: tl.constexpr):
        offs = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        valid = offs < N
        bv = tl.load(B_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        gt = tl.load(G_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        dout = tl.load(DOut_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        sig = tl.sigmoid(gt)
        g = gt * sig
        dg = sig * (1.0 + gt * (1.0 - sig))
        tl.store(DB_ptr + offs, (dout * g).to(DB_ptr.dtype.element_ty), mask=valid)
        tl.store(DG_ptr + offs, (dout * bv * dg).to(DG_ptr.dtype.element_ty), mask=valid)

    @triton.jit
    def _fused_silu_pool_fwd_kernel(
        X_ptr, Y_ptr, stride_xb, stride_xc, stride_xh, stride_xw, C, ROWS, COLS, PH, PW, BLOCK_HW: tl.constexpr
    ):
        win_idx = tl.program_id(0)
        c_idx = tl.program_id(1)
        num_win = ROWS * COLS
        b_idx = win_idx // num_win
        rem = win_idx - b_idx * num_win
        wy = rem // COLS
        wx = rem - wy * COLS

        area = PH * PW
        acc = 0.0
        for start in range(0, area, BLOCK_HW):
            offs = start + tl.arange(0, BLOCK_HW)
            valid = offs < area
            ly = offs // PW
            lx = offs - ly * PW
            ptrs = (
                X_ptr
                + b_idx * stride_xb
                + c_idx * stride_xc
                + (wy * PH + ly) * stride_xh
                + (wx * PW + lx) * stride_xw
            )
            xv = tl.load(ptrs, mask=valid, other=0.0).to(tl.float32)
            sv = tl.where(valid, xv * tl.sigmoid(xv), 0.0)
            acc += tl.sum(sv, axis=0)
        y_idx = ((b_idx * C + c_idx) * ROWS + wy) * COLS + wx
        tl.store(Y_ptr + y_idx, acc / area)

    @triton.jit
    def _fused_silu_pool_bwd_kernel(
        X_ptr, DY_ptr, DX_ptr,
        stride_xb, stride_xc, stride_xh, stride_xw,
        stride_dxb, stride_dxc, stride_dxh, stride_dxw,
        C, ROWS, COLS, PH, PW, BLOCK_HW: tl.constexpr,
    ):
        win_idx = tl.program_id(0)
        c_idx = tl.program_id(1)
        num_win = ROWS * COLS
        b_idx = win_idx // num_win
        rem = win_idx - b_idx * num_win
        wy = rem // COLS
        wx = rem - wy * COLS

        area = PH * PW
        y_idx = ((b_idx * C + c_idx) * ROWS + wy) * COLS + wx
        dy_scaled = tl.load(DY_ptr + y_idx) / area

        for start in range(0, area, BLOCK_HW):
            offs = start + tl.arange(0, BLOCK_HW)
            valid = offs < area
            ly = offs // PW
            lx = offs - ly * PW
            x_ptrs = (
                X_ptr
                + b_idx * stride_xb
                + c_idx * stride_xc
                + (wy * PH + ly) * stride_xh
                + (wx * PW + lx) * stride_xw
            )
            dx_ptrs = (
                DX_ptr
                + b_idx * stride_dxb
                + c_idx * stride_dxc
                + (wy * PH + ly) * stride_dxh
                + (wx * PW + lx) * stride_dxw
            )
            xv = tl.load(x_ptrs, mask=valid, other=0.0).to(tl.float32)
            sig = tl.sigmoid(xv)
            dxv = dy_scaled * sig * (1.0 + xv * (1.0 - sig))
            tl.store(dx_ptrs, dxv.to(DX_ptr.dtype.element_ty), mask=valid)


def _decode_pack_forward(raw_flat: torch.Tensor, profile: str) -> torch.Tensor:
    bc = raw_flat.shape[0]
    if HAS_TRITON and raw_flat.is_cuda:
        p16 = torch.empty((bc, 16), device=raw_flat.device, dtype=torch.float32)
        b = _PROFILE_BOUNDS[profile]
        block = 128
        _fused_decode_pack_fwd_kernel[(triton.cdiv(bc, block),)](
            raw_flat, p16, bc, *b, BLOCK_BC=block
        )
        return p16
    decoded = decode(raw_flat.view(bc, 1, 12, 1, 1).float(), profile)
    return pack_decoded_params(decoded)


def _decode_backward(raw_flat: torch.Tensor, d_dec12: torch.Tensor, profile: str) -> torch.Tensor:
    bc = raw_flat.shape[0]
    if HAS_TRITON and raw_flat.is_cuda:
        d_raw = torch.empty((bc, 12), device=raw_flat.device, dtype=torch.float32)
        b = _PROFILE_BOUNDS[profile]
        block = 128
        _fused_decode_bwd_kernel[(triton.cdiv(bc, block),)](
            raw_flat, d_dec12, d_raw, bc, *b, BLOCK_BC=block
        )
        return d_raw


    b = _PROFILE_BOUNDS[profile]
    raw_f = raw_flat.float()
    d_raw = d_dec12.clone()
    slots = ((0, 0, False), (1, 0, False), (3, 1, False), (4, 2, False), (5, 3, True), (6, 4, False), (7, 4, False), (8, 4, False))
    for col, slot, is_log in slots:
        lo, hi, left, right = b[slot * 4 : slot * 4 + 4]
        t = raw_f[:, col]
        s = torch.sigmoid(t)
        dy_ds = torch.full_like(s, hi - lo)
        if left < lo:
            dy_ds = dy_ds + (40.0 * (lo - left)) * F.relu(1.0 - 20.0 * s)
        if right > hi:
            dy_ds = dy_ds + (40.0 * (right - hi)) * F.relu(20.0 * s - 19.0)
        if is_log:
            y = lo + (hi - lo) * s
            if left < lo:
                y = y - (lo - left) * F.relu(1.0 - 20.0 * s).square()
            if right > hi:
                y = y + (right - hi) * F.relu(20.0 * s - 19.0).square()
            dy_ds = dy_ds * y.exp()
        d_raw[:, col] = d_dec12[:, col] * dy_ds * (s * (1.0 - s))
    return d_raw


def _eval_pupil_point_ref_fwd(u: torch.Tensor, v: torch.Tensor, p16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_du, inv_dv, co, si = p16[:, 0, None, None], p16[:, 1, None, None], p16[:, 2, None, None], p16[:, 3, None, None]
    p, inv_p, two_n, q = p16[:, 4, None, None], p16[:, 5, None, None], p16[:, 6, None, None], p16[:, 7, None, None]
    c2_q = p16[:, 8, None, None]
    a0, a1, a2 = p16[:, 10, None, None], p16[:, 11, None, None], p16[:, 12, None, None]
    bu, bv, neg_2alpha = p16[:, 13, None, None], p16[:, 14, None, None], p16[:, 15, None, None]

    u_r = co * u + si * v
    v_r = co * v - si * u
    x = u_r * inv_du
    y = v_r * inv_dv

    ax = x.abs().clamp_min(_EPS_R)
    ay = y.abs().clamp_min(_EPS_R)
    lx = p * torch.log2(ax)
    ly = p * torch.log2(ay)
    m = torch.maximum(lx, ly)
    log2r = (m + torch.log2(torch.exp2(lx - m) + torch.exp2(ly - m))) * inv_p

    t2 = c2_q + two_n * log2r
    sp2_t = t2.clamp_min(0.0) + torch.log2(1.0 + torch.exp2(-t2.abs()))
    low = torch.exp2(-q * sp2_t)
    amp = (a2 * low + a1) * low + a0
    phi = neg_2alpha * torch.atan(bu * x + bv * y)
    return amp, phi


def _eval_pupil_point_ref_bwd(
    u: torch.Tensor, v: torch.Tensor, d_amp: torch.Tensor, d_phi: torch.Tensor, p16: torch.Tensor
) -> torch.Tensor:
    inv_du, inv_dv, co, si = p16[:, 0, None, None], p16[:, 1, None, None], p16[:, 2, None, None], p16[:, 3, None, None]
    p, inv_p, two_n, q = p16[:, 4, None, None], p16[:, 5, None, None], p16[:, 6, None, None], p16[:, 7, None, None]
    c2_q, dc_q_factor = p16[:, 8, None, None], p16[:, 9, None, None]
    a1, a2 = p16[:, 11, None, None], p16[:, 12, None, None]
    bu, bv, neg_2alpha = p16[:, 13, None, None], p16[:, 14, None, None], p16[:, 15, None, None]

    u_r = co * u + si * v
    v_r = co * v - si * u
    x = u_r * inv_du
    y = v_r * inv_dv

    abs_x, abs_y = x.abs(), y.abs()
    ax, ay = abs_x.clamp_min(_EPS_R), abs_y.clamp_min(_EPS_R)
    l2_ax, l2_ay = torch.log2(ax), torch.log2(ay)
    lx, ly = p * l2_ax, p * l2_ay
    m = torch.maximum(lx, ly)
    ex, ey = torch.exp2(lx - m), torch.exp2(ly - m)
    denom = ex + ey
    log2r = (m + torch.log2(denom)) * inv_p
    wx, wy = ex / denom, ey / denom

    t2 = c2_q + two_n * log2r
    sp2_t = t2.clamp_min(0.0) + torch.log2(1.0 + torch.exp2(-t2.abs()))
    e_neg = torch.exp2(-t2.abs())
    sig_t = torch.where(t2 >= 0.0, 1.0 / (1.0 + e_neg), e_neg / (1.0 + e_neg))
    low = torch.exp2(-q * sp2_t)
    one_m_low = 1.0 - low

    d_gl = d_amp * (low * low)
    d_gm = d_amp * (2.0 * low * one_m_low)
    d_gh = d_amp * (one_m_low * one_m_low)

    d_low = d_amp * (2.0 * a2 * low + a1)
    d_t = d_low * (-q * low * sig_t)
    d_logr = d_t * two_n
    d_n = d_t * (2.0 * _LN2 * log2r)
    d_q = d_low * low * (-(_LN2 * sp2_t) + sig_t * dc_q_factor)

    d_p = d_logr * (_LN2 * (wx * l2_ax + wy * l2_ay - log2r)) * inv_p
    sx = torch.where(x >= 0.0, 1.0, -1.0)
    sy = torch.where(y >= 0.0, 1.0, -1.0)
    d_logr_dx = torch.where(abs_x > _EPS_R, wx * sx / ax, 0.0)
    d_logr_dy = torch.where(abs_y > _EPS_R, wy * sy / ay, 0.0)

    xi = bu * x + bv * y
    at = torch.atan(xi)
    d_alpha = d_phi * (-2.0 * at)
    dphi_dxi = d_phi * (neg_2alpha / (1.0 + xi * xi))
    d_bu = dphi_dxi * x
    d_bv = dphi_dxi * y

    d_x = d_logr * d_logr_dx + dphi_dxi * bu
    d_y = d_logr * d_logr_dy + dphi_dxi * bv

    d_du = -d_x * x * inv_du
    d_dv = -d_y * y * inv_dv
    d_angle = d_x * (v_r * inv_du) - d_y * (u_r * inv_dv)

    grads = (d_du, d_dv, d_angle, d_p, d_n, d_q, d_gl, d_gm, d_gh, d_bu, d_bv, d_alpha)
    return torch.stack([g.sum(dim=(-2, -1)) for g in grads], dim=-1)


def _freq_coords_v3(
    height: int, width: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    w_r = width // 2 + 1
    iy = torch.arange(height, device=device)
    ix = torch.arange(w_r, device=device)
    half_h = (height + 1) // 2
    u = (ix.float() / width).view(1, 1, w_r).expand(1, height, w_r)
    v = (torch.where(iy < half_h, iy, iy - height).float() / height).view(1, height, 1).expand(1, height, w_r)
    iy_c = torch.where(iy == 0, torch.zeros_like(iy), height - iy)
    v_c = (torch.where(iy_c < half_h, iy_c, iy_c - height).float() / height).view(1, height, 1).expand(1, height, w_r)
    even_h = height % 2 == 0
    is_dc_self = (ix.view(1, 1, w_r) == 0) & (
        (iy.view(1, height, 1) == 0) | (even_h and (iy.view(1, height, 1) == height // 2))
    )
    return u, v, v_c, is_dc_self.expand(1, height, w_r)


def _empty_like_matched(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last):
        return torch.empty_like(x, memory_format=torch.channels_last)
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.custom_op("pupil_ops::analytical_pupil_fwd", mutates_args=())
def _analytical_pupil_fwd_op(
    spec_ri: torch.Tensor, raw_parameters: torch.Tensor, height: int, width: int, profile: str
) -> torch.Tensor:
    spec_c = spec_ri.contiguous()
    b, c, h, w_r, _ = spec_c.shape
    bc = b * c
    raw_flat = raw_parameters.contiguous().view(bc, 12)
    p16 = _decode_pack_forward(raw_flat, profile)

    if HAS_TRITON and spec_c.is_cuda:
        out = torch.empty_like(spec_c)
        block_h = 16 if h <= 16 else 32
        block_w = 16
        num_h = triton.cdiv(h, block_h)
        num_w = triton.cdiv(w_r, block_w)
        _fused_pupil_2d_fwd_kernel[(bc, num_h, num_w)](
            spec_c, p16, out, h, width, w_r, num_w,
            EVEN_H=(h % 2 == 0), EVEN_W=(width % 2 == 0), BLOCK_H=block_h, BLOCK_W=block_w,
        )
        return out

    u, v, v_c, is_dc_self = _freq_coords_v3(h, width, spec_c.device)
    amp, phi = _eval_pupil_point_ref_fwd(u, v, p16)
    phi = torch.where(is_dc_self, 0.0, phi)
    if width % 2 == 0:
        amp_c, phi_c = _eval_pupil_point_ref_fwd(u[:, :, -1:], v_c[:, :, -1:], p16)
        amp = torch.cat((amp[:, :, :-1], 0.5 * (amp[:, :, -1:] + amp_c)), dim=-1)
        phi = torch.cat((phi[:, :, :-1], 0.5 * (phi[:, :, -1:] - phi_c)), dim=-1)
    z_flat = spec_c.view(bc, h, w_r, 2)
    zr, zi = z_flat[..., 0], z_flat[..., 1]
    cs, sn = phi.cos(), phi.sin()
    return torch.stack((amp * (zr * cs - zi * sn), amp * (zr * sn + zi * cs)), dim=-1).view(b, c, h, w_r, 2)


@_analytical_pupil_fwd_op.register_fake
def _analytical_pupil_fwd_fake(
    spec_ri: torch.Tensor, raw_parameters: torch.Tensor, height: int, width: int, profile: str
) -> torch.Tensor:
    return torch.empty_like(spec_ri)


@torch.library.custom_op("pupil_ops::analytical_pupil_bwd", mutates_args=())
def _analytical_pupil_bwd_op(
    d_out: torch.Tensor, spec_ri: torch.Tensor, raw_parameters: torch.Tensor, height: int, width: int, profile: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    spec_c = spec_ri.contiguous()
    d_out_c = d_out.contiguous()
    b, c, h, w_r, _ = spec_c.shape
    bc = b * c
    raw_flat = raw_parameters.contiguous().view(bc, 12)
    p16 = _decode_pack_forward(raw_flat, profile)

    if HAS_TRITON and spec_c.is_cuda:
        d_spec = torch.empty_like(spec_c)
        block_h = 16 if h <= 16 else 32
        block_w = 16
        num_h = triton.cdiv(h, block_h)
        num_w = triton.cdiv(w_r, block_w)
        single_tile = (num_h * num_w) == 1
        d_dec12 = (
            torch.empty((bc, 12), device=spec_c.device, dtype=torch.float32)
            if single_tile
            else torch.zeros((bc, 12), device=spec_c.device, dtype=torch.float32)
        )
        _fused_pupil_2d_bwd_kernel[(bc, num_h, num_w)](
            spec_c, d_out_c, p16, d_spec, d_dec12, h, width, w_r, num_w,
            EVEN_H=(h % 2 == 0), EVEN_W=(width % 2 == 0), SINGLE_TILE=single_tile, BLOCK_H=block_h, BLOCK_W=block_w,
        )
        d_raw = _decode_backward(raw_flat, d_dec12, profile).to(raw_parameters.dtype).view(raw_parameters.shape)
        return d_spec, d_raw

    u, v, v_c, is_dc_self = _freq_coords_v3(h, width, spec_c.device)
    amp, phi = _eval_pupil_point_ref_fwd(u, v, p16)
    phi = torch.where(is_dc_self, 0.0, phi)
    if width % 2 == 0:
        amp_c, phi_c = _eval_pupil_point_ref_fwd(u[:, :, -1:], v_c[:, :, -1:], p16)
        amp = torch.cat((amp[:, :, :-1], 0.5 * (amp[:, :, -1:] + amp_c)), dim=-1)
        phi = torch.cat((phi[:, :, :-1], 0.5 * (phi[:, :, -1:] - phi_c)), dim=-1)

    z_flat = spec_c.view(bc, h, w_r, 2)
    d_flat = d_out_c.view(bc, h, w_r, 2)
    zr, zi = z_flat[..., 0], z_flat[..., 1]
    dr, di = d_flat[..., 0], d_flat[..., 1]
    cs, sn = phi.cos(), phi.sin()
    r = zr * cs - zi * sn
    j = zr * sn + zi * cs

    d_spec = torch.stack((amp * (dr * cs + di * sn), amp * (di * cs - dr * sn)), dim=-1).view(b, c, h, w_r, 2)
    d_amp_t = dr * r + di * j
    d_phi_t = torch.where(is_dc_self, 0.0, amp * (di * r - dr * j))

    if width % 2 == 0:
        d_dec12 = _eval_pupil_point_ref_bwd(u[:, :, :-1], v[:, :, :-1], d_amp_t[:, :, :-1], d_phi_t[:, :, :-1], p16)
        da_nyq, dp_nyq = 0.5 * d_amp_t[:, :, -1:], 0.5 * d_phi_t[:, :, -1:]
        d_dec12 = (
            d_dec12
            + _eval_pupil_point_ref_bwd(u[:, :, -1:], v[:, :, -1:], da_nyq, dp_nyq, p16)
            + _eval_pupil_point_ref_bwd(u[:, :, -1:], v_c[:, :, -1:], da_nyq, -dp_nyq, p16)
        )
    else:
        d_dec12 = _eval_pupil_point_ref_bwd(u, v, d_amp_t, d_phi_t, p16)
    d_raw = _decode_backward(raw_flat, d_dec12, profile).to(raw_parameters.dtype).view(raw_parameters.shape)
    return d_spec, d_raw


@_analytical_pupil_bwd_op.register_fake
def _analytical_pupil_bwd_fake(
    d_out: torch.Tensor, spec_ri: torch.Tensor, raw_parameters: torch.Tensor, height: int, width: int, profile: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(spec_ri), torch.empty_like(raw_parameters)


def _analytical_pupil_setup_context(ctx, inputs, output):
    spec_ri, raw_parameters, height, width, profile = inputs
    ctx.save_for_backward(spec_ri, raw_parameters)
    ctx.height = height
    ctx.width = width
    ctx.profile = profile


def _analytical_pupil_backward(ctx, d_out: torch.Tensor):
    spec_ri, raw_parameters = ctx.saved_tensors
    d_spec, d_raw = _analytical_pupil_bwd_op(d_out, spec_ri, raw_parameters, ctx.height, ctx.width, ctx.profile)
    return d_spec, d_raw, None, None, None


_analytical_pupil_fwd_op.register_autograd(_analytical_pupil_backward, setup_context=_analytical_pupil_setup_context)


def fused_analytical_pupil(
    spec_ri: torch.Tensor, raw_parameters: torch.Tensor, height: int, width: int, profile: str = "classification"
) -> torch.Tensor:

    return _analytical_pupil_fwd_op(spec_ri, raw_parameters, height, width, profile)


@torch.library.custom_op("pupil_ops::local_window_pupil_fwd", mutates_args=())
def _local_window_pupil_fwd_op(
    x: torch.Tensor, raw_parameters: torch.Tensor, window: int, profile: str, mode: str
) -> torch.Tensor:
    b, c, h, w = x.shape
    rows, cols = h // window, w // window
    pr = window // 2 + 1
    bc = b * rows * cols * c
    raw_flat = raw_parameters.contiguous().view(bc, 12)
    p16 = _decode_pack_forward(raw_flat, profile)

    is_cl = x.is_contiguous(memory_format=torch.channels_last)
    out = torch.empty_like(x, memory_format=torch.channels_last if is_cl else torch.contiguous_format)

    if HAS_TRITON and x.is_cuda:
        num_win_total = b * rows * cols
        if mode == "tf32_dot":
            f2d_r, f2d_i, i2d_r, i2d_i, _, m_freq = _get_2d_dft_matrices(window, x.device)
            block_c = 16
            _tf32_local_pupil_fwd_kernel[(num_win_total, triton.cdiv(c, block_c))](
                x, p16, out, f2d_r, f2d_i, i2d_r, i2d_i,
                x.stride(0), x.stride(1), x.stride(2), x.stride(3),
                out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                c, rows, cols, P=window, PR=pr, M_FREQ=m_freq, EVEN_P=(window % 2 == 0), BLOCK_C=block_c,
            )
        else:
            cr, sr, cc, sc, cinv, sinv, _ = _get_small_dft_matrices(window, x.device)
            _sep_local_pupil_fwd_kernel[(num_win_total, c)](
                x, p16, out, cr, sr, cc, sc, cinv, sinv,
                x.stride(0), x.stride(1), x.stride(2), x.stride(3),
                out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                c, rows, cols, P=window, PR=pr, EVEN_P=(window % 2 == 0),
            )
        return out

    cr, sr, cc, sc, cinv, sinv, _ = _get_small_dft_matrices(window, x.device)
    cr_p, sr_p = cr[:window, :pr], sr[:window, :pr]
    cc_p, sc_p = cc[:window, :window], sc[:window, :window]
    cinv_p, sinv_p = cinv[:pr, :window], sinv[:pr, :window]

    xw = x.float().reshape(b, c, rows, window, cols, window).permute(0, 2, 4, 1, 3, 5).reshape(-1, window, window)
    xr, xi = xw @ cr_p, xw @ sr_p
    zr, zi = cc_p @ xr - sc_p @ xi, sc_p @ xr + cc_p @ xi

    u, v, v_c, is_dc_self = _freq_coords_v3(window, window, x.device)
    amp, phi = _eval_pupil_point_ref_fwd(u, v, p16)
    phi = torch.where(is_dc_self, 0.0, phi)
    if window % 2 == 0:
        amp_c, phi_c = _eval_pupil_point_ref_fwd(u[:, :, -1:], v_c[:, :, -1:], p16)
        amp = torch.cat((amp[:, :, :-1], 0.5 * (amp[:, :, -1:] + amp_c)), dim=-1)
        phi = torch.cat((phi[:, :, :-1], 0.5 * (phi[:, :, -1:] - phi_c)), dim=-1)
    cs, sn = phi.cos(), phi.sin()
    ztr, zti = amp * (zr * cs - zi * sn), amp * (zr * sn + zi * cs)

    yr, yi = (cc_p @ ztr + sc_p @ zti) / window, (cc_p @ zti - sc_p @ ztr) / window
    yw = yr @ cinv_p + yi @ sinv_p
    y_restored = yw.view(b, rows, cols, c, window, window).permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)
    out.copy_(y_restored.to(x.dtype))
    return out


@_local_window_pupil_fwd_op.register_fake
def _local_window_pupil_fwd_fake(
    x: torch.Tensor, raw_parameters: torch.Tensor, window: int, profile: str, mode: str
) -> torch.Tensor:
    return _empty_like_matched(x)


@torch.library.custom_op("pupil_ops::local_window_pupil_bwd", mutates_args=())
def _local_window_pupil_bwd_op(
    d_out: torch.Tensor, x: torch.Tensor, raw_parameters: torch.Tensor, window: int, profile: str, mode: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    b, c, h, w = x.shape
    rows, cols = h // window, w // window
    pr = window // 2 + 1
    bc = b * rows * cols * c
    raw_flat = raw_parameters.contiguous().view(bc, 12)
    p16 = _decode_pack_forward(raw_flat, profile)

    is_cl = x.is_contiguous(memory_format=torch.channels_last)
    d_x = torch.empty_like(x, memory_format=torch.channels_last if is_cl else torch.contiguous_format)

    if HAS_TRITON and x.is_cuda:
        num_win_total = b * rows * cols
        d_dec12 = torch.empty((num_win_total * c, 12), device=x.device, dtype=torch.float32)
        if mode == "tf32_dot":
            f2d_r, f2d_i, i2d_r, i2d_i, mult_flat, m_freq = _get_2d_dft_matrices(window, x.device)
            block_c = 16
            _tf32_local_pupil_bwd_kernel[(num_win_total, triton.cdiv(c, block_c))](
                x, d_out, p16, d_x, d_dec12, f2d_r, f2d_i, i2d_r, i2d_i, mult_flat,
                x.stride(0), x.stride(1), x.stride(2), x.stride(3),
                d_out.stride(0), d_out.stride(1), d_out.stride(2), d_out.stride(3),
                d_x.stride(0), d_x.stride(1), d_x.stride(2), d_x.stride(3),
                c, rows, cols, P=window, PR=pr, M_FREQ=m_freq, EVEN_P=(window % 2 == 0), BLOCK_C=block_c,
            )
        else:
            cr, sr, cc, sc, cinv, sinv, mult = _get_small_dft_matrices(window, x.device)
            _sep_local_pupil_bwd_kernel[(num_win_total, c)](
                x, d_out, p16, d_x, d_dec12, cr, sr, cc, sc, cinv, sinv, mult,
                x.stride(0), x.stride(1), x.stride(2), x.stride(3),
                d_out.stride(0), d_out.stride(1), d_out.stride(2), d_out.stride(3),
                d_x.stride(0), d_x.stride(1), d_x.stride(2), d_x.stride(3),
                c, rows, cols, P=window, PR=pr, EVEN_P=(window % 2 == 0),
            )
        d_raw = _decode_backward(raw_flat, d_dec12, profile).to(raw_parameters.dtype).view(raw_parameters.shape)
        return d_x, d_raw

    cr, sr, cc, sc, cinv, sinv, mult = _get_small_dft_matrices(window, x.device)
    cr_p, sr_p = cr[:window, :pr], sr[:window, :pr]
    cc_p, sc_p = cc[:window, :window], sc[:window, :window]
    cinv_p, sinv_p = cinv[:pr, :window], sinv[:pr, :window]
    mult_p = mult[:pr]

    xw = x.float().reshape(b, c, rows, window, cols, window).permute(0, 2, 4, 1, 3, 5).reshape(-1, window, window)
    dyw = d_out.float().reshape(b, c, rows, window, cols, window).permute(0, 2, 4, 1, 3, 5).reshape(-1, window, window)
    xr, xi = xw @ cr_p, xw @ sr_p
    zr, zi = cc_p @ xr - sc_p @ xi, sc_p @ xr + cc_p @ xi
    dyr0, dyi0 = dyw @ cr_p, dyw @ sr_p
    dy_hat_r, dy_hat_i = cc_p @ dyr0 - sc_p @ dyi0, sc_p @ dyr0 + cc_p @ dyi0

    u, v, v_c, is_dc_self = _freq_coords_v3(window, window, x.device)
    amp, phi = _eval_pupil_point_ref_fwd(u, v, p16)
    phi = torch.where(is_dc_self, 0.0, phi)
    if window % 2 == 0:
        amp_c, phi_c = _eval_pupil_point_ref_fwd(u[:, :, -1:], v_c[:, :, -1:], p16)
        amp = torch.cat((amp[:, :, :-1], 0.5 * (amp[:, :, -1:] + amp_c)), dim=-1)
        phi = torch.cat((phi[:, :, :-1], 0.5 * (phi[:, :, -1:] - phi_c)), dim=-1)
    cs, sn = phi.cos(), phi.sin()

    dx_hat_r = amp * (dy_hat_r * cs + dy_hat_i * sn)
    dx_hat_i = amp * (dy_hat_i * cs - dy_hat_r * sn)
    dxr0, dxi0 = (cc_p @ dx_hat_r + sc_p @ dx_hat_i) / window, (cc_p @ dx_hat_i - sc_p @ dx_hat_r) / window
    dxw = dxr0 @ cinv_p + dxi0 @ sinv_p
    d_x.copy_(dxw.view(b, rows, cols, c, window, window).permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w).to(x.dtype))

    scale = mult_p.view(1, 1, pr) / (window * window)
    dr, di = dy_hat_r * scale, dy_hat_i * scale
    r_rot, j_rot = zr * cs - zi * sn, zr * sn + zi * cs
    d_amp_t = dr * r_rot + di * j_rot
    d_phi_t = torch.where(is_dc_self, 0.0, amp * (di * r_rot - dr * j_rot))

    if window % 2 == 0:
        d_dec12 = _eval_pupil_point_ref_bwd(u[:, :, :-1], v[:, :, :-1], d_amp_t[:, :, :-1], d_phi_t[:, :, :-1], p16)
        da_nyq, dp_nyq = 0.5 * d_amp_t[:, :, -1:], 0.5 * d_phi_t[:, :, -1:]
        d_dec12 = (
            d_dec12
            + _eval_pupil_point_ref_bwd(u[:, :, -1:], v[:, :, -1:], da_nyq, dp_nyq, p16)
            + _eval_pupil_point_ref_bwd(u[:, :, -1:], v_c[:, :, -1:], da_nyq, -dp_nyq, p16)
        )
    else:
        d_dec12 = _eval_pupil_point_ref_bwd(u, v, d_amp_t, d_phi_t, p16)
    d_raw = _decode_backward(raw_flat, d_dec12, profile).to(raw_parameters.dtype).view(raw_parameters.shape)
    return d_x, d_raw


@_local_window_pupil_bwd_op.register_fake
def _local_window_pupil_bwd_fake(
    d_out: torch.Tensor, x: torch.Tensor, raw_parameters: torch.Tensor, window: int, profile: str, mode: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _empty_like_matched(x), torch.empty_like(raw_parameters)


def _local_window_pupil_setup_context(ctx, inputs, output):
    x, raw_parameters, window, profile, mode = inputs
    ctx.save_for_backward(x, raw_parameters)
    ctx.window = window
    ctx.profile = profile
    ctx.mode = mode


def _local_window_pupil_backward(ctx, d_out: torch.Tensor):
    x, raw_parameters = ctx.saved_tensors
    d_x, d_raw = _local_window_pupil_bwd_op(d_out, x, raw_parameters, ctx.window, ctx.profile, ctx.mode)
    return d_x, d_raw, None, None, None


_local_window_pupil_fwd_op.register_autograd(
    _local_window_pupil_backward, setup_context=_local_window_pupil_setup_context
)


def fused_local_window_pupil(
    values: torch.Tensor,
    raw_parameters: torch.Tensor,
    window: int,
    profile: str = "classification",
    mode: str = "separable",
) -> torch.Tensor:

    return _local_window_pupil_fwd_op(values, raw_parameters, window, profile, mode)


@torch.library.custom_op("pupil_ops::dual_gate_cat_fwd", mutates_args=())
def _dual_gate_cat_fwd_op(local_out: torch.Tensor, global_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    is_cl = (
        local_out.is_contiguous(memory_format=torch.channels_last)
        and global_out.is_contiguous(memory_format=torch.channels_last)
        and gate.is_contiguous(memory_format=torch.channels_last)
    )
    b, c, h, w = local_out.shape
    if HAS_TRITON and local_out.is_cuda and is_cl:
        out = torch.empty((b, 2 * c, h, w), device=local_out.device, dtype=local_out.dtype, memory_format=torch.channels_last)
        nhw = b * h * w
        block_c = 64 if c <= 64 else (128 if c <= 128 else 256)
        _fused_dual_gate_cat_nhwc_fwd_kernel[(nhw, triton.cdiv(c, block_c))](
            local_out, global_out, gate, out, nhw, c, BLOCK_C=block_c
        )
        return out
    g = F.silu(gate.float()).to(local_out.dtype)
    return torch.cat((local_out * g, global_out * g), dim=1)


@_dual_gate_cat_fwd_op.register_fake
def _dual_gate_cat_fwd_fake(local_out: torch.Tensor, global_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    b, c, h, w = local_out.shape
    mem_fmt = torch.channels_last if local_out.is_contiguous(memory_format=torch.channels_last) else torch.contiguous_format
    return torch.empty((b, 2 * c, h, w), device=local_out.device, dtype=local_out.dtype, memory_format=mem_fmt)


@torch.library.custom_op("pupil_ops::dual_gate_cat_bwd", mutates_args=())
def _dual_gate_cat_bwd_op(
    d_out: torch.Tensor, local_out: torch.Tensor, global_out: torch.Tensor, gate: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    is_cl = (
        local_out.is_contiguous(memory_format=torch.channels_last)
        and global_out.is_contiguous(memory_format=torch.channels_last)
        and gate.is_contiguous(memory_format=torch.channels_last)
    )
    b, c, h, w = local_out.shape
    if HAS_TRITON and local_out.is_cuda and is_cl:
        d_out_cl = d_out.contiguous(memory_format=torch.channels_last)
        d_loc = torch.empty_like(local_out, memory_format=torch.channels_last)
        d_glb = torch.empty_like(global_out, memory_format=torch.channels_last)
        d_gate = torch.empty_like(gate, memory_format=torch.channels_last)
        nhw = b * h * w
        block_c = 64 if c <= 64 else (128 if c <= 128 else 256)
        _fused_dual_gate_cat_nhwc_bwd_kernel[(nhw, triton.cdiv(c, block_c))](
            local_out, global_out, gate, d_out_cl, d_loc, d_glb, d_gate, nhw, c, BLOCK_C=block_c
        )
        return d_loc, d_glb, d_gate
    d_loc_out, d_glb_out = d_out.chunk(2, dim=1)
    gt = gate.float()
    sig = torch.sigmoid(gt)
    g = gt * sig
    dg_dgt = sig * (1.0 + gt * (1.0 - sig))
    d_loc = (d_loc_out.float() * g).to(local_out.dtype)
    d_glb = (d_glb_out.float() * g).to(global_out.dtype)
    d_gate = ((d_loc_out.float() * local_out.float() + d_glb_out.float() * global_out.float()) * dg_dgt).to(gate.dtype)
    return d_loc, d_glb, d_gate


@_dual_gate_cat_bwd_op.register_fake
def _dual_gate_cat_bwd_fake(
    d_out: torch.Tensor, local_out: torch.Tensor, global_out: torch.Tensor, gate: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(local_out), torch.empty_like(global_out), torch.empty_like(gate)


def _dual_gate_cat_setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _dual_gate_cat_backward(ctx, d_out: torch.Tensor):
    local_out, global_out, gate = ctx.saved_tensors
    return _dual_gate_cat_bwd_op(d_out, local_out, global_out, gate)


_dual_gate_cat_fwd_op.register_autograd(_dual_gate_cat_backward, setup_context=_dual_gate_cat_setup_context)


def fused_dual_gate_cat(local_out: torch.Tensor, global_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return _dual_gate_cat_fwd_op(local_out, global_out, gate)


@torch.library.custom_op("pupil_ops::swiglu_fwd", mutates_args=())
def _swiglu_fwd_op(x: torch.Tensor) -> torch.Tensor:
    is_cl = x.is_contiguous(memory_format=torch.channels_last)
    b, c2, h, w = x.shape
    h_dim = c2 // 2
    if HAS_TRITON and x.is_cuda and is_cl:
        out = torch.empty((b, h_dim, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
        nhw = b * h * w
        block_h = 128 if h_dim <= 128 else 256
        _fused_swiglu_nhwc_fwd_kernel[(nhw, triton.cdiv(h_dim, block_h))](
            x, out, nhw, h_dim, BLOCK_H=block_h
        )
        return out
    val, gt = x.chunk(2, dim=1)
    return (val.float() * F.silu(gt.float())).to(x.dtype)


@_swiglu_fwd_op.register_fake
def _swiglu_fwd_fake(x: torch.Tensor) -> torch.Tensor:
    b, c2, h, w = x.shape
    mem_fmt = torch.channels_last if x.is_contiguous(memory_format=torch.channels_last) else torch.contiguous_format
    return torch.empty((b, c2 // 2, h, w), device=x.device, dtype=x.dtype, memory_format=mem_fmt)


@torch.library.custom_op("pupil_ops::swiglu_bwd", mutates_args=())
def _swiglu_bwd_op(d_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    is_cl = x.is_contiguous(memory_format=torch.channels_last)
    b, c2, h, w = x.shape
    h_dim = c2 // 2
    if HAS_TRITON and x.is_cuda and is_cl:
        d_out_cl = d_out.contiguous(memory_format=torch.channels_last)
        d_x = torch.empty_like(x, memory_format=torch.channels_last)
        nhw = b * h * w
        block_h = 128 if h_dim <= 128 else 256
        _fused_swiglu_nhwc_bwd_kernel[(nhw, triton.cdiv(h_dim, block_h))](
            x, d_out_cl, d_x, nhw, h_dim, BLOCK_H=block_h
        )
        return d_x
    val, gt = x.chunk(2, dim=1)
    gt_f = gt.float()
    sig = torch.sigmoid(gt_f)
    g = gt_f * sig
    dg = sig * (1.0 + gt_f * (1.0 - sig))
    dout_f = d_out.float()
    return torch.cat(((dout_f * g).to(x.dtype), (dout_f * val.float() * dg).to(x.dtype)), dim=1)


@_swiglu_bwd_op.register_fake
def _swiglu_bwd_fake(d_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


def _swiglu_setup_context(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])


def _swiglu_backward(ctx, d_out: torch.Tensor):
    (x,) = ctx.saved_tensors
    return _swiglu_bwd_op(d_out, x)


_swiglu_fwd_op.register_autograd(_swiglu_backward, setup_context=_swiglu_setup_context)


def fused_swiglu(x: torch.Tensor) -> torch.Tensor:
    return _swiglu_fwd_op(x)


@torch.library.custom_op("pupil_ops::single_gate_mul_fwd", mutates_args=())
def _single_gate_mul_fwd_op(branch_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    is_cl = branch_out.is_contiguous(memory_format=torch.channels_last) and gate.is_contiguous(memory_format=torch.channels_last)
    is_nchw = branch_out.is_contiguous() and gate.is_contiguous()
    if HAS_TRITON and branch_out.is_cuda and (is_cl or is_nchw):
        out = torch.empty_like(branch_out, memory_format=torch.channels_last if is_cl else torch.contiguous_format)
        n = branch_out.numel()
        _fused_single_gate_fwd_kernel[(triton.cdiv(n, 1024),)](branch_out, gate, out, n, BLOCK_N=1024)
        return out
    return (branch_out.float() * F.silu(gate.float())).to(branch_out.dtype)


@_single_gate_mul_fwd_op.register_fake
def _single_gate_mul_fwd_fake(branch_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return _empty_like_matched(branch_out)


@torch.library.custom_op("pupil_ops::single_gate_mul_bwd", mutates_args=())
def _single_gate_mul_bwd_op(
    d_out: torch.Tensor, branch_out: torch.Tensor, gate: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    is_cl = branch_out.is_contiguous(memory_format=torch.channels_last) and gate.is_contiguous(memory_format=torch.channels_last)
    is_nchw = branch_out.is_contiguous() and gate.is_contiguous()
    if HAS_TRITON and branch_out.is_cuda and (is_cl or is_nchw):
        mem_fmt = torch.channels_last if is_cl else torch.contiguous_format
        d_out_c = d_out.contiguous(memory_format=mem_fmt)
        d_b = torch.empty_like(branch_out, memory_format=mem_fmt)
        d_g = torch.empty_like(gate, memory_format=mem_fmt)
        n = branch_out.numel()
        _fused_single_gate_bwd_kernel[(triton.cdiv(n, 1024),)](branch_out, gate, d_out_c, d_b, d_g, n, BLOCK_N=1024)
        return d_b, d_g
    gt = gate.float()
    sig = torch.sigmoid(gt)
    g = gt * sig
    dg = sig * (1.0 + gt * (1.0 - sig))
    dout_f = d_out.float()
    return (dout_f * g).to(branch_out.dtype), (dout_f * branch_out.float() * dg).to(gate.dtype)


@_single_gate_mul_bwd_op.register_fake
def _single_gate_mul_bwd_fake(
    d_out: torch.Tensor, branch_out: torch.Tensor, gate: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _empty_like_matched(branch_out), _empty_like_matched(gate)


def _single_gate_mul_setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _single_gate_mul_backward(ctx, d_out: torch.Tensor):
    branch_out, gate = ctx.saved_tensors
    return _single_gate_mul_bwd_op(d_out, branch_out, gate)


_single_gate_mul_fwd_op.register_autograd(_single_gate_mul_backward, setup_context=_single_gate_mul_setup_context)


def fused_single_gate_mul(branch_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return _single_gate_mul_fwd_op(branch_out, gate)


@torch.library.custom_op("pupil_ops::silu_pool_fwd", mutates_args=())
def _silu_pool_fwd_op(projected: torch.Tensor, pool_kernel: int) -> torch.Tensor:
    b, c, h, w = projected.shape
    if pool_kernel <= 0:
        ph, pw, rows, cols = h, w, 1, 1
    else:
        ph, pw, rows, cols = pool_kernel, pool_kernel, h // pool_kernel, w // pool_kernel

    if HAS_TRITON and projected.is_cuda:
        out = torch.empty((b, c, rows, cols), device=projected.device, dtype=torch.float32)
        area = ph * pw
        block_hw = 64 if area <= 64 else (256 if area <= 256 else 1024)
        _fused_silu_pool_fwd_kernel[(b * rows * cols, c)](
            projected, out,
            projected.stride(0), projected.stride(1), projected.stride(2), projected.stride(3),
            c, rows, cols, ph, pw, BLOCK_HW=block_hw,
        )
        return out

    sv = F.silu(projected.float())
    if pool_kernel <= 0:
        return sv.mean(dim=(-2, -1), keepdim=True)
    return sv.reshape(b, c, rows, ph, cols, pw).mean(dim=(3, 5))


@_silu_pool_fwd_op.register_fake
def _silu_pool_fwd_fake(projected: torch.Tensor, pool_kernel: int) -> torch.Tensor:
    b, c, h, w = projected.shape
    rows, cols = (1, 1) if pool_kernel <= 0 else (h // pool_kernel, w // pool_kernel)
    return torch.empty((b, c, rows, cols), device=projected.device, dtype=torch.float32)


@torch.library.custom_op("pupil_ops::silu_pool_bwd", mutates_args=())
def _silu_pool_bwd_op(d_out: torch.Tensor, projected: torch.Tensor, pool_kernel: int) -> torch.Tensor:
    b, c, h, w = projected.shape
    if pool_kernel <= 0:
        ph, pw, rows, cols = h, w, 1, 1
    else:
        ph, pw, rows, cols = pool_kernel, pool_kernel, h // pool_kernel, w // pool_kernel
    d_out_c = d_out.float().contiguous()
    is_cl = projected.is_contiguous(memory_format=torch.channels_last)

    if HAS_TRITON and projected.is_cuda:
        d_x = torch.empty(projected.shape, device=projected.device, dtype=projected.dtype)
        area = ph * pw
        block_hw = 64 if area <= 64 else (256 if area <= 256 else 1024)
        _fused_silu_pool_bwd_kernel[(b * rows * cols, c)](
            projected, d_out_c, d_x,
            projected.stride(0), projected.stride(1), projected.stride(2), projected.stride(3),
            d_x.stride(0), d_x.stride(1), d_x.stride(2), d_x.stride(3),
            c, rows, cols, ph, pw, BLOCK_HW=block_hw,
        )
        return d_x

    xv = projected.float()
    sig = torch.sigmoid(xv)
    dsilu = sig * (1.0 + xv * (1.0 - sig))
    if rows == 1 and cols == 1 and ph == h and pw == w:
        d_x = (d_out_c / (ph * pw)) * dsilu
    else:
        d_x = (
            d_out_c.view(b, c, rows, 1, cols, 1).expand(b, c, rows, ph, cols, pw).reshape(b, c, h, w)
            / (ph * pw)
            * dsilu
        )
    return d_x.to(projected.dtype)


@_silu_pool_bwd_op.register_fake
def _silu_pool_bwd_fake(d_out: torch.Tensor, projected: torch.Tensor, pool_kernel: int) -> torch.Tensor:
    return torch.empty(projected.shape, device=projected.device, dtype=projected.dtype)


def _silu_pool_setup_context(ctx, inputs, output):
    projected, pool_kernel = inputs
    ctx.save_for_backward(projected)
    ctx.pool_kernel = pool_kernel


def _silu_pool_backward(ctx, d_out: torch.Tensor):
    (projected,) = ctx.saved_tensors
    return _silu_pool_bwd_op(d_out, projected, ctx.pool_kernel), None


_silu_pool_fwd_op.register_autograd(_silu_pool_backward, setup_context=_silu_pool_setup_context)


def fused_silu_global_pool(projected: torch.Tensor) -> torch.Tensor:
    return _silu_pool_fwd_op(projected, 0)


def fused_silu_window_pool(projected: torch.Tensor, pool_kernel: int) -> torch.Tensor:
    return _silu_pool_fwd_op(projected, pool_kernel)
