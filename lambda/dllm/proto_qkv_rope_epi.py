"""Probe: QKV FP8 GEMM with RoPE + delayed-scaled FP8 cast in a quack (SM100) epilogue (retry of item 5 for cs72).

Production (cs72), per layer per micro-batch (M 24576, N 12288, K 4096):
  cuBLAS QKV GEMM -> mixed QKV bf16;  rope_fp8._rope_cast_delayed_kernel reads it, applies RoPE, writes FP8 Q/K/V
  with the delayed scale and records this call's amax.
Fused: the GEMM epilogue rotates the fp32 accumulator pairs and stores FP8 directly (D is FP8); no bf16 QKV is
written or re-read. The scale is known before the GEMM (delayed scaling), so only the amax of this call has to
come out (per-tile partials). Weight rows are permuted so RoPE pairs (d, d + 64) sit in adjacent accumulator
columns (acc_pair); the output is in that permuted column order (this probe only measures energy and numerics).

Arms: cuBLAS + delayed kernel (production), exact cos/sin table epilogues at several tile shapes, quack's in-kernel
MUFU sincos epilogue, and floors (plain quack GEMM writing FP8 / bf16). Energy from the NVML counter under
sustained load, arms interleaved over ROUNDS rounds.
"""
import os
import statistics
import sys
import time

import pynvml
import torch
import triton

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quack_mixed_fp8  # noqa: E402

quack_mixed_fp8.install()
from quack.epilogue.frontend import gemm_epilogue  # noqa: E402
from quack.epilogue.math import pack, unpack  # noqa: E402
from quack.epilogue.ops import ColVecLoad, ColVecReduce, RowVecLoad, Scalar  # noqa: E402
from quack.epilogue.rotary import _angle_turns, _ff_turns_head, _sincos_turns, rotary_cos_sin_load  # noqa: E402
from quack.gemm_config import GemmConfig  # noqa: E402

import quack_ptx as qp  # noqa: E402
import rope_fp8  # noqa: E402

S, B, H, D, K = 8192, 3, 32, 128, 4096
M, N = S * B, 3 * H * D
dev = "cuda"
SECS = float(os.environ.get("SECS", 2.0))
ROUNDS = int(os.environ.get("ROUNDS", 3))
pynvml.nvmlInit()
hdl = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
AMAX = {"reduces": {"amax": ColVecReduce("amax", combine="max_abs")}}


def _table_epi(tma=True, amax=True, exact=False):
    """asc = alpha (FP8 dequant) * delayed scale; D gets the scaled RoPE'd values (FP8 store), amax the scaled ones."""
    ops = {"asc": Scalar("asc"), "cs": rotary_cos_sin_load("cs", tma=tma)}
    kw = dict(AMAX) if amax else {}
    if exact:  # bf16 rounding of the GEMM output and of the RoPE'd value, Triton's FMA sequence (as production)
        ops = {"alpha": Scalar("alpha"), "sc": Scalar("sc"), "cs": rotary_cos_sin_load("cs", tma=tma)}

        @qp.lanes
        def rope_tri(x1, x2, c, s):
            o1 = qp._s("{ .reg .f32 q; mul.rn.f32 q, $2, $4; neg.f32 q, q; fma.rn.f32 $0, $1, $3, q; }", x1, x2, c, s)
            o2 = qp._s("{ .reg .f32 p; mul.rn.f32 p, $2, $3; fma.rn.f32 $0, $1, $4, p; }", x1, x2, c, s)
            return o1, o2

        @gemm_epilogue(ops=ops, mode="acc_pair", vectorize=False, **kw)
        def epi(acc, alpha, sc, cs):
            g1, g2 = unpack(acc * alpha)
            g1, g2 = qp.round_bf16(g1), qp.round_bf16(g2)
            c, s = unpack(cs)
            o1, o2 = rope_tri(g1, g2, c, s)
            r1, r2 = qp.round_bf16(o1), qp.round_bf16(o2)
            out = {"D": pack(r1 * sc, r2 * sc)}
            if amax:
                out["amax"] = (r1, r2)
            return out

        return epi

    @gemm_epilogue(ops=ops, mode="acc_pair", **kw)
    def epi(acc, asc, cs):
        x1, x2 = unpack(acc * asc)
        c, s = unpack(cs)
        o1, o2 = x1 * c - x2 * s, x1 * s + x2 * c
        out = {"D": pack(o1, o2)}
        if amax:
            out["amax"] = (o1, o2)
        return out

    return epi


@gemm_epilogue(ops={"asc": Scalar("asc"), "pos": ColVecLoad("pos"), "freq": RowVecLoad("freq")}, mode="acc_pair",
               **AMAX)
def mufu_epi(acc, asc, pos, freq):
    x1, x2 = unpack(acc * asc)
    s, c = _sincos_turns(*_angle_turns(pos, freq))
    o1, o2 = x1 * c - x2 * s, x1 * s + x2 * c
    return {"D": pack(o1, o2), "amax": (o1, o2)}


@gemm_epilogue(ops={"asc": Scalar("asc")}, mode="acc_pair")
def plain_epi(acc, asc):
    g1, g2 = unpack(acc * asc)
    return {"D": pack(g1, g2)}


@gemm_epilogue(ops={"asc": Scalar("asc")}, mode="acc_pair", **AMAX)
def plain_amax_epi(acc, asc):
    g1, g2 = unpack(acc * asc)
    return {"D": pack(g1, g2), "amax": (g1, g2)}


def ev_time(fn, n=10):
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


def sustained(fn, ms_hint):
    n = max(20, int(SECS * 1e3 / ms_hint))
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(hdl)
    t0 = time.perf_counter()
    clk = []
    for i in range(n):
        fn()
        if i % max(1, n // 10) == 0:
            clk.append(pynvml.nvmlDeviceGetClockInfo(hdl, pynvml.NVML_CLOCK_SM))
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(hdl)
    return dt * 1e3 / n, (e1 - e0) / 1e3 / n, statistics.mean(clk)


def main():
    torch.manual_seed(0)
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
    sx, sw = 448.0 / x.abs().max().float(), 448.0 / w.abs().max().float()
    x8 = (x.float() * sx).to(torch.float8_e4m3fn)
    w8 = (w.float() * sw).to(torch.float8_e4m3fn)
    del x, w
    sxi, swi = (1.0 / sx).reshape(1), (1.0 / sw).reshape(1)
    alpha = (sxi * swi).reshape(1).contiguous()

    inv_freq = 1.0 / (500000.0 ** (torch.arange(0, D, 2, dtype=torch.float32, device=dev) / D))
    freqs = torch.outer(torch.arange(S, device=dev, dtype=torch.float32), inv_freq)
    freqs = torch.cat((freqs, freqs), dim=-1).contiguous()  # [S, D], as MCore's emb
    cos, sin = torch.cos(freqs), torch.sin(freqs)

    # permuted column n' of head h, block t (q, k, v), pair j, lane i <- natural column h*384 + t*128 + i*64 + j
    n = torch.arange(N, device=dev)
    h, t, j, i = n // (3 * D), (n % (3 * D)) // D, (n % D) // 2, n % 2
    perm = h * 3 * D + t * D + i * (D // 2) + j
    w8p = w8.view(torch.uint8)[perm].view(torch.float8_e4m3fn).contiguous()
    cs_s = torch.stack([cos[:, : D // 2], sin[:, : D // 2]], dim=-1).reshape(S, D)  # (cos_j, sin_j) interleaved
    vid = torch.stack([torch.ones(S, D // 2, device=dev), torch.zeros(S, D // 2, device=dev)], -1).reshape(S, D)
    table = torch.cat([cs_s, cs_s, vid], dim=1).repeat_interleave(B, dim=0).contiguous()  # [M, 384]
    hd = _ff_turns_head(inv_freq)
    freq = torch.cat([hd, hd, torch.zeros_like(hd)]).repeat(H).float().contiguous()
    pos = (torch.arange(M, device=dev) // B).float().contiguous()

    # ---- production path and its reference output
    def cublas():
        return torch._scaled_mm(x8, w8.t(), scale_a=sxi, scale_b=swi, out_dtype=torch.bfloat16)

    mixed = cublas()
    n_rows = M * H
    hist = torch.zeros(rope_fp8.QKV_HIST, dtype=torch.float32, device=dev)
    rope_fp8._rope_amax_kernel[(1024,)](mixed, cos, sin, hist[0:1], n_rows, B * H, D=D, BLOCK_R=16, num_warps=4)
    amax_ref = hist[0].item()
    scale = torch.tensor([448.0 / amax_ref], dtype=torch.float32, device=dev)
    asc = (alpha * scale).contiguous()
    ref8 = torch.empty((3, S, B, H, D), dtype=torch.float8_e4m3fn, device=dev)
    sinv = torch.empty(1, dtype=torch.float32, device=dev)
    cb = rope_fp8.CFG["cast_block"]

    def delayed(src=None, out=ref8):
        rope_fp8._rope_cast_delayed_kernel[(triton.cdiv(n_rows, cb),)](
            mixed if src is None else src, cos, sin, hist, 1, 2, sinv, out, n_rows, B * H,
            D=D, BLOCK_R=cb, HIST=rope_fp8.QKV_HIST, num_warps=rope_fp8.CFG["cast_warps"])

    delayed()
    torch.cuda.synchronize()
    print(f"amax {amax_ref:.6g}, delayed scale {scale.item():.6g}, scale_inv ok {abs(sinv.item() * scale.item() - 1) < 1e-6}, "
          f"hist[1] {hist[1].item():.6g}", flush=True)
    ref_nat = ref8.view(torch.uint8).view(3, M, H, D).permute(1, 2, 0, 3).reshape(M, N)  # natural [h, t, d] columns
    ref_perm = ref_nat[:, perm].contiguous()  # what a fused epilogue should write
    ref_f = ref_perm.view(torch.float8_e4m3fn).float()

    def check(name, out8, res):
        got = out8.view(torch.uint8)
        diff = got != ref_perm
        gf = out8.float()
        one = ((gf - ref_f).abs() > 0)
        a = res["amax"].amax().item() / scale.item() if res is not None and "amax" in res else float("nan")
        blk = diff.view(M, H, 3, D).float().mean(dim=(0, 1, 3)).tolist()
        print(f"CHECK {name:26s} FP8 codes differing {diff.float().mean().item():.3e} (q {blk[0]:.2e} k {blk[1]:.2e} "
              f"v {blk[2]:.2e}), values differing {one.float().mean().item():.3e}, max |diff| in codes-of-scale "
              f"{(gf - ref_f).abs().max().item():.3g}, amax {a:.6g} vs {amax_ref:.6g}", flush=True)

    out8 = torch.empty(M, N, dtype=torch.float8_e4m3fn, device=dev)
    out16 = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
    arms = {
        "cublas gemm (bf16)": lambda: cublas(),
        "delayed rope-cast pass": lambda: delayed(),
        "PROD cublas + pass": lambda: delayed(cublas()),
    }

    def add(name, fn, numerics=True):
        try:
            res = fn()
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            print(f"ARM {name}: FAILED {type(e).__name__}: {str(e)[:500]}", flush=True)
            return
        if numerics:
            check(name, out8, res)
        arms[name] = fn

    cfgs = {
        "256x192 c2": GemmConfig(tile_m=256, tile_n=192, cluster_m=2, pingpong=False, device_capacity=10),
        "128x192 c2 pp": GemmConfig(tile_m=128, tile_n=192, cluster_m=2, pingpong=True, device_capacity=10),
        "256x128 c2": GemmConfig(tile_m=256, tile_n=128, cluster_m=2, pingpong=False, device_capacity=10),
        "256x256 c2": GemmConfig(tile_m=256, tile_n=256, cluster_m=2, pingpong=False, device_capacity=10),
    }
    want = os.environ.get("ARMS", "all")
    add("quack plain bf16 default", lambda: plain_epi(x8, w8p.t(), None, out={"D": out16}, store_d=True, asc=alpha),
        numerics=False)
    add("quack plain fp8 default", lambda: plain_epi(x8, w8p.t(), None, out={"D": out8}, store_d=True, asc=asc),
        numerics=False)
    add("quack plain fp8+amax", lambda: plain_amax_epi(x8, w8p.t(), None, out={"D": out8}, store_d=True, asc=asc),
        numerics=False)
    for cname in ("256x192 c2", "128x192 c2 pp", "256x128 c2"):
        cfg = cfgs[cname]
        for tma in (True, False):
            epi = _table_epi(tma=tma)
            add(f"table {cname} {'tma' if tma else 'ldg'}",
                lambda epi=epi, cfg=cfg: epi(x8, w8p.t(), None, out={"D": out8}, store_d=True, asc=asc, cs=table,
                                             config=cfg))
    epi_na = _table_epi(tma=True, amax=False)
    add("table 256x192 tma no-amax",
        lambda: epi_na(x8, w8p.t(), None, out={"D": out8}, store_d=True, asc=asc, cs=table, config=cfgs["256x192 c2"]))
    if want == "all":
        epi_ex = _table_epi(tma=True, exact=True)
        add("table-exact 256x192 tma",
            lambda: epi_ex(x8, w8p.t(), None, out={"D": out8}, store_d=True, alpha=alpha, sc=scale, cs=table,
                           config=cfgs["256x192 c2"]))
    add("mufu default", lambda: mufu_epi(x8, w8p.t(), None, out={"D": out8}, store_d=True, asc=asc, pos=pos,
                                         freq=freq))
    for cname in ("256x256 c2", "256x192 c2"):
        add(f"mufu {cname}", lambda cfg=cfgs[cname]: mufu_epi(x8, w8p.t(), None, out={"D": out8}, store_d=True,
                                                              asc=asc, pos=pos, freq=freq, config=cfg))
    arms["PROD cublas + pass (again)"] = arms["PROD cublas + pass"]

    hint = {k: ev_time(f) for k, f in arms.items()}
    res = {k: [] for k in arms}
    for _ in range(ROUNDS):
        for k, f in arms.items():
            res[k].append(sustained(f, hint[k]))
    base = statistics.median(x[1] for x in res["PROD cublas + pass"] + res["PROD cublas + pass (again)"])
    for k, v in res.items():
        ms = statistics.median(x[0] for x in v)
        jj = statistics.median(x[1] for x in v)
        clk = statistics.median(x[2] for x in v)
        js = " ".join(f"{x[1]:.3f}" for x in v)
        print(f"RESULT {k:28s} idle {hint[k]:6.3f} ms  load {ms:6.3f} ms  {jj:6.3f} J ({js})  {jj / (ms / 1e3):4.0f} W  "
              f"{clk:5.0f} MHz  {100 * (jj / base - 1):+5.1f}% vs PROD", flush=True)


if __name__ == "__main__":
    main()
