"""Energy and time per FP8 GEMM at LLaDA-8B training shapes: cuBLAS (torch._scaled_mm, what TE's cublasLt path
uses) vs quack configs (1 B200).

Training is power-capped (~990 W, SM clock ~1.35-1.65 GHz under load), so a GEMM backend only shortens the step if
it needs fewer joules per FLOP. For each shape: a quick idle-GPU time screen of every SM100 quack config, then the
best QUACK_TOP configs and cuBLAS are measured under sustained load (each ~SECS seconds back-to-back, NVML energy
counter), in ROUNDS alternating rounds. Prints per shape: ms/call, J/call, TFLOP/J, average SM clock, and
the best quack config vs cuBLAS.

Shapes per micro-batch (MBS 3 x 8192 = 24576 tokens), all operands K-major E4M3, BF16 output:
  fwd   qkv / o / fc1 / fc2,  dgrad qkv / o / fc1,  wgrad qkv / o / fc1 / fc2 (K = tokens).
"""
import os
import statistics
import sys
import time

import pynvml
import torch

from quack.gemm_config import GemmConfig, get_all_configs
from quack.gemm_interface import gemm_tuned

qgemm = gemm_tuned.fn  # bypass the autotuner: run exactly the given config (None = quack's nvMMH heuristic)

T, Hd, F, QKV = 24576, 4096, 12288, 12288
SHAPES = {  # name: (M, N, K)
    "fwd_qkv": (T, QKV, Hd), "fwd_o": (T, Hd, Hd), "fwd_fc1": (T, 2 * F, Hd), "fwd_fc2": (T, Hd, F),
    "dgrad_qkv": (T, Hd, QKV), "dgrad_o": (T, Hd, Hd), "dgrad_fc1": (T, Hd, 2 * F),
    "wgrad_qkv": (QKV, Hd, T), "wgrad_o": (Hd, Hd, T), "wgrad_fc1": (2 * F, Hd, T), "wgrad_fc2": (Hd, F, T),
}
ONLY = os.environ.get("SHAPES")
SECS = float(os.environ.get("SECS", 2.0))
ROUNDS = int(os.environ.get("ROUNDS", 3))
TOP = int(os.environ.get("QUACK_TOP", 3))
dev = "cuda"
pynvml.nvmlInit()
hdl = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())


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


def cfg_str(c):
    if c is None:
        return "quack nvMMH default"
    return (f"{c.tile_m}x{c.tile_n} cl{c.cluster_m}x{c.cluster_n} pp{int(c.pingpong)} "
            f"dyn{int(c.is_dynamic_persistent)} sw{c.max_swizzle_size}")


sm100 = [c for c in get_all_configs() if c.device_capacity == 10 and getattr(c, "split_k", 1) == 1
         and not c.swap_ab and not c.use_tma_gather]
print(f"{len(sm100)} SM100 quack configs; SECS={SECS} ROUNDS={ROUNDS} TOP={TOP}", flush=True)

for name, (M, N, K) in SHAPES.items():
    if ONLY and name not in ONLY.split(","):
        continue
    flops = 2 * M * N * K
    torch.manual_seed(0)
    a = (torch.randn(M, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
    b = (torch.randn(N, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
    sa, sb = torch.tensor(0.02, device=dev), torch.tensor(0.01, device=dev)
    alpha = sa * sb
    out = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
    ref = torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
    cub = lambda: torch._scaled_mm(a, b.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)  # noqa: E731

    screen = []
    for c in [None] + sm100:
        f = lambda c=c: qgemm(a, b.t(), out, alpha=alpha, config=c)  # noqa: E731
        try:
            f()
            torch.cuda.synchronize()
            if not torch.allclose(out.float(), ref.float(), rtol=2e-2, atol=1e-1):
                continue
            screen.append((ev_time(f), c, f))
        except Exception:  # config not valid for this shape / dtype
            torch.cuda.synchronize()
    screen.sort(key=lambda r: r[0])
    t_cub = ev_time(cub)
    print(f"\n== {name} M={M} N={N} K={K}  {flops / 1e12:.2f} TFLOP; idle screen: cuBLAS {t_cub:.3f} ms, "
          f"{len(screen)} quack configs ok, best {screen[0][0]:.3f} ms ({cfg_str(screen[0][1])})", flush=True)
    cands = [("cuBLAS", cub, t_cub)] + [(cfg_str(c), f, t) for t, c, f in screen[:TOP]]
    res = {lab: [] for lab, _, _ in cands}
    for _ in range(ROUNDS):
        for lab, f, t in cands:
            res[lab].append(sustained(f, t))
    base_j = statistics.median(r[1] for r in res["cuBLAS"])
    base_ms = statistics.median(r[0] for r in res["cuBLAS"])
    for lab, _, _ in cands:
        ms = statistics.median(r[0] for r in res[lab])
        j = statistics.median(r[1] for r in res[lab])
        clk = statistics.median(r[2] for r in res[lab])
        print(f"RESULT {name:10s} {lab:34s} {ms:7.3f} ms ({ms / base_ms:5.3f}x)  {j:6.3f} J ({j / base_j:5.3f}x)  "
              f"{flops / (ms / 1e3) / 1e12:5.0f} TFLOP/s  {flops / j / 1e12:5.2f} TFLOP/J  {j / (ms / 1e3):4.0f} W  "
              f"{clk:5.0f} MHz", flush=True)
    del a, b, out, ref
    torch.cuda.empty_cache()
