"""Sweep the pair-order RoPE backward kernel (rope_bwd_fp8._rope_bwd_cast_acc2_ilv_kernel) against the natural-order
one under sustained load: ms and J per call (NVML energy counter). 1 GPU."""
import os
import statistics
import sys
import time

import pynvml
import torch
import triton

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rope_bwd_fp8 as rb  # noqa: E402
import rope_fp8  # noqa: E402

S, B, H, D = 8192, 3, 32, 128
dev = "cuda"
pynvml.nvmlInit()
hdl = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())


def sustained(fn, secs=1.5):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    n = 0
    e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(hdl)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < secs:
        for _ in range(200):
            fn()
        n += 200
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(hdl)
    return dt * 1e6 / n, (e1 - e0) / n


def main():
    torch.manual_seed(0)
    inv_freq = 1.0 / (500000.0 ** (torch.arange(0, D, 2, dtype=torch.float32, device=dev) / D))
    freqs = torch.outer(torch.arange(S, device=dev, dtype=torch.float32), inv_freq)
    freqs = torch.cat((freqs, freqs), dim=-1).contiguous()
    cos, sin = rope_fp8._cos_sin(freqs)
    acc = torch.randn(B, H, S * D, device=dev).to(torch.bfloat16 if os.environ.get("BF16", "1") == "1" else torch.float32)
    dk = torch.randn(S, B, H, D, device=dev).to(torch.bfloat16)
    dv = torch.randn(S, B, H, D, device=dev).to(torch.bfloat16)
    mscale = torch.full((1,), 0.37, device=dev)
    scale = torch.full((1,), 11.0, device=dev)
    out = torch.empty((S, B, H * 3 * D), dtype=torch.float8_e5m2, device=dev)
    amax = torch.zeros(1, device=dev)
    sinv = torch.empty(1, device=dev)
    n_sm = torch.cuda.get_device_properties(dev).multi_processor_count

    def mk(kern, R, warps, ppsm, **kw):
        grid = (min(B * H * triton.cdiv(S, R), n_sm * ppsm),)
        return lambda: kern[grid](acc, mscale, dk, dv, cos, sin, out, scale, amax, sinv, S, B, H, acc.stride(1), 0.5,
                                  dk.stride(0), dk.stride(1), dk.stride(2), dv.stride(0), dv.stride(1), dv.stride(2),
                                  FMAX=57344.0, D=D, R=R, num_warps=warps, **kw)

    arms = {"natural R2 w1 p128 (production)": mk(rb._rope_bwd_cast_acc2_kernel, 2, 1, 128)}
    for split in (True, False):
        for R, warps, ppsm in ((2, 1, 128), (4, 1, 128), (4, 1, 64), (4, 2, 64), (8, 2, 64), (8, 2, 32), (8, 4, 32),
                               (2, 1, 256), (4, 1, 256)):
            arms[f"pair split={int(split)} R{R} w{warps} p{ppsm}"] = mk(rb._rope_bwd_cast_acc2_ilv_kernel, R, warps,
                                                                       ppsm, SPLIT=split)
    res = {k: [] for k in arms}
    for _ in range(3):
        for k, f in arms.items():
            try:
                res[k].append(sustained(f))
            except Exception as e:  # noqa: BLE001
                print(f"ARM {k}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
                res[k].append((float("nan"), float("nan")))
    for k, v in res.items():
        print(f"RESULT {k:36s} {statistics.median(x[0] for x in v):6.1f} us  {statistics.median(x[1] for x in v) * 1e3:6.1f} mJ  "
              f"({' '.join(f'{x[1] * 1e3:.0f}' for x in v)})", flush=True)


if __name__ == "__main__":
    main()
