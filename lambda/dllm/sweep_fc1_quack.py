"""Config sweep for fc1_swiglu_quack (1 B200): each config timed in 5 rounds alternating with the stock path
(cuBLAS + swiglu_fp8.swiglu_fwd), medians reported, so node-level clock/power drift hits both equally."""

import itertools
import os
import statistics
import sys

import torch
import transformer_engine.pytorch  # noqa: F401
import transformer_engine_torch as tex
from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import swiglu_fp8  # noqa: E402
import fc1_swiglu_quack as fq  # noqa: E402
from quack.gemm_config import GemmConfig  # noqa: E402

M, K, F = 24576, 4096, 12288
N = 2 * F
dev = "cuda"
torch.manual_seed(0)
x8 = (torch.randn(M, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
w8 = (torch.randn(N, K, device=dev) * 0.5).to(torch.float8_e4m3fn)
sx, sw = torch.tensor([0.02], device=dev), torch.tensor([0.01], device=dev)
alpha = sx * sw
ys, ya = torch.full((1,), 2.4e6, device=dev), torch.zeros(1, device=dev)
h = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
y8 = torch.empty(M, F, dtype=torch.float8_e4m3fn, device=dev)
q = Float8Quantizer(torch.full((1,), 2.4e6, device=dev), torch.zeros(1, device=dev), tex.DType.kFloat8E4M3)


def bench(fn, n=20):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n * 1e3


stock = lambda: swiglu_fp8.swiglu_fwd(torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16), q)  # noqa: E731
cands = [None]
for (tm, cm), tn, cn, dyn in itertools.product([(128, 1), (128, 2), (256, 2)], [128, 192, 256], [1, 2], [True, False]):
    if tm == 256 and cn == 2 and tn == 256:
        continue
    cands.append(GemmConfig(tile_m=tm, tile_n=tn, cluster_m=cm, cluster_n=cn, pingpong=False,
                            is_dynamic_persistent=dyn, device_capacity=10, max_swizzle_size=8))
res = []
for cfg in cands:
    f = lambda cfg=cfg: fq.fc1_swiglu(x8, w8, alpha, ys, ya, h=h, y8=y8, config=cfg)  # noqa: E731
    try:
        f()
        torch.cuda.synchronize()
        ok = torch.equal(torch.cat([h[:, 0::2], h[:, 1::2]], 1),
                         torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16))
    except Exception as e:  # noqa: BLE001
        print(f"{cfg}: FAILED {type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}", flush=True)
        continue
    ts, tf = [], []
    for _ in range(5):
        ts.append(bench(stock))
        tf.append(bench(f))
    s_, f_ = statistics.median(ts), statistics.median(tf)
    name = "default" if cfg is None else f"{cfg.tile_m}x{cfg.tile_n} c{cfg.cluster_m}x{cfg.cluster_n} dyn={int(cfg.is_dynamic_persistent)}"
    print(f"{name}: fused {f_:.1f} us (min {min(tf):.1f} max {max(tf):.1f}) | stock {s_:.1f} us | "
          f"saves {s_ - f_:.1f} us ({f_ / s_:.3f}x) h_ok={ok}", flush=True)
    res.append((f_ - s_, name))
res.sort()
print("best:", res[:3])
