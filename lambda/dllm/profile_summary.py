#!/usr/bin/env python3
"""Summarize a PyTorch profiler chrome trace (Bridge `profiling.use_pytorch_profiler`) into a GPU step breakdown.

    python3 profile_summary.py <run_dir>/torch_profile/rank-0.json.gz [--top 40]

Buckets GPU kernel time the same way as the Lambda MoE whitepaper breakdowns (GEMM, attention, elementwise,
memory ops, comms, ...) and reports GPU idle time on the busiest stream. Times are summed over the profiled
window; percentages are of the profiled wall time on the compute stream.
"""

import argparse
import gzip
import json
import re
from collections import defaultdict

BUCKETS = [  # first match wins; patterns are matched against the lower-cased kernel name
    ("comms (NCCL)", r"nccl"),
    ("attention (cuDNN / flash)", r"fmha|flash|cudnn.*(attn|sdpa)|sm100_fprop|sm100_dgrad|attention|_attn_"),
    ("GEMM", r"gemm|nvjet|cutlass|cublas|matmul|xmma|sm90_|sm100_.*(tn|nt|nn)"),
    ("MXFP8 / FP8 cast + transpose", r"quantiz|cast|mxfp8|fp8|amax|scale"),
    ("norm (RMSNorm)", r"rmsnorm|layernorm|norm_"),
    ("RoPE", r"rope|rotary"),
    ("SwiGLU / activation", r"swiglu|silu|gelu|act"),
    ("cross entropy / softmax", r"cross_entropy|softmax|logsumexp|xent"),
    ("optimizer (Adam)", r"adam|multi_tensor|l2norm"),
    ("memory ops (copy / fill)", r"memcpy|memset|copy|fill|cat|transpose|clone|index|gather|scatter"),
    ("elementwise / reduce (torch)", r"elementwise|vectorized|unrolled|reduce|triton"),
]


def bucket(name: str) -> str:
    n = name.lower()
    for label, pat in BUCKETS:
        if re.search(pat, n):
            return label
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args()
    op = gzip.open if a.trace.endswith(".gz") else open
    with op(a.trace, "rt") as f:
        events = json.load(f)["traceEvents"]

    gpu = [e for e in events if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not gpu:
        raise SystemExit("no GPU events in trace")
    by_stream = defaultdict(list)
    for e in gpu:
        by_stream[(e.get("pid"), e.get("tid"))].append(e)

    # compute stream = the stream with the most non-NCCL kernel time
    def busy(evts):
        return sum(e["dur"] for e in evts if "nccl" not in e["name"].lower())

    main_key = max(by_stream, key=lambda k: busy(by_stream[k]))
    main = sorted(by_stream[main_key], key=lambda e: e["ts"])
    t0, t1 = main[0]["ts"], max(e["ts"] + e["dur"] for e in main)
    wall = t1 - t0

    # union of busy intervals on the compute stream -> idle = wall - busy
    busy_us, cur_s, cur_e = 0.0, None, None
    for e in main:
        s, en = e["ts"], e["ts"] + e["dur"]
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy_us += cur_e - cur_s
            cur_s, cur_e = s, en
        else:
            cur_e = max(cur_e, en)
    busy_us += cur_e - cur_s

    cat_t = defaultdict(float)
    cat_n = defaultdict(int)
    for e in main:
        b = bucket(e["name"])
        cat_t[b] += e["dur"]
        cat_n[b] += 1
    nccl_other = sum(e["dur"] for k, v in by_stream.items() if k != main_key for e in v if "nccl" in e["name"].lower())

    print(f"trace: {a.trace}")
    print(f"streams with GPU work: {len(by_stream)}; compute stream {main_key}: {len(main)} kernels")
    print(f"profiled wall on compute stream: {wall/1e3:,.1f} ms; busy {busy_us/1e3:,.1f} ms; "
          f"idle {100*(wall-busy_us)/wall:.1f}%")
    print(f"NCCL on other streams (overlapped unless the compute stream waits): {nccl_other/1e3:,.1f} ms\n")
    print(f"{'bucket':34s} {'ms':>10s} {'% wall':>8s} {'#kernels':>9s}")
    for b, t in sorted(cat_t.items(), key=lambda x: -x[1]):
        print(f"{b:34s} {t/1e3:10.1f} {100*t/wall:7.1f}% {cat_n[b]:9d}")
    print(f"{'idle (compute stream)':34s} {(wall-busy_us)/1e3:10.1f} {100*(wall-busy_us)/wall:7.1f}%")

    agg = defaultdict(lambda: [0.0, 0])
    for e in main:
        k = re.sub(r"<.*", "", e["name"])[:110]
        agg[k][0] += e["dur"]
        agg[k][1] += 1
    print(f"\ntop {a.top} kernels on the compute stream:")
    for k, (t, n) in sorted(agg.items(), key=lambda x: -x[1][0])[: a.top]:
        print(f"{t/1e3:9.1f} ms {100*t/wall:5.1f}% x{n:<6d} [{bucket(k)}] {k}")


if __name__ == "__main__":
    main()
