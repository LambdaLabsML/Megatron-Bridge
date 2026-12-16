#!/usr/bin/env python3
"""Kernel-group shares inside one steady micro-batch window of a PyTorch profiler trace.

    python3 profile_window.py <run_dir>/torch_profile/rank-0.json.gz

The window runs from the first to the second cross_entropy_backward kernel (backward of micro-batch 1 + forward of
micro-batch 2), so step-boundary work (optimizer, grad-sync tail, allocator growth in early steps) is excluded.
profile_summary.py reports the whole profiled step instead.
"""
import gzip, json, sys, re, collections
ev = json.load(gzip.open(sys.argv[1]))["traceEvents"]
k = sorted([e for e in ev if e.get("ph")=="X" and e.get("cat") in ("kernel","gpu_memcpy","gpu_memset")], key=lambda e: e["ts"])
ce = [e["ts"] for e in k if e["name"].startswith("cross_entropy_backward")]
a, b = ce[0], ce[1]
G = [("FA4 bwd main", r"flashattentionbackwardsm100|flash_bwd_sm100|backwardsm100"),
     ("FA4 pre/post", r"flash.*(pre|post)process|bwd_pre|bwd_post|preprocess|postprocess"),
     ("attn fwd (cuDNN)", r"cudnn|fmha|sm100_fprop|flash"),
     ("GEMM", r"gemm|nvjet|cutlass|cublas|matmul|xmma"),
     ("FP8 casts/amax", r"quantiz|cast|amax|compute_scale|fp8|scale"),
     ("RoPE bwd", r"rope|rotary"),
     ("RMSNorm", r"rmsnorm|layernorm|norm_"),
     ("torch elementwise", r"elementwise|reduce_kernel|vectorized|unrolled"),
     ("other", r".")]
agg = collections.Counter(); busy=0; end=a
for e in k:
    s, f = e["ts"], e["ts"]+e["dur"]
    if f<=a or s>=b: continue
    s2=max(s,end); f2=min(f,b)
    if f2>s2: busy+=f2-s2; end=f2
    n=e["name"].lower()
    for g, p in G:
        if re.search(p, n): agg[g]+= min(f,b)-max(s,a); break
W=b-a
for g,_ in G: print(f"{g:22s} {agg[g]/1e3:7.1f} ms {100*agg[g]/W:5.1f}%")
print(f"{'idle':22s} {(W-busy)/1e3:7.1f} ms {100*(W-busy)/W:5.1f}%")
print(f"{'window':22s} {W/1e3:7.1f} ms")
