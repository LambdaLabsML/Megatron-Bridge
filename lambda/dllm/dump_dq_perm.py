import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, fa4_fp8_bwd
fai = fa4_fp8_bwd._fai()
S, B, H, D = 256, 1, 1, 128
dev = "cuda"
q, k, v, dout = [torch.randn(B, S, H, D, device=dev, dtype=torch.bfloat16) for _ in range(4)]
sm = 1 / math.sqrt(D)
out, lse = fai._flash_attn_fwd(q, k, v, softmax_scale=sm, return_lse=True)[:2]
q8, k8, v8, do8 = [t.to(torch.float8_e4m3fn) for t in (q, k, v, dout)]
scales = torch.ones(8, device=dev)
fai._flash_attn_bwd(q8, k8, v8, out, do8, lse.clone(), softmax_scale=sm, dout_bf16=dout, fp8_scales=scales, p_shift=8.0, return_dq_accum=True)
perm, BM = fa4_fp8_bwd._dq_perm(fai, dev)
p = perm.view(BM, D).cpu()
torch.save(p, "/data/dj-dllms-optimization/logs/dq_perm.pt")
print(p[:4, :20]); print(p[64:66, :12]); print(p[:2, 8:20])
d = p[:, 1:] - p[:, :-1]
print("col-step histogram", torch.unique(d, return_counts=True))
dr = p[1:, :] - p[:-1, :]
print("row-step histogram", torch.unique(dr, return_counts=True))
