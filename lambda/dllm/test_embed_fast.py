"""embed_fast.sparse_accumulate vs the dense path (embedding_dense_backward + main_grad.add_), 1 B200.
ids [s, b] = 8192 x 3 with ~50% [MASK] (MDLM), vocab 126464, hidden 4096; main_grad fp32 and bf16."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import embed_fast  # noqa: E402

V, H, S, B, MASK = 126464, 4096, 8192, 3, 126336
dev = "cuda"
torch.manual_seed(0)
ids = torch.randint(0, 126000, (S, B), device=dev)
ids = torch.where(torch.rand(S, B, device=dev) < 0.5, torch.full_like(ids, MASK), ids)
grad = (torch.randn(S, B, H, device=dev) * 1e-3).to(torch.bfloat16)


def dense(mg):
    mg.add_(torch.ops.aten.embedding_dense_backward(grad, ids, V, -1, False))


def sparse(mg):
    embed_fast.sparse_accumulate(ids, grad, mg, MASK)


def bench(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n * 1e3


for dt in (torch.float32, torch.bfloat16):
    base = (torch.randn(V, H, device=dev) * 1e-2).to(dt)
    md, ms = base.clone(), base.clone()
    dense(md)
    sparse(ms)
    ref = base.double()
    ref.index_add_(0, ids.reshape(-1), grad.reshape(-1, H).double())
    occ = torch.zeros(V, dtype=torch.bool, device=dev)
    occ[ids.reshape(-1)] = True
    upd_d, upd_s, upd_r = (md.double() - base.double()), (ms.double() - base.double()), ref - base.double()
    rel = lambda x: ((x - upd_r).norm() / upd_r.norm()).item()  # noqa: E731
    print(f"main_grad {dt}: update rel err vs fp64 ref: dense {rel(upd_d):.3e}, sparse {rel(upd_s):.3e}; "
          f"untouched rows changed: sparse {int((ms[~occ] != base[~occ]).any(1).sum())}, "
          f"dense {int((md[~occ] != base[~occ]).any(1).sum())}; [MASK] row rel "
          f"{((upd_s[MASK] - upd_r[MASK]).norm() / upd_r[MASK].norm()).item():.3e} "
          f"(dense {((upd_d[MASK] - upd_r[MASK]).norm() / upd_r[MASK].norm()).item():.3e})", flush=True)
    td, ts = [], []
    for _ in range(5):
        td.append(bench(lambda: dense(md)))
        ts.append(bench(lambda: sparse(ms)))
    print(f"  timing: dense median {sorted(td)[2]:.1f} us, sparse median {sorted(ts)[2]:.1f} us", flush=True)
    del base, md, ms, ref, upd_d, upd_s, upd_r
