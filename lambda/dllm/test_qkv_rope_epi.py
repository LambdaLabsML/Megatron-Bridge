"""qkv_rope_epi (cs76): fused QKV GEMM + RoPE + delayed FP8 cast vs the unfused path, and the pair-order RoPE backward
kernel vs the natural-order one. Everything must be bit-identical. 1 GPU."""
import os
import sys
import time

os.environ["LLADA_QKV_DELAYED"] = "1"
import torch
import triton

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qkv_rope_epi as qe  # noqa: E402
import rope_bwd_fp8 as rb  # noqa: E402
import rope_fp8  # noqa: E402

S, B, H, D, K = 8192, 3, 32, 128, 4096
M, N = S * B, 3 * H * D
dev = "cuda"
ok_all = True


def report(name, ok, extra=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'} {name} {extra}", flush=True)


def to_natural(out8):
    """[S, B, H, 3, D] pair-order Q/K -> [3, S, B, H, D] natural (rope_fp8's layout)."""
    u = out8.view(torch.uint8)
    nat = torch.empty(3, S, B, H, D, dtype=torch.uint8, device=dev)
    for t in range(2):
        nat[t, ..., : D // 2] = u[:, :, :, t, 0::2]
        nat[t, ..., D // 2:] = u[:, :, :, t, 1::2]
    nat[2] = u[:, :, :, 2, :]
    return nat


def timeit(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6


def main():
    torch.manual_seed(0)
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02
    sx, sw = 448.0 / x.abs().max().float(), 448.0 / w.abs().max().float()
    x8 = (x.float() * sx).to(torch.float8_e4m3fn)
    w8 = (w.float() * sw).to(torch.float8_e4m3fn)
    del x, w
    sxi, swi = (1.0 / sx).reshape(1), (1.0 / sw).reshape(1)
    inv_freq = 1.0 / (500000.0 ** (torch.arange(0, D, 2, dtype=torch.float32, device=dev) / D))
    freqs = torch.outer(torch.arange(S, device=dev, dtype=torch.float32), inv_freq)
    freqs = torch.cat((freqs, freqs), dim=-1).contiguous()

    def cublas():
        return torch._scaled_mm(x8, w8.t(), scale_a=sxi, scale_b=swi, out_dtype=torch.bfloat16)

    mixed = cublas().view(S, B, H, 3 * D)
    key = object()
    rope_fp8.rope_quantize_qkv(mixed, freqs, key)  # first call: current scaling, seeds the history
    st = rope_fp8._delayed[key]
    for name, f in (("delayed scale from own amax", 1.0), ("saturating (history amax / 4)", 0.25)):
        st["hist"].mul_(f)  # every slot, so the delayed scale really moves
        st2 = {"hist": st["hist"].clone(), "n": st["n"]}
        ref, sinv_ref = rope_fp8.rope_quantize_qkv(mixed, freqs, key)
        out8, sinv = qe.fused_qkv(x8, w8, sxi, swi, freqs, st2, S, B, H, D)
        torch.cuda.synchronize()
        nat = to_natural(out8)
        r = ref.view(torch.uint8)
        nd = (nat != r).sum().item()
        sat = (r.view(torch.int8).abs() == 126).float().mean().item()  # 0x7E = +-448
        report(f"forward FP8 bytes [{name}]", nd == 0, f"{nd} of {r.numel()} differ; saturated {sat:.2e}")
        report(f"forward scale_inv [{name}]", sinv.item() == sinv_ref.item(), f"{sinv.item():.9g} vs {sinv_ref.item():.9g}")
        report(f"forward amax history [{name}]", torch.equal(st["hist"], st2["hist"]) and st["n"] == st2["n"],
               f"{st['hist'].tolist()[:4]} vs {st2['hist'].tolist()[:4]}")
    t_ref = timeit(lambda: rope_fp8.rope_quantize_qkv(cublas().view(S, B, H, 3 * D), freqs, key))
    t_new = timeit(lambda: qe.fused_qkv(x8, w8, sxi, swi, freqs, st2, S, B, H, D))
    import cProfile
    import pstats

    pr = cProfile.Profile()
    pr.enable()
    for _ in range(5):
        qe.fused_qkv(x8, w8, sxi, swi, freqs, st2, S, B, H, D)
    torch.cuda.synchronize()
    pr.disable()
    pstats.Stats(pr).sort_stats("cumulative").print_stats(28)
    pp = qe.pair_perm(N, D, dev)
    t_gather = timeit(lambda: w8.view(torch.uint8).index_select(0, pp))
    print(f"TIME idle GPU: cuBLAS + delayed pass {t_ref:.0f} us, fused {t_new:.0f} us (weight gather {t_gather:.0f} us)",
          flush=True)
    del mixed, ref, out8, nat

    # ---- backward: pair-order kernel vs natural-order kernel
    cos, sin = rope_fp8._cos_sin(freqs)
    a_nat = (torch.randn(S, B, H, D, device=dev) * 3).float()
    dk_nat = torch.randn(S, B, H, D, device=dev).to(torch.bfloat16)
    dv = torch.randn(S, B, H, D, device=dev).to(torch.bfloat16)

    def ilv(t):
        o = torch.empty_like(t)
        o[..., 0::2] = t[..., : D // 2]
        o[..., 1::2] = t[..., D // 2:]
        return o

    r = torch.arange(128, device=dev)[:, None]
    c = torch.arange(128, device=dev)[None, :]
    f = ((r // 64) * 8192 + (r % 64) * 4 + ((c % 64) // 4) * 512 + (c // 64) * 256 + c % 4).reshape(128, 128)

    def to_acc(a):  # [S, B, H, D] -> FA4 v2 accumulator [B, H, S * D]
        blk = a.permute(1, 2, 0, 3).reshape(B, H, S // 128, 128 * 128)  # block m, element r * 128 + c
        acc = torch.empty_like(blk)
        acc[..., f.reshape(-1)] = blk
        return acc.reshape(B, H, S * D).contiguous()

    acc_nat, acc_ilv = to_acc(a_nat), to_acc(ilv(a_nat))
    dk_ilv = ilv(dk_nat).contiguous()
    mscale = torch.full((1,), 0.37, device=dev)
    scale = torch.full((1,), 11.0, device=dev)
    n_sm = torch.cuda.get_device_properties(dev).multi_processor_count
    R = rb.ACC_CFG["R"]
    grid = (min(B * H * triton.cdiv(S, R), n_sm * rb.ACC_CFG["progs_per_sm"]),)

    def run(kern, acc, dk, **kw):
        out = torch.empty((S, B, H * 3 * D), dtype=torch.float8_e5m2, device=dev)
        amax = torch.zeros(1, device=dev)
        sinv = torch.empty(1, device=dev)
        kern[grid](acc, mscale, dk, dv, cos, sin, out, scale, amax, sinv, S, B, H, acc.stride(1), 0.5,
                   dk.stride(0), dk.stride(1), dk.stride(2), dv.stride(0), dv.stride(1), dv.stride(2),
                   FMAX=57344.0, D=D, R=R, num_warps=rb.ACC_CFG["num_warps"], **kw)
        return out, amax

    o_ref, a_ref = run(rb._rope_bwd_cast_acc2_kernel, acc_nat, dk_nat)
    print(f"tl.split available: {rb.ILV_SPLIT}", flush=True)
    for split in ([True, False] if rb.ILV_SPLIT else [False]):
        o_new, a_new = run(rb._rope_bwd_cast_acc2_ilv_kernel, acc_ilv, dk_ilv, SPLIT=split)
        torch.cuda.synchronize()
        nd = (o_new.view(torch.uint8) != o_ref.view(torch.uint8)).sum().item()
        report(f"backward dQKV bytes (split={split})", nd == 0, f"{nd} of {o_ref.numel()} differ")
        report(f"backward amax (split={split})", a_new.item() == a_ref.item(), f"{a_new.item():.9g} vs {a_ref.item():.9g}")
        t = timeit(lambda: run(rb._rope_bwd_cast_acc2_ilv_kernel, acc_ilv, dk_ilv, SPLIT=split))
        print(f"TIME idle GPU: pair-order backward kernel split={split} {t:.0f} us", flush=True)
    t = timeit(lambda: run(rb._rope_bwd_cast_acc2_kernel, acc_nat, dk_nat))
    print(f"TIME idle GPU: natural-order backward kernel {t:.0f} us", flush=True)
    print("ALL PASS" if ok_all else "SOME FAILED", flush=True)


if __name__ == "__main__":
    main()
