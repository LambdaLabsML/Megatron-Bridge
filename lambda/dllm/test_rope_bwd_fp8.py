"""Check lambda/dllm/rope_bwd_fp8.py against TE (RoPE backward + delayed-scaling FP8 cast) and time both (1 GPU).

1) kernel: bytes / amax / scale_inv vs tex.fused_qkv_rope_backward -> Float8Quantizer, contiguous and strided dQ/dK/dV
2) end to end: TE LayerNormLinear (DelayedScaling) -> RopeQKVFP8 -> TE FP8 DotProductAttention (current scaling),
   grads of the input and of the linear weight with and without the fused backward
3) timing at S 8192, B 3, H 32, D 128
"""

import os
import sys

import torch
import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.common.recipe import DelayedScaling, Float8CurrentScaling, Format
from transformer_engine.pytorch.cpp_extensions.fused_attn import QKVFormat
from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rope_bwd_fp8  # noqa: E402
import rope_fp8  # noqa: E402

S, B, H, D = int(os.getenv("S", 8192)), int(os.getenv("B", 3)), 32, 128
dev = "cuda"
torch.manual_seed(0)
inv_freq = 1.0 / (500000.0 ** (torch.arange(0, D, 2, device=dev, dtype=torch.float32) / D))
f = torch.outer(torch.arange(S, device=dev, dtype=torch.float32), inv_freq)
freqs = torch.cat([f, f], dim=-1)[:, None, None, :].contiguous()  # [S,1,1,D] like MCore RotaryEmbedding
cos, sin = rope_fp8._cos_sin(freqs.view(S, D))


def quantizer(scale=3.0):
    return Float8Quantizer(torch.full((1,), scale, device=dev), torch.zeros(1, device=dev), tex.DType.kFloat8E5M2)


def ref(dq, dk, dv, q):
    dqkv = tex.fused_qkv_rope_backward(dq.contiguous(), dk.contiguous(), dv.contiguous(), freqs, freqs, [D, D, D],
                                       QKVFormat["sbhd"], False, 1, 0)
    return dqkv, q(dqkv.view(S, B, H * 3 * D))


# 1) kernel vs TE
g = [(torch.randn(S, B, H, D, device=dev) * 0.01).to(torch.bfloat16) for _ in range(3)]
g[1][100, 1, 5, 7] = 3.0  # outlier sets amax
for name, (dq, dk, dv) in [
    ("contiguous", g),
    ("strided(bshd storage)", [t.transpose(0, 1).contiguous().transpose(0, 1) for t in g]),
]:
    qr, qn = quantizer(), quantizer()
    dqkv, r = ref(dq, dk, dv, qr)
    n = rope_bwd_fp8.rope_bwd_cast(dq, dk, dv, cos, sin, qn)
    mism = (n._data.reshape(-1) != r._data.reshape(-1)).sum().item()
    print(f"[{name}] fp8 bytes mismatching {mism} / {n._data.numel()}  amax new {qn.amax.item():.9g} "
          f"TE {qr.amax.item():.9g}  scale_inv new {n._scale_inv.item():.9g} TE {r._scale_inv.item():.9g}  "
          f"dequant rel {((n.dequantize().float() - dqkv.view(S, B, -1).float()).norm() / dqkv.float().norm()).item():.3e}")


# 2) end to end through TE modules
def run(fused):
    torch.manual_seed(1)
    lin = te.LayerNormLinear(H * D, 3 * H * D, bias=False, normalization="RMSNorm", params_dtype=torch.bfloat16)
    dpa = te.DotProductAttention(H, D, attn_mask_type="no_mask", qkv_format="sbhd", attention_dropout=0.0)
    torch.manual_seed(2)
    x = torch.randn(S, B, H * D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    dout = torch.randn(S, B, H * D, device=dev).to(torch.bfloat16)
    rope_fp8.CTX_HOOK = (lambda: lin) if fused else None
    rope_fp8.BWD_HOOK = rope_bwd_fp8.backward if fused else None
    ds = DelayedScaling(fp8_format=Format.HYBRID, amax_history_len=16)
    cs = Float8CurrentScaling(fp8_format=Format.HYBRID, fp8_dpa=True)
    outs = []
    for _ in range(3):  # a few steps so the delayed grad scale moves off its initial value
        x.grad = None
        lin.weight.grad = None
        with te.fp8_autocast(enabled=True, fp8_recipe=ds):
            mixed = lin(x)
            with te.fp8_autocast(enabled=True, fp8_recipe=cs):
                q, k, v = rope_fp8.RopeQKVFP8.apply(mixed.view(S, B, H, 3 * D), freqs, H, D)  # 4-D, as MCore passes it
                o = dpa(q, k, v, bf16_backward=True)
        o.backward(dout)
        outs.append((x.grad.clone(), lin.weight.grad.clone(), lin.layer_norm_weight.grad.clone()))
    return outs


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


stock, stock2, fused = run(False), run(False), run(True)
for i in range(3):
    print(f"step {i}: dx rel fused-stock {rel(fused[i][0], stock[i][0]):.3e} (stock-stock {rel(stock2[i][0], stock[i][0]):.3e})"
          f"  dW rel {rel(fused[i][1], stock[i][1]):.3e} ({rel(stock2[i][1], stock[i][1]):.3e})"
          f"  dgamma rel {rel(fused[i][2], stock[i][2]):.3e} ({rel(stock2[i][2], stock[i][2]):.3e})")
print(f"stats {rope_bwd_fp8.stats}")


# 3) timing
def bench(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n * 1e3


dq, dk, dv = g
qr, qn = quantizer(), quantizer()
t_rope = bench(lambda: tex.fused_qkv_rope_backward(dq, dk, dv, freqs, freqs, [D, D, D], QKVFormat["sbhd"], False, 1, 0))
dqkv = tex.fused_qkv_rope_backward(dq, dk, dv, freqs, freqs, [D, D, D], QKVFormat["sbhd"], False, 1, 0).view(S, B, -1)
t_cast = bench(lambda: qr(dqkv))
t_new = bench(lambda: rope_bwd_fp8.rope_bwd_cast(dq, dk, dv, cos, sin, qn))
gb = 3 * S * B * H * D * 3 / 1e9
print(f"TE rope bwd {t_rope:.1f} us + TE cast {t_cast:.1f} us = {t_rope + t_cast:.1f} us | fused {t_new:.1f} us "
      f"({gb / (t_new * 1e-6) / 1e3:.2f} TB/s)")
for br, nw, pps in [(8, 4, 8), (16, 4, 8), (16, 8, 8), (32, 8, 4), (32, 4, 8), (64, 8, 4), (16, 4, 16)]:
    rope_bwd_fp8.CFG.update(BLOCK_R=br, num_warps=nw, progs_per_sm=pps)
    print(f"  cfg BLOCK_R {br} warps {nw} progs/SM {pps}: {bench(lambda: rope_bwd_fp8.rope_bwd_cast(dq, dk, dv, cos, sin, qn)):.1f} us")
