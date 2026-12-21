"""Model FLOPs for dLLM training (--mode mdlm: LLaDA masked diffusion; --mode sbd: Nemotron-Labs-Diffusion
block diffusion, scrapped as hybrid), and log analysis.

--mode mdlm (LLaDA): one pass over n tokens, fully bidirectional attention = n^2 pairs. Megatron's formula
counts the same n tokens but causal n^2/2 pairs, so only the attention term is undercounted (x2).

Megatron-Bridge's generic formula (training/utils/flop_utils.py, MHA/GQA branch) counts, per sample,
  seq_length tokens through every GEMM and seq_length^2/2 causal attention pairs.
DGPTStep actually runs ONE forward over [x_t | x_0] = 2*seq_length tokens, with the sbd_block_diff
flex-attention mask (common/dllm.py::compute_block_mask):
  block-diagonal   x_t -> x_t same block           n*B pairs
  offset blk-causal x_t -> x_0 strictly earlier blocks   B^2 * nb(nb-1)/2 pairs
  fully causal     x_0 -> x_0                      n(n+1)/2 pairs
"Corrected" = same Megatron conventions (fwd+bwd = 3x fwd, 2 FLOPs/MAC, logits included),
with 2n tokens and the true mask pair count. Model FLOPs only: flex-attention tile waste is not counted.

Usage:
  python dllm_flops.py --config <hf config.json>                   # print per-sample FLOPs
  python dllm_flops.py --config <cfg> --log <train log> --ngpu 8 --gbs 512 [--skip 3]
"""
import argparse, json, re, statistics


def shapes(cfg_path, layers=None):
    c = json.load(open(cfg_path))
    t = c.get("text_config", c)
    if "d_model" in t:  # LLaDA / OLMo-style keys (mapping per llada15_bridge.provider_bridge)
        s = dict(h=t["d_model"], ffn=t["mlp_hidden_size"] or t["mlp_ratio"] * t["d_model"], L=t["n_layers"],
                 heads=t["n_heads"], kv=t["n_kv_heads"] or t["n_heads"], hd=t["d_model"] // t["n_heads"],
                 V=t.get("embedding_size") or t["vocab_size"])
    else:
        s = dict(h=t["hidden_size"], ffn=t["intermediate_size"], L=t["num_hidden_layers"],
                 heads=t["num_attention_heads"], kv=t["num_key_value_heads"],
                 hd=t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"], V=t["vocab_size"])
    if layers:
        s["L"] = layers
    return s


def flops_per_sample(s, tokens, attn_pairs, logit_frac=1.0, last_mlp_frac=1.0, last_attn_frac=1.0):
    q = s["hd"] * s["heads"]
    kvp = s["hd"] * s["kv"]
    proj = s["h"] * (q + 2 * kvp) + q * s["h"]          # QKV + O
    mlp = 3 * s["h"] * s["ffn"]                          # SwiGLU: gate, up, down
    # + logits; last_mlp_frac: the last layer's MLP runs on that fraction of tokens (masked_last_layer)
    # last_attn_frac: the last layer's queries (QK^T, AV) and O-projection on that fraction (masked_last_attn);
    # its QKV projection stays full (keys / values are needed at every position)
    proj_all = (s["L"] - 1) * proj + s["h"] * (q + 2 * kvp) + last_attn_frac * q * s["h"]
    linear_fwd = 2 * tokens * (proj_all + (s["L"] - 1 + last_mlp_frac) * mlp + logit_frac * s["h"] * s["V"])
    attn_fwd = 2 * 2 * attn_pairs * q * (s["L"] - 1 + last_attn_frac)  # QK^T and AV
    return 3 * (linear_fwd + attn_fwd), 3 * linear_fwd, 3 * attn_fwd


def sbd_pairs(n, B):
    assert n % B == 0
    nb = n // B
    return n * B + B * B * nb * (nb - 1) // 2 + n * (n + 1) // 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--mode", choices=["mdlm", "sbd"], default="mdlm")
    ap.add_argument("--layers", type=int, help="override num layers (smoke runs)")
    ap.add_argument("--log")
    ap.add_argument("--ngpu", type=int)
    ap.add_argument("--gbs", type=int)
    ap.add_argument("--skip", type=int, default=3, help="iterations to drop (compile/warmup)")
    ap.add_argument("--masked-logits", action="store_true",
                    help="logits/CE computed only at masked positions: count the LM head for the logged masked "
                         "fraction of tokens instead of all of them (needs --log)")
    a = ap.parse_args()
    s = shapes(a.config, a.layers)
    n = a.seq
    meg, meg_lin, meg_att = flops_per_sample(s, n, n * n / 2)
    if a.mode == "sbd":
        pairs, proc = sbd_pairs(n, a.block), 2 * n
    else:
        pairs, proc = n * n, n
    cor, cor_lin, cor_att = flops_per_sample(s, proc, pairs)
    ratio = cor / meg
    print(f"shape {s}")
    print(f"megatron-reported per sample: {meg:.4e}  (linear {meg_lin:.3e}, attn {meg_att:.3e}, pairs {n*n/2:.4e})")
    print(f"dLLM-corrected   per sample: {cor:.4e}  (linear {cor_lin:.3e}, attn {cor_att:.3e}, pairs {pairs:.4e})")
    print(f"correction factor (corrected / megatron) = {ratio:.4f}")
    if not a.log:
        return
    # v0.7.1 logs TFLOP/s on its own line *before* the iteration line:
    #   Step Time : 2.36s GPU utilization: 321.8MODEL_TFLOP/s/GPU
    #   [...] iteration        8/      10 | ... | elapsed time per iteration (ms): 2361.2 | ...
    # Older/newer versions may put "throughput per GPU (TFLOP/s/GPU): X" on the iteration line.
    it_re = re.compile(r"iteration\s+(\d+)/\s*\d+ .*?elapsed time per iteration \(ms\): ([\d.]+)")
    inline_re = re.compile(r"throughput per GPU \(TFLOP/s/GPU\): ([\d.]+)")
    util_re = re.compile(r"GPU utilization: ([\d.]+)\s*MODEL_TFLOP/s/GPU")
    frac_re = re.compile(r"masked frac: ([\d.E+-]+)")
    rows, pending_tf, fracs = [], None, {}
    masked_last = masked_last_attn = False
    for line in open(a.log, errors="ignore"):
        if "masked_logits_only=True" in line:
            a.masked_logits = True  # the run says so itself, whatever the preset is called
        if "masked_last_layer=True" in line:
            masked_last = True
        if "masked_last_attn=True" in line:
            masked_last_attn = True
        u = util_re.search(line)
        if u:
            pending_tf = float(u.group(1)); continue
        m = it_re.search(line)
        if m and frac_re.search(line):
            fracs[int(m.group(1))] = float(frac_re.search(line).group(1))
        if m:
            i = inline_re.search(line)
            tf = float(i.group(1)) if i else pending_tf
            if tf is not None:
                rows.append((int(m.group(1)), float(m.group(2)), tf))
            pending_tf = None
    steady = [r for r in rows if r[0] > a.skip]
    if not steady:
        print("no steady-state iterations parsed"); return
    ms = statistics.median(r[1] for r in steady)
    cor_full = cor  # full model: every position through every layer (what p0/p9 performed)
    if a.masked_logits:
        frac = statistics.mean(fracs[r[0]] for r in steady if r[0] in fracs)
        cor_m = flops_per_sample(s, proc, pairs, logit_frac=frac, last_mlp_frac=frac if masked_last else 1.0,
                                 last_attn_frac=frac if masked_last_attn else 1.0)[0]
        print(f"masked-logits accounting{' + last-layer MLP on masked rows' if masked_last else ''}"
              f"{' + last-layer attention queries / O-proj on masked rows' if masked_last_attn else ''}: mean masked frac "
              f"{frac:.4f} -> per sample {cor_m:.4e} ({cor_m / cor:.4f} x full-logit count)")
        ratio, cor = ratio * cor_m / cor, cor_m
    tf = statistics.median(r[2] for r in steady)
    print(f"\niterations parsed {len(rows)}, steady (iter > {a.skip}) n={len(steady)}")
    print(f"step time median        {ms/1000:.2f} s  (min {min(r[1] for r in steady)/1000:.2f}, max {max(r[1] for r in steady)/1000:.2f})")
    print(f"Megatron TFLOP/s/GPU    {tf:.1f}   (as logged)")
    print(f"corrected TFLOP/s/GPU   {tf*ratio:.1f}   (x{ratio:.4f})")
    if a.ngpu and a.gbs:
        own = a.gbs * cor / (ms / 1000) / a.ngpu / 1e12
        print(f"corrected, recomputed   {own:.1f}   (gbs*flops/step_time/ngpu; cross-check)")
        data_tok = a.gbs * n / (ms / 1000) / a.ngpu
        print(f"data tokens/s/GPU       {data_tok:,.0f}   (seq {n} per sample)")
        print(f"processed tokens/s/GPU  {data_tok*proc/n:,.0f}   ({proc} per sample)")
        full = a.gbs * cor_full / (ms / 1000) / a.ngpu / 1e12
        print(f"full-model TFLOP/s/GPU  {full:.1f}   (every position through every layer, as p0/p9 run it; headline)")
        print(f"MFU vs FP8 dense 4.5 PF: full model {100*full/4500:.2f} %  |  performed {100*own/4500:.2f} %")


if __name__ == "__main__":
    main()
