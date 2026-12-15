"""Enumerate cuDNN execution plans for the FP8 SDPA backward at the LLaDA shape and time each (1 GPU).

TE builds this graph in C++ (fused_attn_fp8.cu) and takes heuristics mode A's first plan. Here the same
op is built with the cuDNN Python frontend, every plan the heuristics return (modes A, B, FALLBACK) is
built and timed, so we can see whether anything faster than TE's choice exists for B=3, H=32, S=8192, D=128.
"""

import math
import os

import cudnn
import torch

S, B, H, D = int(os.getenv("S", 8192)), int(os.getenv("B", 3)), 32, 128
dev = "cuda"
torch.manual_seed(0)
print("cudnn backend", cudnn.backend_version())


def bhsd(t):  # sbhd memory -> logical (B, H, S, D) view, as TE passes it
    return t.permute(1, 2, 0, 3)


def f8(shape, dtype):
    return (torch.randn(shape, device=dev) * 0.5).to(dtype)


q, k, v, o = [f8((S, B, H, D), torch.float8_e4m3fn) for _ in range(4)]
dO = f8((S, B, H, D), torch.float8_e5m2)
stats = (torch.rand(B, H, S, 1, device=dev) + 8.0).float()
dq, dk, dv = [torch.empty(S, B, H, D, device=dev, dtype=torch.bfloat16) for _ in range(3)]
one = lambda: torch.ones(1, 1, 1, 1, device=dev, dtype=torch.float32)  # noqa: E731
sc = {n: one() for n in ["dq_", "dk_", "dv_", "do_", "dp_", "s_", "o_", "q_", "k_", "v_", "sS", "sdQ", "sdK", "sdV", "sdP"]}
amax = {n: torch.zeros(1, 1, 1, 1, device=dev, dtype=torch.float32) for n in ["dQ", "dK", "dV", "dP"]}

handle = cudnn.create_handle()
g = cudnn.pygraph(
    io_data_type=cudnn.data_type.FP8_E4M3,
    intermediate_data_type=cudnn.data_type.FLOAT,
    compute_data_type=cudnn.data_type.FLOAT,
    handle=handle,
)
T = {}
for name, t in [("q", q), ("k", k), ("v", v), ("o", o), ("dO", dO)]:
    T[name] = g.tensor_like(bhsd(t), name=name)
T["stats"] = g.tensor_like(stats, name="stats")
for n in sc:
    T[n] = g.tensor_like(sc[n], name=n)
dQ, dK, dV, aQ, aK, aV, aP = g.sdpa_fp8_backward(
    T["q"], T["k"], T["v"], T["o"], T["dO"], T["stats"],
    T["q_"], T["k_"], T["v_"], T["o_"], T["do_"], T["s_"], T["dp_"],
    T["sS"], T["sdQ"], T["sdK"], T["sdV"], T["sdP"],
    attn_scale=1.0 / math.sqrt(D),
    use_causal_mask=False,
)
for t, ref in [(dQ, dq), (dK, dk), (dV, dv)]:
    t.set_output(True).set_dim(list(bhsd(ref).shape)).set_stride(list(bhsd(ref).stride()))
    t.set_data_type(cudnn.data_type.BFLOAT16)
for t in (aQ, aK, aV, aP):
    t.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)

g.validate()
g.build_operation_graph()
modes = [m for m in (getattr(cudnn.heur_mode, x, None) for x in ("A", "B", "FALLBACK")) if m is not None]
g.create_execution_plans(modes)
try:
    g.check_support()
except Exception as e:  # noqa: BLE001
    print("check_support:", e)
n = g.get_execution_plan_count()
print("plans:", n)

pack = {T[n]: (bhsd(t) if t.dim() == 4 and n in ("q", "k", "v", "o", "dO") else t)
        for n, t in [("q", q), ("k", k), ("v", v), ("o", o), ("dO", dO), ("stats", stats)]}
pack.update({T[n]: sc[n] for n in sc})
pack.update({dQ: bhsd(dq), dK: bhsd(dk), dV: bhsd(dv), aQ: amax["dQ"], aK: amax["dK"], aV: amax["dV"], aP: amax["dP"]})

for i in range(n):
    try:
        name = g.get_plan_name_at_index(i)
    except Exception:  # noqa: BLE001
        name = "?"
    try:
        g.build_plan_at_index(i)
        ws = torch.empty(max(g.get_workspace_size_plan_at_index(i), 1), device=dev, dtype=torch.uint8)
        for _ in range(3):
            g.execute_plan_at_index(pack, ws, i, handle=handle)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(10):
            g.execute_plan_at_index(pack, ws, i, handle=handle)
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / 10
        print(f"PLAN {i:2d} {ms:7.3f} ms  ws {ws.numel() / 2**20:7.1f} MiB  {name}")
    except Exception as ex:  # noqa: BLE001
        print(f"PLAN {i:2d} failed: {name}: {str(ex)[:160]}")


def time_plan(i):
    g.build_plan_at_index(i)
    ws = torch.empty(max(g.get_workspace_size_plan_at_index(i), 1), device=dev, dtype=torch.uint8)
    for _ in range(2):
        g.execute_plan_at_index(pack, ws, i, handle=handle)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(10):
        g.execute_plan_at_index(pack, ws, i, handle=handle)
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / 10


# Knob sweep of the heuristic engine: vary one knob at a time around the heuristic choice.
if os.getenv("SWEEP", "0") == "1":
    eid, knobs = g.get_engine_and_knobs_at_index(0)
    print("heuristic engine", eid, "knobs", knobs, type(knobs))
    base = dict(knobs) if not isinstance(knobs, dict) else knobs
    for kname in list(base):
        for val in range(0, 8):
            if val == base[kname]:
                continue
            trial = dict(base)
            trial[kname] = val
            try:
                g.create_execution_plan(eid, trial)
                idx = g.get_execution_plan_count() - 1
                ms = time_plan(idx)
                print(f"KNOB {kname}={val}: {ms:7.3f} ms")
            except Exception as ex:  # noqa: BLE001
                print(f"KNOB {kname}={val}: unsupported ({str(ex)[:80]})")


# Combination grid over the knob values that built, re-timed in alternating rounds, with a dQ/dK/dV check.
if os.getenv("COMBO", "1") == "1":
    import itertools

    eid, base = g.get_engine_and_knobs_at_index(0)
    kt = {k.name if hasattr(k, "name") else str(k): k for k in base}
    space = {"TILE_CGA_M": [0, 1], "KERNEL_CFG": [0, 2], "STREAM_K": [0, 1], "STAGES": [1, 2]}
    combos, idxs = [], []
    for vals in itertools.product(*space.values()):
        trial = dict(base)
        for name, val in zip(space, vals):
            trial[kt[name]] = val
        try:
            g.create_execution_plan(eid, trial)
            i = g.get_execution_plan_count() - 1
            time_plan(i)  # build + warm
            combos.append(dict(zip(space, vals)))
            idxs.append(i)
        except Exception as ex:  # noqa: BLE001
            print("combo unsupported", dict(zip(space, vals)), str(ex)[:60])
    ref = None
    times = {i: [] for i in idxs}
    for _ in range(5):
        for i in idxs:
            times[i].append(time_plan(i))
    for c, i in zip(combos, idxs):
        out = torch.cat([dq.float().flatten(), dk.float().flatten(), dv.float().flatten()])
        if ref is None:
            ws = torch.empty(max(g.get_workspace_size_plan_at_index(idxs[0]), 1), device=dev, dtype=torch.uint8)
        g.execute_plan_at_index(pack, torch.empty(max(g.get_workspace_size_plan_at_index(i), 1), device=dev, dtype=torch.uint8), i, handle=handle)
        torch.cuda.synchronize()
        out = torch.cat([dq.float().flatten(), dk.float().flatten(), dv.float().flatten()])
        if ref is None:
            ref = out.clone()
        relerr = ((out - ref).norm() / ref.norm()).item()
        t = sorted(times[i])
        print(f"COMBO {c}  median {t[len(t) // 2]:6.3f} ms  min {t[0]:6.3f}  rel diff vs heuristic {relerr:.2e}")
