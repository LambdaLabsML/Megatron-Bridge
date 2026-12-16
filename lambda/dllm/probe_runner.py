"""Run attn_bwd_energy.py once per patched-FA4 variant (ref/fa4_probe/<name>), each in its own process.

Usage: python probe_runner.py p8base p8noexp p8h2:FA4_BWD_P_EXP_F16X2=1 ...
(variant[:KEY=VAL,...]; env passes through; GEMM=1 on the first variant only)
"""
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
root = "/data/dj-dllms-optimization/ref/fa4_probe"
for i, spec in enumerate(sys.argv[1:]):
    v, _, kv = spec.partition(":")
    env = dict(os.environ)
    env.update(x.split("=", 1) for x in kv.split(",") if x)
    env["PYTHONPATH"] = f"{root}/{v}:" + env.get("PYTHONPATH", "")
    env["GEMM"] = "1" if i == 0 else "0"
    print(f"=== VARIANT {spec}", flush=True)
    p = subprocess.run([sys.executable, os.path.join(here, "attn_bwd_energy.py")], env=env, capture_output=True,
                       text=True, timeout=900)
    lines = [l for l in (p.stdout + p.stderr).splitlines() if l.startswith(("RESULT", "CHECK"))]
    print("\n".join(lines) or "\n".join(p.stderr.splitlines()[-8:]), flush=True)
