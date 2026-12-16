"""Run a bench script once per env config, each in its own process (CuTe compiles per process).

Usage: python fa4_sweep.py <script.py> "base" "A=1,B=2" ...   (comma or space separates the KEY=VALUE pairs)
"""
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
script, cfgs = sys.argv[1], sys.argv[2:] or ["base"]
for cfg in cfgs:
    env = dict(os.environ)
    if cfg != "base":
        env.update(kv.split("=", 1) for kv in cfg.replace(",", " ").split())
    print(f"=== CONFIG {cfg}", flush=True)
    try:
        p = subprocess.run([sys.executable, os.path.join(here, script)], env=env, timeout=600, capture_output=True, text=True)
        lines = [l for l in (p.stdout + p.stderr).splitlines()
                 if l.startswith(("RESULT", "CHECK", "[fwdtune]")) or "Error" in l]
        print("\n".join(dict.fromkeys(lines[-12:])) or f"(no output, rc {p.returncode})", flush=True)
        if p.returncode:
            print("\n".join(p.stderr.splitlines()[-8:]), flush=True)
    except subprocess.TimeoutExpired:
        print("TIMEOUT (hang?)", flush=True)
