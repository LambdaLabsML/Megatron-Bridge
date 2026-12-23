"""Run attn_fwd_energy.py once per FA4 forward exp2-emulation setting, each in its own process (the kernel's
tuning table is read at compile time). Usage: python fwd_emu_runner.py default 0,0 16,1 8,1 4,1 ...
PYTHONPATH must already contain the FA4 copy (EXTRA via env). cuDNN is measured in the first and last runs."""
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
specs = sys.argv[1:]
for i, spec in enumerate(specs):
    env = dict(os.environ, FA_DISABLE_2CTA="1")
    env.pop("FA4_FWD_EMU", None)
    if spec != "default":
        env["FA4_FWD_EMU"] = spec
    env["SKIP_CUDNN"] = "0" if i in (0, len(specs) - 1) else "1"
    print(f"=== FWD {spec}", flush=True)
    p = subprocess.run([sys.executable, os.path.join(here, "attn_fwd_energy.py")], env=env, capture_output=True,
                       text=True, timeout=900)
    lines = [l for l in (p.stdout + p.stderr).splitlines() if l.startswith(("RESULT", "CHECK", "FA4_FWD"))]
    print("\n".join(lines) or "\n".join(p.stderr.splitlines()[-8:]), flush=True)
