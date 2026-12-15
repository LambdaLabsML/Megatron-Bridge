"""List packages whose installed version differs from Megatron-Bridge's uv.lock (no bridge import)."""
import importlib.metadata as md, tomllib, re
from pathlib import Path
lock = tomllib.loads(Path("/data/dj-dllms-optimization/Megatron-Bridge-v0.7.1/uv.lock").read_text())
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
want = {}
for p in lock["package"]:
    if p.get("source", {}).get("editable") or p.get("source", {}).get("virtual"): continue
    want.setdefault(norm(p["name"]), set()).add(p.get("version"))
have = {}
for d in md.distributions():
    have.setdefault(norm(d.metadata["Name"]), d.version)
base = lambda v: str(v).split("+")[0]
missing, differ = [], []
for n, vs in sorted(want.items()):
    if n not in have: missing.append((n, sorted(map(str, vs))))
    elif base(have[n]) not in {base(v) for v in vs}: differ.append((n, sorted(map(str, vs)), have[n]))
print(f"locked={len(want)} installed={len(have)} differ={len(differ)} missing={len(missing)}")
print("\n== DIFFER (name, locked, installed)")
for x in differ: print(*x)
print("\n== MISSING (name, locked)")
for x in missing: print(*x)
