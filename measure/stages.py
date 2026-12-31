"""stages.py TOKENS...: milliseconds a pass by stage of the core, for blocks of these sizes."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import sys, numpy as np, carry, core
from transformers import AutoTokenizer
e = carry.Engine(gb=3); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(open("README.md").read() * 40); n = 200; st = e.fresh(); e.read(ids[:n], st); c = core.Core(e); all_ = {}
Ts = [int(x) for x in sys.argv[1:]] or [1, 4]; N = 12
for T in Ts:
    c.begin(st, n); c.step(ids[n:n + T]); c.l.core_ahead(c.c, 0); c.l.core_prof(c.c, 1)
    for j in range(1, N + 1): c.step(ids[n + j * T:n + (j + 1) * T])
    for line in c.l.core_spent(c.c).decode().splitlines(): ms, name = line.split(" ", 1); all_.setdefault(name, {})[T] = float(ms) / N
    c.l.core_prof(c.c, 0)
print("  ".join(f"T={T:<5}" for T in Ts), " stage")
for name, v in sorted(all_.items(), key=lambda q: -max(q[1].values())): print("  ".join(f"{v.get(T, 0):7.2f}" for T in Ts), " ", name)
print("  ".join(f"{sum(v.get(T, 0) for k, v in all_.items() if 'hold' not in k):7.2f}" for T in Ts), "  all without waiting")
