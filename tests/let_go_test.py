"""let_go_test.py: does memory that MLX lets go really go back to macOS while the core notes MLX's buffers (core_note)? Every way an array can be made, eight times 200 to 300 MB. 15 s, needs the pack only for a file to read."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import os, subprocess, numpy as np, mlx.core as mx, carry, core
def held(): return float(next(l for l in subprocess.run(["footprint", "-p", str(os.getpid()), "-f", "bytes"], capture_output=True, text=True).stdout.split("\n") if "Footprint" in l).split("Footprint:")[1].split()[0]) / 1e6
core.build().core_note(); mx.set_cache_limit(0); big = np.zeros(50_000_000, np.float32); ok = True
def load(): w = mx.load(f"{carry.HOME}/dense.safetensors"); x = [w[k] + 0 for k in list(w)[:400]]; mx.eval(x)
WAYS = {"read from a file": load, "from numpy": lambda: mx.eval(mx.array(big)), "made by the GPU": lambda: mx.eval(mx.zeros((50_000_000,)) + 1), "made by the CPU": lambda: mx.eval(mx.add(mx.ones((50_000_000,), stream=mx.cpu), 1, stream=mx.cpu)), "seen as another type": lambda: mx.eval(mx.array(big).view(mx.uint32).reshape(-1, 1000).astype(mx.float16))}
for name, make in WAYS.items():
    make(); mx.clear_cache(); a = held()
    for _ in range(8): make()
    mx.clear_cache(); more = (held() - a) / 8; ok &= more < 5; print(f"{name:22} {more:6.1f} MB kept each time")
print("all let go" if ok else "! memory stays"); sys.exit(not ok)
