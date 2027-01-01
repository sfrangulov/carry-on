"""small_test.py: the kernels for experts of 2 and 3 bits: how long they take next to those of 4 bits, and whether their numbers are right (against the same sums in plain 32-bit numbers). Real experts: ours and those of ISTA-DASLab."""
import sys; HERE = __file__.rsplit("/", 1)[0]; sys.path[:0] = [HERE, f"{HERE}/../.."]
import os, subprocess, tempfile, numpy as np, mlx.core as mx, gsq, small
def raw(l, part, e, path=gsq.FILE):
    _, T = gsq._head.setdefault(path, None) or gsq._head.update({path: gsq.header(path)}) or gsq._head[path]; dims, t, at = T[f"blk.{l}.ffn_{part}_exps.weight"]; n = 2 ** 20 // 256 * gsq.BLOCK[t][1]; return gsq.BLOCK[t][0], mx.array(np.memmap(path, np.uint8, "r", at + e * n, n))[None]
with tempfile.TemporaryDirectory() as d:
    rng = np.random.default_rng(0); x = (rng.normal(size=(4, 2048)) * 1.5).astype(np.float16); x.tofile(f"{d}/x.bin"); right = {}; f = lambda a: np.array(a).astype(np.float64)
    def answer(g, u, w): a = x.astype(np.float64) @ g.T; h = (a / (1 + np.exp(-a)) * (x.astype(np.float64) @ u.T)).astype(np.float16).astype(np.float64); return h @ w.T
    for name, layers in {"222": (2, 2, 2), "223": (4, 4, 4), "333": (15, 15, 15), "332": (33, 33, 33), "113": (0, 0, 0), "112": (1, 1, 1), "331": (37, 37, 37)}.items():
        out, mats = [], []
        for l, p, (R, n), b in zip(layers, ("gate", "up", "down"), ((512, 2048), (512, 2048), (2048, 512)), name): kind, r = raw(l, p, 7); assert small.NAME[kind] == int(b), (l, p, kind); t = small.turn(r, int(b), R, n); out.append(np.array(t[0])); mats.append(f(small.numbers(t, int(b), R, n)[0]))
        np.concatenate(out).tofile(f"{d}/{name}.bin"); right[name] = answer(*mats)
    HOME = os.path.expanduser("~/.cache/carry-on/qwen4-35b-a3b-4bit-fine"); b = np.fromfile(f"{HOME}/experts/04.bin", np.uint8, 1769472, offset=7 * 1769472); b.tofile(f"{d}/4p4.bin"); m, at = [], 0
    for R, n in ((512, 2048), (512, 2048), (2048, 512)): q = b[at:at + 524288].reshape(R, -1, 32); s, z = (b[at + 524288 + k * 32768:][:32768].view(np.float16).reshape(R, -1, 1).astype(np.float64) for k in (0, 1)); at += 589824; m.append((np.stack([q & 15, q >> 4], -1).reshape(R, -1, 64) * s + z).reshape(R, n))
    right["444"] = right["4p4"] = answer(*m); open(f"{d}/all.metal", "w").write(open(f"{HERE}/../../core/core.metal").read() + open(f"{HERE}/../../core/small.metal").read()); subprocess.run(["clang++", "-std=c++20", "-O2", "-fobjc-arc", "-framework", "Metal", "-framework", "Foundation", "-o", f"{d}/small", f"{HERE}/small.mm"], check=True)
    if "--build" in sys.argv: sys.exit(print("built"))
    subprocess.run([f"{d}/small", f"{d}/all.metal", d], check=True)
    for k, y in right.items(): z = np.fromfile(f"{d}/{k}.out", np.float32).reshape(4, 2048); print(k, "off from the plain sums by", f"{np.abs(z - y).max() / np.abs(y).max():.1e} of the largest number, root of the mean square {np.sqrt(((z - y) ** 2).mean() / (y ** 2).mean()):.1e}")
