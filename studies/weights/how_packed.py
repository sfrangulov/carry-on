"""how_packed.py: how were the experts packed to 4 bits? The plain way takes the smallest and the largest of 64 numbers as the ends of the scale, so every group uses both code 0 and code 15.
A better choice of the ends loses less for the same size and speed. How much less is estimated on numbers with the spread of the real ones, since the 16-bit originals are not here. CPU only."""
import sys; sys.path.insert(0, __file__.rsplit("/", 3)[0])
import glob, os, numpy as np, carry
rng = np.random.default_rng(0); fd = {l: os.open(f"{carry.HOME}/experts/{l:02d}.bin", os.O_RDONLY) for l in (0, 10, 20, 30, 39)}; at = np.cumsum([0, *carry.BYTES]); both = []; kinds = {}
for l, f in fd.items():
    for e in rng.integers(0, 256, 4):
        raw = os.pread(f, carry.EXPERT, int(e) * carry.EXPERT)
        for j, name in enumerate(carry.SHAPE):
            w, s, b = (np.frombuffer(raw[at[3 * j + k]:at[3 * j + k + 1]], t) for k, t in enumerate((np.uint8, np.float16, np.float16))); q = np.stack([w & 15, w >> 4], 1).reshape(-1, 64); lo, hi = q.min(1) == 0, q.max(1) == 15
            both.append((lo & hi).mean()); x = q * s[:, None].astype(np.float32) + b[:, None].astype(np.float32); z = x / x.std(1, keepdims=True); kinds.setdefault(name, []).append((z ** 4).mean())
print(f"groups that use both ends of the scale: {100 * np.mean(both):.1f}% (least {100 * min(both):.1f}%)"); print("fourth moment (3 for a bell curve):", {k: round(float(np.mean(v)), 2) for k, v in kinds.items()})
def pack(x, lo, hi): s = (hi - lo) / 15; return np.clip(np.round((x - lo) / s), 0, 15) * s + lo
def fit(x, rounds=8):
    """The ends moved to where the squared loss is smallest: start from several narrower scales, then codes and ends in turns."""
    lo, hi = x.min(1, keepdims=True), x.max(1, keepdims=True); best = pack(x, lo, hi); loss = ((best - x) ** 2).sum(1)
    for k in np.linspace(1, .7, 13):
        m = (lo + hi) / 2; a, c = m + (lo - m) * k, (hi - lo) * k / 15
        for _ in range(rounds):
            q = np.clip(np.round((x - a) / c), 0, 15); mq, mx_ = q.mean(1, keepdims=True), x.mean(1, keepdims=True); c = ((q - mq) * (x - mx_)).sum(1, keepdims=True) / np.maximum(((q - mq) ** 2).sum(1, keepdims=True), 1e-9); a = mx_ - c * mq
        y = np.clip(np.round((x - a) / c), 0, 15) * c + a; d = ((y - x) ** 2).sum(1); t = d < loss; best[t], loss[t] = y[t], d[t]
    return best
x = rng.normal(size=(20000, 64)).astype(np.float32); a = ((pack(x, x.min(1, keepdims=True), x.max(1, keepdims=True)) - x) ** 2).mean(); b = ((fit(x) - x) ** 2).mean(); print(f"squared loss on such numbers: plain {a:.5f}, ends fitted {b:.5f}: {100 * (1 - b / a):.0f}% less, as if {np.log2(a / b) / 2:.2f} bits more")
