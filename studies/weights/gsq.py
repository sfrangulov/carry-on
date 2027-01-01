"""gsq.py: the experts of ISTA-DASLab's trained build (GSQ and RCO, arXiv 2604.18556 and 2605.00649, Apache 2.0) as plain numbers, for the lab. Their GGUF holds them in 2 to 5 bits, each layer in its own type."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
sys.path.insert(0, __file__.rsplit("/", 3)[0])
import os, numpy as np, mlx.core as mx; from small import GGUF as BLOCK, header
HOME = os.path.expanduser("~/.cache/carry-on/gsq"); FILE = f"{HOME}/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf"
def halves(b): return (b[..., 0].astype(mx.uint16) | (b[..., 1].astype(mx.uint16) << 8)).view(mx.float16).astype(mx.float32)
def two(b): return mx.concatenate([(b >> s) & 3 for s in (0, 2, 4, 6)], -1)   # 32 bytes -> 128 codes in llama.cpp's order
def unpack(b, kind):
    """b: blocks, bytes. -> blocks, 256."""
    n = len(b); sixteen = lambda q: q.reshape(n, 16, 16).astype(mx.float32)
    if kind == "Q2_0": b = b.reshape(n * 4, 18); q = mx.stack([(b[:, 2:] >> s) & 3 for s in (0, 2, 4, 6)], -1).reshape(n * 4, 64).astype(mx.float32); return ((q - 1) * halves(b[:, :2])[:, None]).reshape(n, 256)
    if kind == "Q2_K": s = b[:, :16]; q = two(b[:, 16:80].reshape(n, 2, 32)); return (sixteen(q) * (halves(b[:, 80:82])[:, None] * (s & 15))[..., None] - (halves(b[:, 82:84])[:, None] * (s >> 4))[..., None]).reshape(n, 256)
    if kind == "Q3_K":
        h = mx.stack([(b[:, :32] >> s) & 1 for s in range(8)], 1).reshape(n, 256); q = two(b[:, 32:96].reshape(n, 2, 32)).reshape(n, 256).astype(mx.int32) - 4 * (1 - h.astype(mx.int32)); s = b[:, 96:108]; low = mx.concatenate([s[:, :8] & 15, s[:, :8] >> 4], -1); high = mx.concatenate([(s[:, 8:] >> k) & 3 for k in (0, 2, 4, 6)], -1)
        return (sixteen(q) * (((low | (high << 4)).astype(mx.float32) - 32) * halves(b[:, 108:110])[:, None])[..., None]).reshape(n, 256)
    d, m, s = halves(b[:, :2]), halves(b[:, 2:4]), b[:, 4:16]; lo, mid, hi = s[:, :4], s[:, 4:8], s[:, 8:]; sc = mx.concatenate([lo & 63, (hi & 15) | ((lo >> 2) & 48)], -1); mn = mx.concatenate([mid & 63, (hi >> 4) | ((mid >> 2) & 48)], -1); eight = lambda q: (q.reshape(n, 8, 32).astype(mx.float32) * (d[:, None] * sc)[..., None] - (m[:, None] * mn)[..., None]).reshape(n, 256)
    if kind == "Q4_K": q = b[:, 16:].reshape(n, 4, 32); return eight(mx.concatenate([q & 15, q >> 4], -1))
    q = b[:, 48:].reshape(n, 4, 32); h = b[:, 16:48]; h = mx.stack([(h >> k) & 1 for k in range(8)], 1); return eight(mx.stack([q & 15, q >> 4], 2).reshape(n, 8, 32) | (h << 4))
_head = {}
def tensor(name, path=FILE, part=None):
    _, T = _head.setdefault(path, None) or _head.update({path: header(path)}) or _head[path]; dims, t, at = T[name]; kind, size = BLOCK[t]; row = int(np.prod(dims[1:])); raw = np.memmap(path, np.uint8, "r", at, (dims[0], row // 256 * size)); out = []
    for a in range(0, dims[0], 16) if part is None else [part]: b = mx.array(raw[a:a + 16]).reshape(-1, size); out.append(unpack(b, kind).astype(mx.float16).reshape(-1, *dims[1:])); mx.eval(out[-1])
    return mx.concatenate(out)
def gsq_experts(l, path=FILE): return [tensor(f"blk.{l}.ffn_{p}_exps.weight", path) for p in ("gate", "up", "down")]
def kinds(path=FILE): _, T = header(path); return [[BLOCK[T[f"blk.{l}.ffn_{p}_exps.weight"][1]][0] for p in ("gate", "up", "down")] for l in range(40)]
if __name__ == "__main__":   # against gguf-py, and against the original
    sys.path.insert(0, f"{HOME}/py"); import gguf; from lab import original_experts; seen = set(); K = kinds(); bits = {n: b / 32 for n, b in BLOCK.values()}; print("mean bits of a weight of the experts:", round(np.mean([[bits[k] for k in r] for r in K]), 3), "| bytes of an expert, mean and most:", *(int(f([sum(bits[k] for k in r) * 2 ** 20 / 8 for r in K])) for f in (np.mean, np.max)))
    for l in range(40):
        for j, p in enumerate(("gate", "up", "down")):
            if (K[l][j], p) in seen: continue
            seen.add((K[l][j], p)); name = f"blk.{l}.ffn_{p}_exps.weight"; x = tensor(name, part=0); dims, t, at = _head[FILE][1][name]; w = original_experts(l)[j][:16].astype(mx.float32); e = ((x - w) ** 2).sum().item() / (w ** 2).sum().item(); size = BLOCK[t][1]; same = "-"
            if t != 42: raw = np.memmap(FILE, np.uint8, "r", at, (16, int(np.prod(dims[1:])) // 256 * size)); y = gguf.quants.dequantize(np.asarray(raw).reshape(-1, size), gguf.GGMLQuantizationType(t)).reshape(x.shape); same = bool(np.array_equal(y.astype(np.float16), np.array(x)))
            print(f"layer {l:2} {p:4} {K[l][j]:5} squared distance from the original {100 * e:.2f}% of its squares | as gguf-py reads it: {same}", flush=True)
