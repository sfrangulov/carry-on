"""small.py outputs | trained | blend | pages: packs made out of the one that carry.py makes, each in a folder of its own; what does not change is shared by hard links, so any pack can be deleted without harm to the others.
  outputs FROM TO SOURCE   the matrices a layer speaks with and the small ones in 8 bits, out of the 16-bit model (fetch.py outputs): 0.2 GB more, a quarter to a third less error
  trained FROM TO GGUF     the experts of ISTA-DASLab in place of ours, a third smaller
  blend TRAINED OURS TO LAYERS   trained experts, but ours in some layers
  pages FROM TO            the experts as they are, in the pool of pages: for tests

How small experts lie. Experts of 2 and 3 bits, trained by ISTA-DASLab (GSQ and RCO, arXiv 2604.18556 and 2605.00649, Apache 2.0), in an order that suits the GPU. Nothing is computed anew: every number keeps its bits, only their places change.
A matrix of R rows and n columns, groups of 16 columns, blocks of 256:
  codes   R, n/16   uint32   two low bits of a number; column 4 k + j of a group at bit 8 j + 2 k, so (w >> 2 k) & 0x03030303 are four neighbours
  top     R, n/32   uint32   3 bits only: the third bit; column 4 k + j of group g (0, 1) at bit 8 j + k + 4 g
  scale   R, n/256, 16 bytes (2 bits: scale and start of each group, 4 bits each) or 12 (3 bits: scales of 6 bits, as in llama.cpp)
  step    R, n/256, 2 or 1 halves
A number is q * (step0 * scale) - step1 * start with 2 bits, (q - 4) * (step0 * (scale - 32)) with 3.
Kind 1 (Q2_0): 2 bits as well, but no scale: 4 halves for a block, one for every 64 columns, and a number is (q - 1) * step."""
import json, os, struct, sys, time, numpy as np, mlx.core as mx
BLOCK = {1: 72, 2: 84, 3: 110}; NAME = {"Q2_0": 1, "Q2_K": 2, "Q3_K": 3}
def shape(bits, R, n): b = R * n // 256; return {"codes": b * 64, **({"top": b * 32} if bits == 3 else {}), **({} if bits == 1 else {"scale": b * (16 if bits == 2 else 12)}), "step": b * {1: 8, 2: 4, 3: 2}[bits]}
def size(bits, R, n): return R * n // 256 * BLOCK[bits]
_C = mx.array([8 * (c % 4) + 2 * (c // 4) for c in range(16)], mx.uint32); _T = mx.array([8 * (c % 4) + c % 16 // 4 + 4 * (c // 16) for c in range(32)], mx.uint32)
def bits_of(x, at): return mx.sum(x.astype(mx.uint32) << at, axis=-1).astype(mx.uint32)
def two(b): return mx.concatenate([(b >> s) & 3 for s in (0, 2, 4, 6)], -1)
def turn(raw, bits, R, n):
    """raw: E, bytes of llama.cpp's Q2_0, Q2_K or Q3_K for E matrices of R rows and n columns. Returns E, bytes in our order."""
    E = raw.shape[0]; b = raw.reshape(E * R * n // 256, BLOCK[bits]); N = len(b); u8 = lambda a: mx.contiguous(a).view(mx.uint8).reshape(E, -1)
    if bits == 1: b = b.reshape(N * 4, 18); q = mx.stack([(b[:, 2:] >> s) & 3 for s in (0, 2, 4, 6)], -1).reshape(N, 16, 16); return mx.concatenate([u8(bits_of(q, _C)), u8(b[:, :2])], -1)
    q = two(b[:, 16:80].reshape(N, 2, 32) if bits == 2 else b[:, 32:96].reshape(N, 2, 32)).reshape(N, 16, 16); out = [u8(bits_of(q, _C))]
    if bits == 3: h = mx.stack([(b[:, :32] >> s) & 1 for s in range(8)], 1).reshape(N, 8, 32); out += [u8(bits_of(h, _T)), u8(b[:, 96:108]), u8(b[:, 108:110])]
    else: out += [u8(b[:, :16]), u8(b[:, 80:84])]
    return mx.concatenate(out, -1)
def parts(raw, bits, R, n):
    """Views of the parts of one or more matrices in our order."""
    at, out = 0, {}
    for k, s in shape(bits, R, n).items(): a = raw[..., at:at + s]; at += s; out[k] = mx.contiguous(a).view({"codes": mx.uint32, "top": mx.uint32, "scale": mx.uint8, "step": mx.float16}[k]).reshape(*raw.shape[:-1], R, *{"codes": (n // 16,), "top": (n // 32,), "scale": (n // 256, 16 if bits == 2 else 12), "step": (n // 256, {1: 4, 2: 2, 3: 1}[bits])}[k])
    return out
def numbers(raw, bits, R, n):
    """The matrices as plain numbers, for tests."""
    p = parts(raw, bits, R, n); f = mx.float32; lead = raw.shape[:-1]; q = (p["codes"][..., None] >> _C) & 3; s, d = p.get("scale"), p["step"].astype(f)
    if bits == 1: return ((q.astype(f) - 1).reshape(*lead, R, n // 64, 64) * d.reshape(*lead, R, n // 64, 1)).reshape(*lead, R, n)
    if bits == 2: S, M = d[..., :1] * (s & 15), d[..., 1:] * (s >> 4); return (q.astype(f) * S.reshape(*lead, R, n // 16, 1) - M.reshape(*lead, R, n // 16, 1)).reshape(*lead, R, n)
    h = ((p["top"][..., None] >> _T) & 1).reshape(*lead, R, n // 16, 16); g = np.arange(16); lo = mx.stack([(s[..., int(k % 8)] >> int(4 * (k // 8))) & 15 for k in g], -1); hi = mx.stack([(s[..., int(8 + k % 4)] >> int(2 * (k // 4))) & 3 for k in g], -1)
    return ((q + 4 * h).astype(f) - 4).__mul__((d * ((lo | (hi << 4)).astype(f) - 32)).reshape(*lead, R, n // 16, 1)).reshape(*lead, R, n)

# ---------------------------------------------------------------- packs
GGUF = {10: ("Q2_K", 84), 11: ("Q3_K", 110), 12: ("Q4_K", 144), 13: ("Q5_K", 176), 42: ("Q2_0", 72)}   # bytes for 256 weights
def header(path):
    f = open(path, "rb"); rd = lambda t: struct.unpack("<" + t, f.read(struct.calcsize("<" + t))); kind = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}; assert f.read(4) == b"GGUF"; rd("I"); n, k = rd("QQ"); meta = {}; T = {}
    def text(): return f.read(rd("Q")[0])
    def value(t):
        if t == 9: e, m = rd("IQ"); return [value(e) for _ in range(m)]
        return text() if t == 8 else rd(kind[t])[0]
    for _ in range(k): name = text().decode(); meta[name] = value(rd("I")[0])
    for _ in range(n): name = text().decode(); d, = rd("I"); dims = rd("Q" * d)[::-1]; t, o = rd("IQ"); T[name] = [dims, t, o]
    at = -(-f.tell() // meta.get("general.alignment", 32)) * meta.get("general.alignment", 32)
    for v in T.values(): v[2] += at
    return meta, T
def share(a, b):
    """b is a by another name: a hard link, so a pack stays whole when the one it was made from is deleted. Between two disks a symbolic one."""
    a = os.path.realpath(a)
    if os.path.isdir(a): os.makedirs(b, exist_ok=True); [share(f"{a}/{f}", f"{b}/{f}") for f in os.listdir(a)]; return
    if os.path.lexists(b): os.unlink(b)
    try: os.link(a, b)
    except OSError: os.symlink(a, b)
def links(old, new, but): os.makedirs(new, exist_ok=True); [share(f"{old}/{f}", f"{new}/{f}") for f in os.listdir(old) if f not in but]
def build(old, new, gguf=None):
    import carry
    os.makedirs(f"{new}/experts", exist_ok=True); ix = json.load(open(f"{old}/index.json")); kinds = [[4, 4]] * carry.LAYERS
    links(old, new, ("index.json", "experts"))
    if gguf:
        _, T = header(gguf); t = time.time(); kinds = []
        for l in range(carry.LAYERS):
            k = [GGUF[T[f"blk.{l}.ffn_{p}_exps.weight"][1]][0] for p in ("gate", "up", "down")]; out = f"{new}/experts/{l:02d}.bin"
            if "Q5_K" in k: kinds.append([4, 4]); share(f"{old}/experts/{l:02d}.bin", out); continue
            bits = [NAME[x] for x in k]; assert bits[0] == bits[1]; kinds.append([bits[0], bits[2]]); parts = []
            if os.path.exists(out): continue
            for p, b, x, (R, n) in zip(("gate", "up", "down"), bits, k, carry.SHAPE.values()):
                dims, ty, at = T[f"blk.{l}.ffn_{p}_exps.weight"]; assert dims == [256, R, n] or tuple(dims) == (256, R, n), dims; z = R * n // 256 * GGUF[ty][1]; raw = mx.array(np.fromfile(gguf, np.uint8, 256 * z, offset=at).reshape(256, z)); y = turn(raw, b, R, n); mx.eval(y); parts.append(np.array(y))
            with open(out + ".part", "wb") as o:
                for e in range(carry.EXPERTS): [o.write(p[e].tobytes()) for p in parts]
            os.rename(out + ".part", out); print(f"layer {l}: {bits}, {time.time() - t:.0f} s", flush=True)
    else:
        for l in range(carry.LAYERS): share(f"{old}/experts/{l:02d}.bin", f"{new}/experts/{l:02d}.bin")
    json.dump(dict(ix, experts=kinds), open(f"{new}/index.json", "w"))
def blend(trained, ours, new, layers):
    """layers, 0-9,30-39 for instance: these keep our experts, the others have the trained ones. Links only."""
    at = {l for r in layers.split(",") for l in range(int(r.split("-")[0]), int(r.split("-")[-1]) + 1)}; ix = json.load(open(f"{trained}/index.json")); links(trained, new, ("index.json", "experts")); os.makedirs(f"{new}/experts", exist_ok=True)
    for l in range(len(ix["experts"])): share(f"{ours if l in at else trained}/experts/{l:02d}.bin", f"{new}/experts/{l:02d}.bin")
    json.dump(dict(ix, experts=[[4, 4] if l in at else k for l, k in enumerate(ix["experts"])]), open(f"{new}/index.json", "w")); print("ours in", len(at), "layers")
EIGHT = (".out_proj.", ".o_proj.", ".k_proj.", ".v_proj.", "index_qk_proj", "in_proj_a.", "in_proj_b.", "shared_expert.down_proj")
def outputs(old, new, original):
    """The common layers again, with 8 bits for the matrices a layer speaks with and the small ones (studies/weights/finer.py: 0.2 GB more, a fifth to a quarter of the whole error less). original: dense.safetensors of the model in 16 bits."""
    links(old, new, ("dense.safetensors",)); w, o = mx.load(f"{old}/dense.safetensors"), mx.load(original); n = 0
    for k in [k for k in w if k.endswith(".weight") and k[:-6] + "scales" in w and any(x in k for x in EIGHT)]:
        q = mx.quantize(o[k.replace("model.", "model.language_model.", 1)].astype(mx.float32), group_size=64, bits=8); assert q[1].shape == w[k[:-6] + "scales"].shape, k; w[k] = q[0]; w[k[:-6] + "scales"], w[k[:-6] + "biases"] = (x.astype(mx.float16) for x in q[1:]); mx.eval(w[k], w[k[:-6] + "scales"], w[k[:-6] + "biases"]); n += 1
    out = f"{new}/dense.safetensors"; os.path.lexists(out) and os.unlink(out); mx.save_safetensors(out, w)   # unlinked first: the name may belong to another pack too; print(n, "matrices in 8 bits")
if __name__ == "__main__": {"outputs": outputs, "trained": build, "pages": build, "blend": blend}[sys.argv[1]](*(os.path.expanduser(a) for a in sys.argv[2:]))
