"""The model rides past the text: one layer is read from the SSD, the whole document goes through it, the layer is dropped.

  conveyor.py make DIR                      40 layers of Qwen4-35B-A3B's shape and size with random weights (19 GB)
  conveyor.py read DIR TOKENS [--no-disk] [--step 2048]   read a document; --no-disk keeps two layers and rereads nothing (the GPU alone)
  conveyor.py same DIR                      layer by layer against the usual chunk by chunk, first 8 layers: equal to the bit?

The layers are mlx-vlm's own Qwen4 layers, 4 bits; only the numbers in the weights are made up. Left out: the n-gram table,
the output head (needed once, for the last token) and the choice of experts by a trained router (here all are asked evenly).
"""
import concurrent.futures as cf, fcntl, json, os, sys, time
import mlx.core as mx, mlx.nn as nn, numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from mlx_vlm.models.qwen4_exp.language import QSAKVCache, Qwen4ExpDecoderLayer
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.qwen4_moe.config import TextConfig

LAYERS, PAGE, PIECE = 40, 16384, 4 << 20
CFG = TextConfig(num_experts=256, num_experts_per_tok=8, hc_lowrank=256, indexer_head_dim=128, output_gate_type="sigmoid",
                 eos_token_id=248044, max_position_embeddings=1048576,
                 rope_parameters=dict(mrope_section=[11, 11, 10], type="default", rope_theta=10000000, partial_rotary_factor=0.25))

def shell(i):
    """A layer without weights of its own: MLX is lazy, nothing is computed until asked."""
    m = Qwen4ExpDecoderLayer(CFG, i); m.set_dtype(mx.bfloat16)
    nn.quantize(m, group_size=64, bits=4, class_predicate=lambda p, x: hasattr(x, "to_quantized") and (
        {"group_size": 64, "bits": 8} if p.endswith(("mlp.gate", "shared_expert_gate")) else True))
    return m

def layout(m):
    at, out = 0, []
    for name, a in tree_flatten(m.parameters()):
        out.append((name, str(a.dtype).split(".")[-1], a.shape, at, a.nbytes)); at += -(-a.nbytes // PAGE) * PAGE
    return out, at

def make(d):
    os.makedirs(d, exist_ok=True)
    def one(i):
        with lock: m = shell(i); lay, size = layout(m); dense = {n: a for n, a in tree_flatten(m.parameters()) if "switch_mlp" not in n}; mx.eval(dense)
        rng = np.random.default_rng(i); buf = np.zeros(size, np.uint8)
        for n, t, shape, at, nb in lay:
            if n in dense: b = np.array(dense[n].view(mx.uint8)).reshape(-1)
            elif t == "uint32": b = rng.integers(0, 2**64, nb // 8, np.uint64).view(np.uint8)
            else:  # 16 even levels around zero with the spread of a fresh matrix
                with lock: b = np.array(mx.full(shape, .0048 if n.endswith("scales") else -.036, mx.bfloat16).view(mx.uint8)).reshape(-1)
            buf[at:at + nb] = b
        buf.tofile(f"{d}/{i:02d}.bin"); return size
    import threading; lock = threading.Lock()
    with cf.ThreadPoolExecutor(3) as ex: sizes = list(ex.map(one, range(LAYERS)))
    print(f"{LAYERS} layers, {sum(sizes) / 1e9:.1f} GB, {sizes[0] / 1e6:.0f} MB each")

class Belt:
    """Two buffers the GPU sees; the SSD fills one while the GPU works on the other. No copies, no file cache."""
    def __init__(self, d):
        self.d, self.pool, self.one = d, cf.ThreadPoolExecutor(6), cf.ThreadPoolExecutor(1)
        self.shells = [shell(0), shell(3)]; self.lay = [layout(s) for s in self.shells]; self.io = 0.0
        size = max(s for _, s in self.lay); self.buf = [mx.zeros(size, mx.uint8) for _ in range(2)]; mx.eval(self.buf)
        self.view = [np.array(b, copy=False) for b in self.buf]
    def fill(self, slot, i):
        t = time.time(); size = self.lay[i % 4 == 3][1]; f = os.open(f"{self.d}/{i:02d}.bin", os.O_RDONLY); fcntl.fcntl(f, fcntl.F_NOCACHE, 1)
        mv = memoryview(self.view[slot])
        def part(a):
            if os.preadv(f, [mv[a:min(a + PIECE, size)]], a) <= 0: raise OSError("short read")
        list(self.pool.map(part, range(0, size, PIECE))); os.close(f); self.io += time.time() - t
    def ask(self, slot, i): return self.one.submit(self.fill, slot, i)
    def layer(self, slot, i):
        m = self.shells[i % 4 == 3]; b = self.buf[slot]
        m.update(tree_unflatten([(n, b[at:at + nb].view(getattr(mx, t)).reshape(shape)) for n, t, shape, at, nb in self.lay[i % 4 == 3][0]]))
        return m

def cache(i): return QSAKVCache() if i % 4 == 3 else ArraysCache(size=2)
def through(m, i, h, c, step):
    out = []
    for a in range(0, h.shape[1], step):   # pieces of the text keep the memory small; the state goes on from piece to piece
        x = m(h[:, a:a + step], None, "causal" if i % 4 == 3 else None, c, None); mx.eval(x, c.state); out.append(x)
    r = mx.concatenate(out, axis=1); mx.eval(r); return r

def start(n):
    mx.random.seed(1); return mx.tile(mx.random.normal((1, n, CFG.hidden_size), mx.bfloat16), (1, 1, CFG.hc_count))

def read(d, n, disk=True, step=2048):
    b = Belt(d); h = start(n); mx.eval(h); mx.reset_peak_memory(); t0 = time.time(); wait = gpu = 0.0
    nxt = b.ask(0, 0); keep = []
    if not disk: nxt.result(); b.ask(1, 3).result(); t0 = time.time()
    for i in range(LAYERS):
        t = time.time()
        if disk:
            nxt.result(); slot = i % 2
            if i + 1 < LAYERS: nxt = b.ask(1 - slot, i + 1)
        else: slot = int(i % 4 == 3)
        wait += time.time() - t; t = time.time(); c = cache(i); h = through(b.layer(slot, i), i, h, c, step); gpu += time.time() - t; keep.append(c)
    s = time.time() - t0; bad = bool(mx.any(mx.isnan(h)).item())
    state = sum(a.nbytes for c in keep for _, a in tree_flatten(c.state) if isinstance(a, mx.array))
    print(f"{n} tokens in {s:.1f} s = {n / s:.0f} tok/s | GPU {gpu:.1f} s, waited for the SSD {wait:.1f} s (it was reading for {b.io:.1f} s) | "
          f"MLX peak {mx.get_peak_memory() / 1e9:.2f} GB, of it the state kept for writing {state / 1e9:.2f} GB | NaN {bad}", flush=True)

def same(d, n=4096, layers=8, step=2048):
    b = Belt(d); h = start(n); x = h
    for i in range(layers): b.fill(0, i); x = through(b.layer(0, i), i, x, cache(i), step)
    cs = [cache(i) for i in range(layers)]; out = []
    for a in range(0, n, step):
        y = h[:, a:a + step]
        for i in range(layers): b.fill(0, i); y = through(b.layer(0, i), i, y, cs[i], step)
        out.append(y)
    y = mx.concatenate(out, axis=1); print("the same to the bit:", bool(mx.array_equal(x, y).item()), "| largest difference", mx.max(mx.abs(x - y)).item())

if __name__ == "__main__":
    mx.set_cache_limit(256 << 20); a = sys.argv
    if a[1] == "make": make(a[2])
    elif a[1] == "same": same(a[2])
    else: read(a[2], int(a[3]), "--no-disk" not in a, int(a[a.index("--step") + 1]) if "--step" in a else 2048)
