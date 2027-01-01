"""The Metal core seen from Python: the same weights, pool and state as the MLX engine, one command buffer per pass."""
import ctypes as C, os, subprocess, time
import mlx.core as mx, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); T8 = 8

def build():
    lib, src = f"{HERE}/core/libcore.dylib", f"{HERE}/core/core.mm"
    if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(src):
        subprocess.run(["clang++", "-std=c++20", "-O3", "-fobjc-arc", "-shared", "-fPIC", "-framework", "Metal", "-framework", "Foundation", "-o", lib, src], check=True)
    l = C.CDLL(lib); l.core_new.restype = C.c_void_p; l.core_error.restype = C.c_char_p; l.core_part.restype = C.c_void_p; l.core_spent.restype = C.c_char_p
    return l

def ptr(a): return C.c_void_p(a.ctypes.data)
def plain(w, s, b):
    """Rows of 4 or 8 bits to float16: a few rows are quicker by hand than through the GPU."""
    q = np.ascontiguousarray(w).view(np.uint8); x = q.astype(np.float32) if q.shape[-1] == 64 * s.shape[-1] else np.stack([q & 15, q >> 4], -1).astype(np.float32); x = x.reshape(len(q), -1, 64); return (x * s[..., None].astype(np.float32) + b[..., None].astype(np.float32)).astype(np.float16).reshape(len(q), -1).view(np.uint16)
def half(a): return np.array(a.astype(mx.float16).view(mx.uint16))

class Core:
    STAT = ("asked", "missed", "waits", "ahead", "wait_ms", "encode_ms", "run_ms", "gpu_ms", "gave_way", "head_ms", "invited")
    def __init__(self, engine):
        self.e, self.l = engine, build(); pool = engine.pool; self.c = C.c_void_p(self.l.core_new((open(f"{HERE}/core/core.metal").read() + open(f"{HERE}/core/small.metal").read()).encode(), f"{os.path.dirname(mx.__file__)}/lib/mlx.metallib".encode())); self.check()
        block = np.array(engine.dense, copy=False); off = (C.c_size_t * len(engine.offsets))(*engine.offsets); self.l.core_memory(self.c, "\n".join(engine.names).encode(), ptr(block), C.c_size_t(block.nbytes), off)
        self.stat = np.zeros(11, np.float64); self.V = engine.cfg.vocab_size; self.pool(pool, 6)
        p = self.table = engine.layers[1].ple.ple_embedding; t = p.ngram_embedding; self.keys = [np.array(x, np.int64) for x in (p.layer_multipliers, p.ngram_heads_vocab_sizes, p.ngram_heads_offsets)]; assert t._interleaved.shape[1] == 72
        self.l.core_tables(self.c, ptr(t._interleaved), *(ptr(m) for m in engine.embed._m), *(ptr(k) for k in self.keys), C.c_int64(p.eos_token_id), int(engine.embed._m[0].shape[1] == 16 * engine.embed._m[1].shape[1])); self.l.core_eight(self.c, "\n".join([*engine.eight, *(["mtp.words"] if "lm_head" in engine.eight else [])]).encode())
        self.head = getattr(engine, "head", None)
        if self.head: names, offs, b = self.head[1], self.head[2], np.array(self.head[0], copy=False); self.l.core_memory(self.c, "\n".join(names).encode(), ptr(b), C.c_size_t(b.nbytes), (C.c_size_t * len(offs))(*offs)); self.few_words()
        self.l.core_ready(self.c); self.check(); self.home(engine.home)
    def few_words(self):
        """The head guesses among the most frequent tokens only (studies/head_words.py): the output matrix is most of its work."""
        self.words = np.load(f"{HERE}/core/head_words.npy"); m = self.e.lm.lm_head; self.rows = [np.array(x[mx.array(self.words)].view(mx.uint8)) for x in (m.weight, m.scales, m.biases)]; self.l.core_words(self.c, ptr(self.words), len(self.words))
        for n, x in zip(("weight", "scales", "biases"), self.rows): self.l.core_memory(self.c, f"mtp.words.{n}".encode(), ptr(x), C.c_size_t(x.nbytes), (C.c_size_t * 1)(0))
    def home(self, d, invite=4.0): a = np.broadcast_to(np.float32(d), 40).copy(); self.l.core_home(self.c, ptr(a), C.c_float(invite))
    def pool(self, pool, threads=0):
        if pool.paged:
            self.made = np.stack([pool.size * pool.PAGE, *np.array(pool.bits).T], 1).astype(np.uint32); return self.l.core_pages(self.c, pool.n, ptr(pool.mem[0]), C.c_size_t(pool.mem[0].nbytes), ptr(pool.page), ptr(pool.sort), ptr(pool.kind), ptr(self.made), ptr(pool.where), ptr(pool.owner), ptr(pool.stamp), ptr(pool.clock), ptr(pool.use), (C.c_int * 40)(*pool.fd), ptr(self.stat), threads)
        mem = (C.c_void_p * 9)(*[m.ctypes.data for m in pool.mem]); size = (C.c_size_t * 9)(*[m[0].nbytes for m in pool.mem])
        self.l.core_pool(self.c, pool.n, mem, size, ptr(pool.where), ptr(pool.owner), ptr(pool.stamp), ptr(pool.clock), ptr(pool.use), (C.c_int * 40)(*pool.fd), ptr(self.stat), threads)
    def rest(self): self.l.core_rest(self.c)   # the pool's memory may go; pool() brings another
    def ease(self, e): a = np.zeros(8, np.float32); a[:len(e)] = e; self.l.core_ease(self.c, ptr(a))
    def close(self): self.l.core_free(self.c); self.c = None
    def check(self):
        e = self.l.core_error(self.c).decode()
        if e: raise RuntimeError(e)
    def view(self, what, shape, kind=np.uint16, i=-1):
        p = self.l.core_part(self.c, what.encode(), i); return np.ctypeslib.as_array(C.cast(C.c_void_p(p), C.POINTER(C.c_uint8)), (int(np.prod(shape)) * np.dtype(kind).itemsize,)).view(kind).reshape(shape)
    def begin(self, state, length, room=4096):
        """Take over the state that reading left behind. What attention keeps is not copied: the core writes on where MLX has read to."""
        self.past = np.array(state[1][3])[0].tolist(); self.state = state; self.length = length; self.l.core_begin(self.c, length, (C.c_int64 * 2)(*self.past[-2:])); self.lend(room)
        for i, c in enumerate(state):
            if i % 4 != 3:
                self.view("conv", (3, 8192), i=i)[:] = half(c[0])[0]; self.view("S", (32, 128, 128), np.float32, i)[:] = np.array(c[1].astype(mx.float32))[0]
                if i == 1: self.view("ple", (9, 8192))[:] = half(c[2])[0]
        self.keep = 0
    def lend(self, room):
        """The core gets the memory of the attention layers, with space for `room` tokens. Until it is back nobody else adds there: who tries gets a copy.
        The own index keys of the unfinished block go into the core's ring of 64 rows."""
        self.lent, at = [], self.unfinished()
        for i, c in enumerate(self.state):
            if i % 4 == 3: c.room(room); mx.eval(c.arrays); self.cap = c.place.size; self.l.core_lend(self.c, i, *(ptr(np.array(x.view(mx.uint16), copy=False)) for x in c.arrays), C.c_size_t(self.cap)); c.place.end = None; self.lent.append((c, c.place, ring := self.view("IK", (64, 128), i=i)))
            if i % 4 == 3 and len(at): ring[at] = half(c.rest)[0]
    def unfinished(self): n = self.length; return np.arange(n - n % 4, n) % 64
    def back(self):
        at = self.unfinished()
        for c, p, ring in self.lent: c.place = p; c.at(self.length, mx.array(ring[at]).view(mx.float16)[None] if len(at) else None)
        self.lent = []
    def step(self, ids, keep=None):
        """One pass; keep: how many tokens of the pass before stay."""
        keep = self.keep if keep is None else keep; self.past = (self.past + self.last[:keep])[-2:] if keep else self.past; self.length += keep; n = len(ids)
        if self.length + n > self.cap: self.back(); self.lend(4096)
        if self.l.core_step(self.c, (C.c_int * n)(*ids), n, keep): self.check()
        self.last = list(ids); self.keep = n; return self.view("logits", (n, self.V))
    def embed(self, ids): return plain(*(m[ids] for m in self.e.embed._m))
    def past_of_head(self, streams, follow):
        """The look-ahead head sees the end of what was read: the streams after the last layer and, for each token, the one that follows."""
        n = len(follow); emb = self.embed(np.array(follow)) if n else np.zeros((1, 2048), np.uint16)
        if self.l.core_past(self.c, ptr(streams), ptr(emb), n): self.check()
    def guess(self, new, most, sure=0.0, draw=None, place=0):
        """new: the tokens that the last pass has settled. Up to `most` tokens that may follow, while the head believes in all of them together more than `sure`.
        draw(logits, the token before, place, words): the throw of the dice that the model will use for the same place in the text."""
        p, out, all_ = C.c_float(), [], 1.0
        g = self.l.core_guess(self.c, (C.c_int * len(new))(*new), len(new), int(most > 0), C.byref(p))
        while g >= 0:
            all_ *= p.value
            if draw: g = draw(self.view("guess", (len(self.words),)), (out or new)[-1], place + len(out), self.words); all_ = 1.0   # how probable the drawn token is says little about whether both draw it
            if all_ < sure: break
            out.append(g)
            if len(out) >= most: break
            g = self.l.core_guess(self.c, C.byref(C.c_int(g)), 0, 1, C.byref(p))
        if g == -2: self.check()
        return out, all_
    def end(self, state, keep=None):
        """The state belongs to MLX again, so that the next text can be read."""
        keep = self.keep if keep is None else keep; self.past += self.last[:keep]; self.length += keep; self.keep = 0; n = self.length
        if self.l.core_flush(self.c, keep): self.check()
        back = lambda a: mx.array(a).view(mx.float16)[None]
        for i, c in enumerate(state):
            if i % 4 != 3:
                c[0] = back(self.view("conv", (3, 8192), i=i)); c[1] = mx.array(self.view("S", (32, 128, 128), np.float32, i))[None]
                if i == 1: c[2] = back(self.view("ple", (9, 8192))); c[3] = mx.array(np.array(self.past[-2:], np.int64))[None]
        mx.eval([c.state for c in state[:3] + state[4:] if not hasattr(c, "place")]); self.back(); self.l.core_return(self.c); self.state = None; return n
from carry import real
