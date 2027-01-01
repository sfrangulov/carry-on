"""table.py [PAIRS]: reading the rows of the n-gram table for a text that the cache of macOS has not seen: through the mapped file and by pread. Random rows, then whole reading of fresh pieces of 2,048 tokens (calib.py's texts), in turns. The first answer after a start reads just such rows."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import json, os, time, numpy as np, mlx.core as mx, carry
from transformers import AutoTokenizer
def mapped(self, ids):
    ids = np.asarray(ids, np.int64); parts = np.array_split(ids, min(256, max(1, len(ids) // 16))); raw = np.concatenate(list(self.threads.map(lambda p: self._interleaved[p], parts))); w = self._packed_bytes
    return raw[:, :w].copy().view(np.uint32), raw[:, w:w + 4].copy().view(np.uint16), raw[:, w + 4:w + 8].copy().view(np.uint16)
pairs = int(sys.argv[1]) if len(sys.argv) > 1 else 5; ways = {"mapped": mapped, "pread": carry.Table._read_rows}; e = carry.Engine(gb=4.0); tok = AutoTokenizer.from_pretrained(e.model_path); T = next(l for l in e.layers if "ple" in l).ple.ple_embedding.ngram_embedding; rng = np.random.default_rng(time.time_ns())
for name, f in ways.items():
    t = []
    for _ in range(4): r = rng.integers(0, T.row_count, 16384); a = time.perf_counter(); got = f(T, r); t.append(time.perf_counter() - a); assert all(np.array_equal(x, y) for x, y in zip(got, mapped(T, r)))
    print(f"{name:7} 16,384 random rows (1,024 tokens): {1e3 * np.median(t):.0f} ms")
x = tok.encode("\n".join(t for _, t in reversed(json.load(open(os.path.expanduser("~/.cache/carry-on/calib/learn.json"))))), add_special_tokens=False); at = int(rng.integers(0, 2048)); e.read(x[-3000:], e.fresh()); took = {n: [] for n in ways}
for k in range(2 * pairs):
    name = list(ways)[(k + k // 2) % 2]; carry.Table._read_rows = ways[name]; s = e.fresh(); t = time.perf_counter(); e.read(x[at + 2048 * k:at + 2048 * (k + 1)], s); took[name].append(time.perf_counter() - t)
for name, t in took.items(): print(f"{name:7} 2,048 fresh tokens: median {np.median(t):.2f} s, {2048 / np.median(t):.0f} tokens a second", [round(v, 2) for v in t])
