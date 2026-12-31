"""home_test.py FILE [TOKENS] [D...]: what does it cost to let experts in memory take the places of near equals that are not? Loss on a real text, token by token, 4 GB for experts."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import os, time; BLOCK = int(os.environ.get('BLOCK', 1)); import numpy as np, carry, core
from talk import copied
from transformers import AutoTokenizer
N = int(sys.argv[2]) if len(sys.argv) > 2 else 600; ds = [float(x) for x in sys.argv[3:]] or [0, .1, .2, .5]; n0 = 300; e = carry.Engine(gb=4.0); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(open(os.path.expanduser(sys.argv[1]), encoding="utf-8").read())[:n0 + N + 1]; N = len(ids) - n0 - 1
st = e.fresh(); e.read(ids[:n0], st); c = core.Core(e); y = np.array(ids[n0 + 1:n0 + 1 + N]); base = None; rows = []; print(f"{os.path.basename(sys.argv[1])}, {N} tokens", flush=True)
for d in ds:
    c.home(d); c.begin(st, n0, N + 16); c.stat[:] = 0; L = np.zeros(N); top = np.zeros(N, int); P = []; t = time.time(); step = 0.0
    for k in range(0, N, BLOCK): t1 = time.perf_counter(); n = min(BLOCK, N - k); z = c.step(ids[n0 + k:n0 + k + n]); step += time.perf_counter() - t1; z = core.real(z); m = z.max(-1); s = np.log(np.exp((z - m[:, None]).astype(np.float64)).sum(-1)) + m; L[k:k + n] = s - z[np.arange(n), y[k:k + n]]; top[k:k + n] = z.argmax(-1)
    q = dict(zip(c.STAT, c.stat)); base = (L, top) if base is None else base; x = L - base[0]
    print(f"  d {d:.2f}: loss {L.mean():.4f} ({x.mean():+.4f} +- {x.std() / N ** .5:.4f}) | next token right {(top == y).mean():.3f}, same as with d {ds[0]:g}: {(top == base[1]).mean():.3f} | {N / step:.1f} tok/s, {q['missed'] * carry.EXPERT / 1e6 / N:.0f} MB a token, {q['gave_way'] / N:.1f} of 320 gave way", flush=True); rows.append(x)
if "SAVE" in os.environ: np.save(f"{os.environ['SAVE']}/{os.path.basename(sys.argv[1])}.{N}.npy", np.array(rows))
