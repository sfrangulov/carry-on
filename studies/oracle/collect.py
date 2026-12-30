"""collect.py OUT TOKENS: what the model's experts are for every token of real texts, with what is known before the token is computed: the last hidden row of the token before it. Pieces of 4,096 tokens, each a talk of its own."""
import sys; sys.path.insert(0, __file__.rsplit("/", 3)[0])
import glob, json, os, time, numpy as np, mlx.core as mx, dream
from transformers import AutoTokenizer
out, N = sys.argv[1], int(sys.argv[2]); P = 4096; e = dream.Engine(gb=2.0); tok = AutoTokenizer.from_pretrained(e.model_path); os.makedirs(out, exist_ok=True); site = glob.glob(".venv/lib/python3*/site-packages")[0]
def texts():   # public texts only, kinds in turn
    ans = [json.loads(l) for l in open("results/humaneval.jsonl")]; ans = [a["text"] for a in ans if a["rule"] == 0]; talk = "\n\n".join(ans); book = open(os.path.expanduser("~/projects/claude-code-handbook-ru/README.md"), encoding="utf-8").read()
    code = [open(f, encoding="utf-8").read() for f in sorted(glob.glob(f"{site}/mlx_vlm/models/*/language.py") + glob.glob(f"{site}/transformers/models/*/modeling_[a-d]*.py"))[::7]]
    kinds = [tok.encode(talk), tok.encode(book), tok.encode("\n\n".join(code)[:3_000_000])]; at = [0] * 3
    while any(a + P <= len(k) for a, k in zip(at, kinds)):
        for i, k in enumerate(kinds):
            if at[i] + P <= len(k): yield i, k[at[i]:at[i] + P]; at[i] += P
got, keep, routes = 0, e.pool.keep, {}
e.pool.keep = lambda layer, s: (routes.__setitem__(layer, np.sort(s, 1).astype(np.uint8)), keep(layer, s))[1]
for n, (kind, ids) in enumerate(texts()):
    if got >= N: break
    f = f"{out}/{n:04d}.npz"; got += P
    if os.path.exists(f): continue
    last = {}; t = time.time(); e.read(ids, e.fresh(), lambda i, h: last.update(h=h) if i == 39 else None); h = mx.concatenate([e.mixer(last["h"][:, a:a + 512]) for a in range(0, P, 512)], axis=1); mx.eval(h)
    np.savez(f + ".part.npz", ids=np.array(ids, np.int32), kind=kind, hidden=np.array(h[0].astype(mx.float16).view(mx.uint16)), routes=np.stack([routes[i] for i in range(40)], 1)); os.rename(f + ".part.npz", f); print(n, kind, f"{P / (time.time() - t):.0f} tok/s", flush=True)
