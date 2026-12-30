"""home_kl.py FILE TOKENS CONFIG...: how far from the exact mode does the home rule lead? KL of the next token's odds, a far finer measure than the loss. CONFIG: d[/invite], or d@a-b for the layers a to b only; d:p slack only for tokens after which the exact mode is surer than p (d:-p: less sure); d:even slack for every other token."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import os, time, numpy as np, mlx.core as mx, dream, core
from transformers import AutoTokenizer
N, n0 = int(sys.argv[2]), 300; e = dream.Engine(gb=float(os.environ.get("GB", 4))); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(open(os.path.expanduser(sys.argv[1]), encoding="utf-8").read())[:n0 + N + 1]; N = (len(ids) - n0 - 1) // 8 * 8
st = e.fresh(); e.read(ids[:n0], st); c = core.Core(e); y = mx.array(ids[n0 + 1:n0 + 1 + N]); base = None; print(f"{os.path.basename(sys.argv[1])}, {N} tokens", flush=True)
def run(ease=np.ones(N)):
    c.begin(st, n0, N + 16); c.stat[:] = 0; Z, t = [], 0.0
    for k in range(0, N, 8): c.ease(ease[k:k + 8]); t1 = time.perf_counter(); z = c.step(ids[n0 + k:n0 + k + 8]); t += time.perf_counter() - t1; Z.append(np.array(z))
    return np.concatenate(Z), t
def logp(z): z = mx.array(z).view(mx.float16).astype(mx.float32); return z - mx.logsumexp(z, axis=-1, keepdims=True)
c.home(0); base, t = run(); sure = np.concatenate([np.array(mx.exp(logp(base[k:k + 64]).max(-1))) for k in range(0, N, 64)]); print(f"  exact: {N / t:.0f} tok/s, {c.stat[1] * dream.EXPERT / 1e6 / N:.0f} MB a token", flush=True)
for conf in sys.argv[3:]:
    d, _, span = conf.partition("@"); d, _, when = d.partition(":"); d, _, inv = d.partition("/"); on = np.ones(N, bool) if not when else np.arange(N) % 2 == 0 if when == "even" else sure > float(when) if float(when) > 0 else sure <= -float(when); D = np.zeros(40, np.float32); a, b = map(int, (span or "0-39").split("-")); D[a:b + 1] = float(d); c.home(D, float(inv or 4)); z, t = run(on); q = dict(zip(c.STAT, c.stat)); kl, same, dl = [], [], []
    for k in range(0, N, 64): p, r = logp(base[k:k + 64]), logp(z[k:k + 64]); g = y[k:k + 64, None]; o = mx.sum(mx.exp(p) * (p - r), axis=-1), p.argmax(-1) == r.argmax(-1), (mx.take_along_axis(p, g, -1) - mx.take_along_axis(r, g, -1))[:, 0]; mx.eval(o); [x.append(np.array(v)) for x, v in zip((kl, same, dl), o)]
    kl, same, dl = map(np.concatenate, (kl, same, dl)); B = kl.reshape(-1, 8).mean(1)
    print(f"  {conf:12} KL {kl.mean():.4f} +- {B.std() / len(B) ** .5:.4f} | loss {dl.mean():+.4f} | same first choice {same.mean():.3f} | {N / t:3.0f} tok/s, waited for {q['missed'] * dream.EXPERT / 1e6 / N:5.1f} MB a token, invited {q['invited'] * dream.EXPERT / 1e6 / N:4.1f} | {q['gave_way'] / N:.1f} of 320 gave way" + (f" | {on.mean():.2f} of the tokens with slack: KL {kl[on].mean():.4f} there, {kl[~on].mean():.4f} at the others" if when else ""), flush=True)
