"""judge_mlx.py KEYS: an independent look at the answers of results/ifeval-*.jsonl. MLX reads every answer whole (other code than the Metal core that wrote it) and says at each token which one it would have taken, and how far apart the two were in logits. Float16 is noisy in this model: on plain text the core and MLX name the same next token 93 to 97 times of 100 (quality.py), so the exact mode cannot agree more often than that; quick must agree less."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import json, os, numpy as np, mlx.core as mx, dream
from transformers import AutoTokenizer
B = os.path.expanduser("~/.cache/dream-engine/bench"); key = {r["prompt"]: r["key"] for r in map(json.loads, open(f"{B}/ifeval.jsonl"))}; want = [int(x) for x in sys.argv[1].split(",")]
A = {w: {key[r["prompt"]]: r for r in map(json.loads, open(f"results/ifeval-{w}.jsonl"))} for w in ("exact", "quick")}
e = dream.Engine(gb=4.0); e.home = 0; tok = AutoTokenizer.from_pretrained(e.model_path); total = {w: [0, 0, []] for w in A}; first = []
for k in want:
    q = tok.encode(tok.apply_chat_template([{"role": "user", "content": A["exact"][k]["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); T = {w: tok.encode(A[w][k]["text"], add_special_tokens=False)[:400] for w in A}
    for w, a in T.items():
        last = {}; e.read(q + a, e.fresh(), lambda i, h: last.update(h=h) if i == 39 else None); z = e.lm.lm_head(e.mixer(last["h"][:, len(q) - 1:len(q) - 1 + len(a)])).astype(mx.float32)[0]
        y = mx.array(a); gap = np.array(z.max(-1) - mx.take_along_axis(z, y[:, None], axis=-1)[:, 0]); t = total[w]; t[0] += len(a); t[1] += int((gap == 0).sum()); t[2] += gap[gap > 0].tolist()
        if w == "exact":
            n = next((i for i, (x, v) in enumerate(zip(a, T["quick"])) if x != v), None)
            if n is not None: first.append((k, n, repr(tok.decode([a[n]])), repr(tok.decode([T["quick"][n]])), round(float(z[n, a[n]] - z[n, T["quick"][n]]), 2)))
for w, (n, same, g) in total.items(): print(f"{w}: {n} tokens, MLX takes the same {same / n:.4f} | where not, it prefers another by: median {np.median(g) if g else 0:.3f}, 90% {np.quantile(g, .9) if g else 0:.3f}, most {max(g) if g else 0:.3f} logits")
print("where the two answers part: question, token, exact took, quick took, MLX for exact over quick in logits"); [print("  ", *f) for f in first]
