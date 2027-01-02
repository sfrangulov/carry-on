"""slips_talk.py REQUEST.json: broken words in the answers of a talk («nicего», «Маха»): does the engine bring them in or the model? REQUEST: what pi sends for the turn after it.
Every answer is gone through twice: by the core in one memory over the whole talk, as the server does it, and by MLX (other code, same weights) after a fresh reading. How probable was each written token?"""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import json, re, time, numpy as np, carry, core, talk
q = json.load(open(sys.argv[1])); t = talk.Talk(gb=2.0, save=False); e, tok = t.e, t.tok; c = core.Core(e); T = (1.0, .7, .5); how = dict(top_k=20, top_p=.95); V = e.cfg.vocab_size
word = [tok.decode([i]) for i in range(V)]; cyr = np.array([bool(re.search("[а-яё]", w, re.I)) for w in word]); lat = np.array([bool(re.fullmatch(r"\s?[a-z]+", w)) for w in word])
def look(z, last, y):   # the chance of the written token at each temperature, its rank, the best one; the chance of a Latin piece where the likeliest is Russian
    z = z + t.shy.east if not t.shy.east[last] else z; p = []; slip = []
    for h in T: k, x = carry.allowed(z, h, **how); p.append(float(x[k == y].sum())); slip.append(float(x[lat[k]].sum()) if cyr[z.argmax()] else 0.0)
    return p, int((z > z[y]).sum()) + 1, int(z.argmax()), slip
one, had = e.fresh(), []; total = {"core": np.zeros(3), "MLX": np.zeros(3)}; n = 0; far = []
for j, m in enumerate(q["messages"]):
    if m["role"] != "assistant" or not m.get("content"): continue
    a = t.prompt(q["messages"][:j], q["tools"], "low"); full = t.prompt([*q["messages"][:j + 1], {"role": "user", "content": "x"}], q["tools"], "low"); same = next((i for i, (x, y) in enumerate(zip(a, full)) if x != y), len(a)); end = same + full[same:].index(next(iter(x for x in full[same:] if x in t.stop)))
    assert same >= len(a) - 2 and full[:len(had)] == had, (same, len(a), len(had)); start = same - 1; x = full[start:end + 1]; R = {}; t0 = time.time()
    e.read(full[len(had):start], one); c.begin(one, start); Z = []
    for i in range(0, len(x) - 1, 8): y = x[i:i + 8]; Z += [z.copy() for z in core.real(c.step(y, 8 if i else 0))[:len(y)]]
    e.length = c.end(one, len(y)); had = full[:e.length]; R["core"] = Z
    s = e.fresh(); e.read(full[:start], s); Z = []
    for i in range(0, len(x) - 1, 8): Z += list(np.array(e.logits(e.step(x[i:i + 8], s))).astype(np.float32))
    R["MLX"] = Z; del s; at = max((i for i, k in enumerate(x) if k == t.unthink), default=0)
    L = {k: [look(z, x[i], x[i + 1]) for i, z in enumerate(Z[:len(x) - 1])] for k, Z in R.items()}; n += len(x) - 1 - at; far.append(max(abs(u[0][0] - v[0][0]) for u, v in zip(L["core"], L["MLX"])))
    print(f"\nanswer {j}: {len(x) - 1} tokens after {start}, {time.time() - t0:.0f} s; written tokens of the answer itself with a chance under 10%:", flush=True)
    for i in range(at, len(x) - 1):
        (p, r, b, _), (p2, r2, b2, _) = L["core"][i], L["MLX"][i]
        for k in L: total[k] += L[k][i][3]
        if p2[0] < .10 or lat[x[i + 1]] and cyr[b2]: print(f"  {tok.decode(x[max(0, i - 4):i + 1])[-28:]!r:32} wrote {word[x[i + 1]]!r:14} chance at 1.0: core {p[0]:.3f}, MLX {p2[0]:.3f} | at 0.7: {p2[1]:.3f} | at 0.5: {p2[2]:.3f} | number {r2} after {word[b2]!r}", flush=True)
print(f"\n{n} tokens. Latin pieces to be expected where the likeliest token is Russian, at temperature {T}: core {total['core'].round(2)}, MLX {total['MLX'].round(2)}; largest difference of a chance between the two {max(far):.3f}")
