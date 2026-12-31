"""slips_draw.py REQUEST.json OUT.jsonl: the same answers in Russian drawn again and again, after the same thoughts, with three ways of choosing a token. Words to be judged are found by slips_count.py."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import json, os, time, numpy as np, carry, core, talk
q = json.load(open(sys.argv[1])); t = talk.Talk(gb=4.0, save=False); e, tok = t.e, t.tok; M = q["messages"]; done = {(d["name"], d["way"], d["seed"]) for d in map(json.loads, open(sys.argv[2]))} if os.path.exists(sys.argv[2]) else set(); far = open(sys.argv[2], "a")
WAYS = {"1.0 / 0.95": dict(temperature=1.0, top_p=.95, top_k=20), "0.7 / 0.80": dict(temperature=.7, top_p=.8, top_k=20), "0.4 / 0.80": dict(temperature=.4, top_p=.8, top_k=20)}
def cut(j):   # everything up to the end of the thoughts
    x = t.prompt([*M[:j + 1], {"role": "user", "content": "x"}], q["tools"], "low"); a = len(t.prompt(M[:j], q["tools"], "low")); return x[:x.index(t.unthink, a - 2) + 2]
ask = lambda text: t.prompt([M[0], {"role": "user", "content": text}], q["tools"], "off")
C = {"mac": cut(10), "what my mac does": cut(6), "what can you do": cut(2), "sky": ask("Почему небо голубое, а закат красный? Объясни простыми словами, в двух абзацах."), "git": ask("Объясни коллеге, чем git rebase отличается от git merge и когда что выбирать. Без кода, три абзаца."), "letter": ask("Напиши вежливое письмо соседям по дому: в субботу с 10 до 14 будет шумный ремонт, извинись и оставь контакты для связи.")}
s = e.fresh(); x = C["mac"]; e.read(x[:-1], s); c = core.Core(e); c.begin(s, len(x) - 1)   # how sure is the model of «Мака» at that place?
y = tok.encode("Вот состояние Ма", add_special_tokens=False); z = core.real(c.step([x[-1], *y][:8]))[len(y)]; k, p = carry.allowed(z, 1.0, .95, 20); print("after «Вот состояние Ма»:", [(tok.decode([int(a)]), round(float(b), 3)) for a, b in zip(k[:5], p)], flush=True); del s, c
for name, x in C.items():
    s = e.fresh(); e.read(x[:-1], s)
    for way, how in WAYS.items():
        t0 = time.time(); n = 0
        for seed in range(int(sys.argv[3]) if len(sys.argv) > 3 and not way.startswith("1.0") else 4):
            if (name, way, seed) in done: continue
            o = list(e.write(x[-1:], talk.copied(s), len(x) - 1, 420, t.stop, x[:-1], seed=seed, shy=t.shy, **how)); n += len(o); far.write(json.dumps(dict(name=name, way=way, seed=seed, tokens=len(o), text=tok.decode(o)), ensure_ascii=False) + "\n"); far.flush()
        print(f"{name:18} {way}: {n} tokens, {n / (time.time() - t0):.0f} tok/s", flush=True)
