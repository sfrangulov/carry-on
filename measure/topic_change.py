"""topic_change.py GB: the share of experts found in memory right after the topic changes, one token a pass, a layer ahead on.
The texts come from one commit of this repository and from Python's own library, so that later edits do not change the question.
1) inside one text: pieces of 200 tokens of different files one after another, fed token by token, so the pool knows only the piece before; 2) new questions: the prompt is read first, which fills the pool anew."""
import subprocess, sys, time, heapq, smtplib, csv, textwrap, argparse, calendar; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import numpy as np, mlx.core as mx, carry, core
from transformers import AutoTokenizer
from tasks import TASKS
gb = float(sys.argv[1]); N = 200; e = carry.Engine(gb=gb); tok = AutoTokenizer.from_pretrained(e.model_path); enc = lambda s: tok.encode(s, add_special_tokens=False)
src = lambda m, at: open(m.__file__, encoding="utf-8").read()[at:at + 4000]; doc = lambda p, at: subprocess.run(["git", "-C", sys.path[0], "show", f"a12337d:{p}"], capture_output=True, check=True, encoding="utf-8").stdout[at:at + 4000]
W = ((0, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, 200))
def show(name, runs, last=6):
    a = np.array(runs, float); print(f"{name:34s} n={len(a):2d} " + " | ".join(f"{x + 1}-{y}: {100 - a[:, x:y, 0].mean() / 3.2:4.1f}% {a[:, x:y, 1].mean():4.1f} ms" for x, y in W[:last]), flush=True); return a
def one(c, b):
    m, t = c.stat[1], time.perf_counter(); z = c.step([b]); t = time.perf_counter() - t; return z, (c.stat[1] - m, 1e3 * t)
P = [("py", src(heapq, 6000)), ("py", src(smtplib, 9000)), ("ru", doc("README.ru.md", 6000)), ("metal", doc("core/core.metal", 6000)), ("en", doc("README.md", 9000)), ("py", src(argparse, 30000)), ("py", src(csv, 5000)), ("ru", doc("README.ru.md", 30000)),
     ("py", src(textwrap, 7000)), ("py", src(calendar, 9000)), ("en", doc("README.md", 30000)), ("metal", doc("core/core.metal", 20000)), ("py", src(smtplib, 20000))]
ids = [enc(s)[:N] for _, s in P]; assert all(len(i) == N for i in ids), [len(i) for i in ids]
st = e.fresh(); first = enc(doc("README.md", 20000))[:200]; e.read(first, st); c = core.Core(e); c.begin(st, len(first)); got = [[one(c, b)[1] for b in piece] for piece in ids]; c.end(st); k = [p[0] for p in P]
print(f"== {gb} GB, inside one text: {len(P)} pieces of {N} tokens"); pairs = range(1, len(P))
show("another file, the same language", [got[i] for i in pairs if k[i] == k[i - 1]]); show("another topic or language", [got[i] for i in pairs if k[i] != k[i - 1]]); a = show("all changes", [got[i] for i in pairs]); print(f"a change costs {a[:, :50, 1].sum(1).mean() - 50 * a[:, 100:, 1].mean():.0f} ms in the first 50 tokens, against the speed of the tokens 101-200")
for i in pairs: show(f"   {k[i - 1]} to {k[i]}", [got[i]])
Q = [TASKS["code"], TASKS["ru"], TASKS["edit"], "Write a friendly email to a neighbour asking to water the plants for two weeks.", TASKS["tool"], "Explain how a heat pump works and when it is a bad idea."]; res = []
for q in Q:
    x = tok.encode(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
    st = e.fresh(); h = e.read(x, st); b = int(np.argmax(np.array(e.logits(h))[-1])); c.begin(st, len(x)); r = []
    for _ in range(100): z, s = one(c, b); r.append(s); b = int(core.real(z[0]).argmax())
    c.end(st); res.append(r); print(f"   question of {len(x)} tokens", end=" "); show("", [r], 5)
print(f"== {gb} GB, a new question, its prompt read first"); show("all questions", res, 5)
