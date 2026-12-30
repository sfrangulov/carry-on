"""dice.py TASKS TOKENS WAY...: speed with the model's usual temperature. WAY: own: the head names its most probable token, one: it throws the model's dice. env DARE: how many tokens it may propose."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import json, time, dream; from talk import copied; from tasks import TASKS
from transformers import AutoTokenizer
e = dream.Engine(gb=4.0); e.home = 0; tok = AutoTokenizer.from_pretrained(e.model_path); how = {k: v for k, v in json.load(open(f"{e.model_path}/generation_config.json")).items() if k in ("temperature", "top_p", "top_k")}; N = int(sys.argv[2]); core = e.core = dream.core_of(e); guess = core.guess; print(how, flush=True); res = {}
for name in sys.argv[1].split(","):
    ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": TASKS[name]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); st = e.fresh(); e.read(ids[:-4], st); tail = e.tail; texts = {}
    for seed in (1, 2):
        for way in sys.argv[3:]:
            w, d = (way.split(":") + ["1"])[:2]; e.dare = int(d); core.guess = guess if w == "one" else (lambda new, most, sure=0.0, draw=None, place=0: guess(new, most, sure)); e.tail = tail; t = []; out = [t.append(time.time()) or x for x in e.write(ids[-4:], copied(st), len(ids) - 4, N, (), ids[:-4], seed=seed, **how)]
            res.setdefault((name, way), []).append(((N - 1) / (t[-1] - t[0]), (N - 1) / e.passes)); texts.setdefault(seed, set()).add(tuple(out))
    print(name, "the same text whoever guesses:", all(len(x) == 1 for x in texts.values()), flush=True)
for (name, way), v in res.items(): print(f"{name:5} {way:6} {max(x[0] for x in v):5.1f} tok/s, tokens a pass {sum(x[1] for x in v) / len(v):.2f} | {[(round(a, 1), round(b, 2)) for a, b in v]}", flush=True)
