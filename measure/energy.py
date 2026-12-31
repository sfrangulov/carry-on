"""energy.py TASK TOKENS SETTING...: speed and joules a token of the exact mode, settings in turn, twice, in turned order the second time. SETTING: DEPTH of the run ahead : 1 with the head or 0 : pace (0: full speed), e.g. 2:1:0 0:1:15."""
import os, sys; sys.path[:0] = [os.path.join(__file__.rsplit("/", 2)[0], "versus"), __file__.rsplit("/", 2)[0]]
import time, carry; from tasks import TASKS; from power import Power; from talk import copied
from transformers import AutoTokenizer
e = carry.Engine(gb=float(os.environ.get("GB", 4))); e.home = 0; tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": TASKS[sys.argv[1]]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); N = int(sys.argv[2]); st = e.fresh(); e.read(ids[:-4], st); tail = e.tail
def go(n, block=8, pace=0): e.tail = tail; t = []; out = [t.append(time.time()) or x for x in e.write(ids[-4:], copied(st), len(ids) - 4, n, (), ids[:-4], block, pace)]; return out, (n - 1) / (t[-1] - t[0])
go(30); res, texts = {}, set()
for turn in (sys.argv[3:], sys.argv[3:][::-1]):
    for s in turn:
        depth, head, pace = s.split(":"); e.ahead = int(depth); e.core.head, keep = (e.core.head if head == "1" else None), e.core.head
        with Power() as p: out, v = go(N, pace=float(pace))
        e.core.head = keep; texts.add(tuple(out)); w = p.w; res.setdefault(s, []).append((round(v, 1), round(w["all_power"], 1), round(w["all_power"] / v, 3), p.line(v).partition(" ! ")[2][:40]))
for s, v in res.items(): print(f"depth:head:pace {s:8} best {max(x[0] for x in v):5.1f} tok/s, least {min(x[2] for x in v):.2f} J a token | (tok/s, W, J, others) {v}", flush=True)
print("the same text everywhere:", len(texts) == 1)
