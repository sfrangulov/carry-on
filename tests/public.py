"""public.py BENCH WAY COUNT: public quality benchmarks, the first COUNT questions. BENCH: gsm8k (school maths) or ifeval (does it do what it was told); WAY: exact or quick. Greedy, no thinking. Goes on where it stopped: results/BENCH-WAY.jsonl, with TAG=-NAME a file of its own.
Judging: gsm8k here; ifeval by Google's own code: uv run --no-project --with absl-py,langdetect,nltk,immutabledict python tests/ifeval_judge.py"""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import json, os, re, carry
from transformers import AutoTokenizer
bench, way, count = sys.argv[1], sys.argv[2], int(sys.argv[3]); B = os.path.expanduser("~/.cache/carry-on/bench"); out = f"results/{bench}-{way}{os.environ.get('TAG', '')}.jsonl"
tasks = [json.loads(l) for l in open(f"{B}/{'gsm8k_test' if bench == 'gsm8k' else 'ifeval'}.jsonl")][:count]; done = {r["n"] for r in map(json.loads, open(out))} if os.path.exists(out) else set()
number = lambda t: (re.findall(r"-?\d[\d,]*(?:\.\d+)?", t.split("####")[-1]) or [""])[0].replace(",", "")
same = lambda a, b: a == b or (a and b and abs(float(a) - float(b)) < 1e-6)
if len(done) < len(tasks):
    e = carry.Engine(gb=float(os.environ.get("GB", 4))); e.home = carry.Engine.QUICK if way == "quick" else 0; tok = AutoTokenizer.from_pretrained(e.model_path); stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    for n, t in enumerate(tasks):
        if n in done: continue
        text = t["question"] + "\n\nReason step by step. End with a line `#### NUMBER` that holds only the final number." if bench == "gsm8k" else t["prompt"]
        ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); st = e.fresh(); e.read(ids[:-4], st); got = [x for x in e.write(ids[-4:], st, len(ids) - 4, 900 if bench == "gsm8k" else 1500, stop, ids[:-4]) if x not in stop]; a = tok.decode(got)
        r = dict(n=n, tokens=len(got), text=a); r.update(dict(ok=bool(same(number(a), number(t["answer"])))) if bench == "gsm8k" else dict(prompt=text)); open(out, "a").write(json.dumps(r, ensure_ascii=False) + "\n")
rows = [json.loads(l) for l in open(out)]; print(f"{bench} {way}: {len(rows)} questions" + (f", right {sum(r['ok'] for r in rows)}, wrong {[r['n'] for r in rows if not r['ok']]}" if bench == "gsm8k" else ""))
