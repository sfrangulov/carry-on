"""public.py BENCH WAY COUNT: public quality benchmarks, the first COUNT questions. BENCH: gsm8k (school maths), ifeval (does it do what it was told), mgsm_ru (gsm8k in Russian) or mmlu_ru (knowledge in Russian, four answers to choose from, the letter at once; where the model starts to reason instead, it is asked again with the answer begun for it; fetch_russian.py brings both); WAY: exact or quick. Greedy, no thinking. Goes on where it stopped: results/BENCH-WAY.jsonl, with TAG=-NAME a file of its own. DRAW=temperature=.7,top_p=.8,top_k=20: words are drawn with these settings, the number of the question is the seed.
Judging: all but ifeval here; ifeval by Google's own code: uv run --no-project --with absl-py,langdetect,nltk,immutabledict python tests/ifeval_judge.py"""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import json, os, re, carry
from transformers import AutoTokenizer
bench, way, count = sys.argv[1], sys.argv[2], int(sys.argv[3]); B = os.path.expanduser("~/.cache/carry-on/bench"); out = f"results/{bench}-{way}{os.environ.get('TAG', '')}.jsonl"
tasks = [json.loads(l) for l in open(f"{B}/{'gsm8k_test' if bench == 'gsm8k' else bench}.jsonl")][:count]; done = {r["n"] for r in map(json.loads, open(out))} if os.path.exists(out) else set()
plain = lambda t: re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}\b)", "", re.sub(r"(?<=\d),(?=\d{1,2}\b)", ".", t)) if bench == "mgsm_ru" else t   # 1 200 and 3,5 as they are written in Russian
number = lambda t: (re.findall(r"-?\d[\d,]*(?:\.\d+)?", plain(t.split("####")[-1])) or [""])[0].replace(",", "")
letter = lambda t: (re.match(r"[\s*#(]*([ABCD])(?=\s*(?:$|[*.):\n]))", t.translate(str.maketrans("АВС", "ABC"))) or ["", ""])[1]   # Cyrillic А, В, С too; the first letter of a word is no answer
how = {k: int(v) if v.isdigit() else float(v) for k, v in (a.split("=") for a in os.environ.get("DRAW", "").split(",") if a)}
same = lambda a, b: a == b or (a and b and abs(float(a) - float(b)) < 1e-6)
if len(done) < len(tasks):
    e = carry.Engine(gb=float(os.environ.get("GB", 4))); e.home = carry.Engine.QUICK if way == "quick" else 0; tok = AutoTokenizer.from_pretrained(e.model_path); stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    for n, t in enumerate(tasks):
        if n in done: continue
        if bench == "mgsm_ru": text = t["question"] + "\n\nРассуждай по шагам. В конце напиши строку `#### ЧИСЛО`, в которой стоит только итоговое число."
        elif bench == "mmlu_ru": text = t["question"] + "\n\nОтветь одной буквой: A, B, C или D."
        else: text = t["question"] + "\n\nReason step by step. End with a line `#### NUMBER` that holds only the final number." if bench == "gsm8k" else t["prompt"]
        ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); st = e.fresh(); e.read(ids[:-4], st); got = [x for x in e.write(ids[-4:], st, len(ids) - 4, {"ifeval": 1500, "mmlu_ru": 4}.get(bench, 900), stop, ids[:-4], seed=n, **how) if x not in stop]; a = tok.decode(got)
        begun = bench == "mmlu_ru" and not letter(a)
        if begun: ids += tok.encode("Ответ: **", add_special_tokens=False); st = e.fresh(); e.read(ids[:-4], st); got = [x for x in e.write(ids[-4:], st, len(ids) - 4, 4, stop, ids[:-4]) if x not in stop]; a = tok.decode(got)
        r = dict(n=n, tokens=len(got), text=a); r.update(dict(prompt=text) if bench == "ifeval" else dict(begun=begun, ok=letter(a) == t["answer"]) if bench == "mmlu_ru" else dict(ok=bool(same(number(a), number(t["answer"]))))); open(out, "a").write(json.dumps(r, ensure_ascii=False) + "\n")
rows = [json.loads(l) for l in open(out)]; print(f"{bench} {way}: {len(rows)} questions" + (f", right {sum(r['ok'] for r in rows)}" + (f", wrong {[r['n'] for r in rows if not r['ok']]}" if len(rows) <= 100 else "") if bench != "ifeval" else ""))
