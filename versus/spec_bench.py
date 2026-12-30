"""spec_bench.py WAY TOKENS PER [GB]: speed on Spec-Bench (public, 480 questions of 13 kinds: talk, translation, retelling, questions, maths, documents), PER first questions of each kind, the first turn, greedy, no thinking.
WAY: exact or quick. Goes on where it stopped; every line lands in results/spec-WAY-GBROUND.jsonl (env ROUND, e.g. -r2, for a repeat). Run it for one way at a time on a quiet Mac."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import collections, json, os, subprocess, time, dream
from transformers import AutoTokenizer
way, N, per = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); gb = float(sys.argv[4]) if len(sys.argv) > 4 else 4.0; out = f"results/spec-{way}-{gb:g}{os.environ.get('ROUND', '')}.jsonl"; seen = collections.Counter(); todo = []
for l in open(os.path.expanduser("~/.cache/dream-engine/bench/spec_bench.jsonl")):
    q = json.loads(l); kind = q["category"] if q["category"] in ("translation", "summarization", "qa", "math_reasoning", "rag") else "talk: " + q["category"]; seen[kind] += 1
    if seen[kind] <= per: todo.append((q["question_id"], kind, q["turns"][0]))
done = {r["id"] for r in map(json.loads, open(out))} if os.path.exists(out) else set(); todo = [t for t in todo if t[0] not in done]
if todo:
    e = dream.Engine(gb=gb); e.home = dream.Engine.QUICK if way == "quick" else 0; tok = AutoTokenizer.from_pretrained(e.model_path); stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}; power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.split("'")[1]
    for id_, kind, text in todo:
        ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); t0 = time.time(); st = e.fresh(); e.read(ids[:-4], st); t1 = time.time(); at = []; got = [at.append(time.time()) or x for x in e.write(ids[-4:], st, len(ids) - 4, N, stop, ids[:-4])]
        open(out, "a").write(json.dumps(dict(id=id_, kind=kind, prompt=len(ids), read_s=round(t1 - t0, 3), first_s=round(at[0] - t0, 3), tokens=len(got), write_s=round(at[-1] - at[0], 3), passes=e.passes, power=power, text=tok.decode(got)), ensure_ascii=False) + "\n")
rows = [json.loads(l) for l in open(out)]; by = collections.defaultdict(list)
for r in rows: by[r["kind"].split(":")[0]].append(r)
rate = lambda v: sum(r["tokens"] - 1 for r in v) / max(1e-9, sum(r["write_s"] for r in v))
for k, v in [*by.items(), ("all", rows)]: print(f"{way:6}{k:16}{len(v):4} questions, prompt {sum(r['prompt'] for r in v) / len(v):5.0f}, first token {sorted(r['first_s'] for r in v)[len(v) // 2]:5.2f} s, writing {rate(v):5.1f} tok/s, slowest {min(((r['tokens'] - 1) / r['write_s'] for r in v if r['tokens'] > 20 and r['write_s']), default=0):5.1f}", flush=True)
