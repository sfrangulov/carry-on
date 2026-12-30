"""solve_test.py OUT [FROM TO]: does checking itself make the model better? The 164 tasks of HumanEval; the first answers are those of humaneval.py in the exact mode, the hidden tests judge only the end. Goes on where it stopped."""
import sys; sys.path[:0] = [__file__.rsplit("/", 2)[0], __file__.rsplit("/", 1)[0]]
import gzip, json, os, time, dream, solve
from transformers import AutoTokenizer
from talk import copied
out = sys.argv[1]; tasks = [json.loads(x) for x in gzip.open(os.path.expanduser("~/.cache/dream-engine/humaneval/HumanEval.jsonl.gz"), "rt")]; a, b = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 164)
first = {r["task"]: r for r in map(json.loads, open("results/humaneval.jsonl")) if r["rule"] == 0}; done = {r["task"]: r for r in map(json.loads, open(out))} if os.path.exists(out) else {}; box = []
def ask(messages, think, seed):
    if not box: e = dream.Engine(gb=4.0); e.home = 0; tok = AutoTokenizer.from_pretrained(e.model_path); box.extend([e, tok, {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}])
    t0 = time.time(); e, tok, stop = box; ids = tok.encode(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=think), add_special_tokens=False); st = e.fresh(); e.read(ids[:-4], st); how = dict(temperature=.6, top_p=.95, top_k=20, seed=seed) if think else {}
    t = tok.decode([x for x in e.write(ids[-4:], st, len(ids) - 4, 3000 if think else 900, stop, ids[:-4], **how) if x not in stop]); ask.tokens += e.length - len(ids)
    print(f'  asked, think {think}: {e.length - len(ids)} tokens, {time.time() - t0:.0f} s', flush=True)
    return t.split("</think>")[-1] if not think or "</think>" in t else ask(messages, False, seed)   # still thinking at the limit: a short answer then
for p in tasks[a:b]:
    if p["task_id"] in done: continue
    ask.tokens = 0; t = time.time(); code, story = solve.solve(ask, p["prompt"], first[p["task_id"]]["text"]); ok = solve.run(f"{code}\n\n{p['test']}\ncheck({p['entry_point']})\n") is None; r = dict(task=p["task_id"], before=first[p["task_id"]]["ok"], ok=ok, s=round(time.time() - t, 1), more=ask.tokens, **story); done[p["task_id"]] = r; open(out, "a").write(json.dumps(r, ensure_ascii=False) + "\n")
v = list(done.values()); print(f"{len(v)} tasks: one answer {sum(r['before'] for r in v)}, after checking itself {sum(r['ok'] for r in v)}; mended {[r['task'][10:] for r in v if r['ok'] and not r['before']]}, spoilt {[r['task'][10:] for r in v if r['before'] and not r['ok']]}, still wrong {[r['task'][10:] for r in v if not r['ok'] and not r['before']]}; tried again {sum(r['tries'] > 1 for r in v)}, without any example {sum(r['tests'] == 0 for r in v)}, {sum(r['s'] for r in v):.0f} s more")
