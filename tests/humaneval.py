"""humaneval.py OUT RULE[,RULE...] [FROM TO]: 164 small functions with hidden tests (HumanEval, fetched into ~/.cache/dream-engine/humaneval), greedy, no thinking, the same tasks for every rule of the empty chair.
Goes on where it stopped. The code of the model runs in a sandbox: no network, no writing under /Users, 10 seconds."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import gzip, json, os, re, subprocess, tempfile, time, dream
from transformers import AutoTokenizer
def judge(p, text):
    m = re.findall(r"```(?:python)?\n(.*?)(?:```|$)", text, re.S); body = max(m, key=len) if m else text; code = (body if f"def {p['entry_point']}" in body else p["prompt"] + body); head = p["prompt"].split(f"def {p['entry_point']}")[0]
    with tempfile.TemporaryDirectory(dir="/private/tmp") as d:
        f = os.path.join(os.path.realpath(d), "t.py"); open(f, "w").write(f"{head}\n{code}\n\n{p['test']}\ncheck({p['entry_point']})\n")
        try: return subprocess.run(["sandbox-exec", "-p", '(version 1)(allow default)(deny network*)(deny file-write* (subpath "/Users"))', "/usr/bin/python3" if False else sys.executable, "-I", f], cwd=d, capture_output=True, timeout=10).returncode == 0
        except subprocess.TimeoutExpired: return False
if __name__ == "__main__":
    out, rules = sys.argv[1], [float(x) for x in sys.argv[2].split(",")]; tasks = [json.loads(x) for x in gzip.open(os.path.expanduser("~/.cache/dream-engine/humaneval/HumanEval.jsonl.gz"), "rt")]; a, b = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, len(tasks))
    done = {(r["task"], r["rule"]): r for r in map(json.loads, open(out))} if os.path.exists(out) else {}; e = dream.Engine(gb=float(os.environ.get("GB", 4))); tok = AutoTokenizer.from_pretrained(e.model_path); stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    from talk import copied
    for p in tasks[a:b]:
        todo = [r for r in rules if (p["task_id"], r) not in done]
        if not todo: continue
        q = f"Complete this Python function. Answer with the whole function in one code block, no explanations.\n```python\n{p['prompt']}```"; ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False); st = e.fresh(); e.read(ids[:-4], st)
        for r in todo:
            e.home = r
            if e.core: e.core.home(r)
            t = time.time(); new = list(e.write(ids[-4:], copied(st), len(ids) - 4, 700, stop, ids[:-4])); w = time.time() - t; text = tok.decode([x for x in new if x not in stop]); x = dict(task=p["task_id"], rule=r, ok=judge(p, text), tokens=len(new), s=round(w, 2), text=text); done[p["task_id"], r] = x; open(out, "a").write(json.dumps(x, ensure_ascii=False) + "\n")
    base = [done.get((p["task_id"], rules[0])) for p in tasks]
    for r in rules:
        v = [done.get((p["task_id"], r)) for p in tasks]; both = [(x, y) for x, y in zip(base, v) if x and y]; n = len(both)
        if n: print(f"rule {r:g}: {sum(y['ok'] for _, y in both)} of {n} solved | against rule {rules[0]:g}: won {sum(y['ok'] and not x['ok'] for x, y in both)}, lost {sum(x['ok'] and not y['ok'] for x, y in both)}, the same text {sum(x['text'] == y['text'] for x, y in both)} | {sum(y['tokens'] for _, y in both) / sum(y['s'] for _, y in both):.1f} tok/s", flush=True)
