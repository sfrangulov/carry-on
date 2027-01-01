"""calib.py: open texts on which the experts are listened to (learn) and others on which the result is judged (exam), through the rows API of Hugging Face. Nothing of the benchmarks used later (HumanEval, GSM8K, IFEval) and nothing of the user.
Writes ~/.cache/carry-on/calib/{learn,exam}.json: [kind, text]; the sources with their licences are printed."""
import json, os, time, urllib.parse, urllib.request
D = os.path.expanduser("~/.cache/carry-on/calib"); os.makedirs(D, exist_ok=True)
def ask(path, **q):
    for k in range(6):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(f"https://datasets-server.huggingface.co/{path}?{urllib.parse.urlencode(q)}", headers={"User-Agent": "python"}), timeout=60))
        except Exception as e: err = e; time.sleep(2 + 4 * k)
    print("  !", q.get("dataset"), err); return {"rows": []}
def talk(ms, role, text, names): return "".join(f"<|im_start|>{names.get(m[role], m[role])}\n{m[text].strip()}<|im_end|>\n" for m in ms if m.get(text))
SOURCES = {   # kind: dataset, config, split, row -> text, characters to learn from, characters for the exam
    "ru": ("HuggingFaceFW/fineweb-2", "rus_Cyrl", "train", lambda r: r["text"], 110000, 30000),
    "en": ("HuggingFaceFW/fineweb", "default", "train", lambda r: r["text"], 110000, 30000),
    "kk": ("HuggingFaceFW/fineweb-2", "kaz_Cyrl", "train", lambda r: r["text"], 30000, 12000),
    "code": ("Nan-Do/code-search-net-python", "default", "train", lambda r: r["original_string"], 110000, 30000),
    "instruct": ("HuggingFaceH4/ultrachat_200k", "default", "train_sft", lambda r: talk(r["messages"], "role", "content", {}), 90000, 25000),
    "think": ("open-thoughts/OpenThoughts-114k", "default", "train", lambda r: talk(r["conversations"], "from", "value", {"human": "user", "gpt": "assistant"}).replace("<|begin_of_thought|>", "<think>").replace("<|end_of_thought|>", "</think>").replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", ""), 110000, 30000),
    "tools": ("NousResearch/hermes-function-calling-v1", "func_calling", "train", lambda r: talk(r["conversations"], "from", "value", {"human": "user", "gpt": "assistant"}), 90000, 25000)}
if __name__ == "__main__":
    out = {"learn": [], "exam": []}
    for kind, (ds, cfg, split, get, learn, exam) in SOURCES.items():
        for part, want, start in (("learn", learn, 1000), ("exam", exam, 50)):   # far apart
            have, at = 0, start
            while have < want and at < start + 900:
                rows = ask("rows", dataset=ds, config=cfg, split=split, offset=at, length=50).get("rows", []); at += 50
                if not rows: break
                for r in rows:
                    t = get(r["row"])[:12000]
                    if len(t) > 200 and have < want: out[part].append([kind, t]); have += len(t)
            print(f"{kind:9} {part:5} {have:7} characters from {ds} {cfg}", flush=True)
    for p, x in out.items(): json.dump(x, open(f"{D}/{p}.json", "w"), ensure_ascii=False)
    for ds in sorted({s[0] for s in SOURCES.values()}):
        try: c = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{ds}", timeout=30)); print(ds, "| licence:", c.get("cardData", {}).get("license"), "| revision", c["sha"][:12])
        except Exception as e: print(ds, e)
