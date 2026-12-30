"""A long document through the server: first question reads it, the others must not; after a restart the state comes from the disk."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import json, os, sys, time, urllib.request
Q = json.load(open("studies/questions.json")); doc = open(os.path.expanduser("~/projects/claude-code-handbook-ru/README.md"), encoding="utf-8").read()[:int(sys.argv[1]) if len(sys.argv) > 1 else 34000]
for q in (Q if isinstance(Q, list) else Q["questions"])[:int(sys.argv[2]) if len(sys.argv) > 2 else 3]:
    ms = [{"role": "system", "content": "Отвечай по документу, одним-двумя предложениями.\n\n" + doc}, {"role": "user", "content": q["q"] if "q" in q else q["question"]}]
    t = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8765/v1/chat/completions", json.dumps({"messages": ms, "reasoning_effort": "none", "temperature": 0, "max_tokens": 120}).encode(), {"Content-Type": "application/json"}), timeout=300)); x = r["timings"]
    print(f"{time.time() - t:5.1f} s, read {x['read_s']} s, knew {x['known']} of {x['prompt']}, {x['per_s']} tok/s |", r["choices"][0]["message"]["content"].replace("\n", " ")[:260], "| must have:", q.get("answer") or q.get("a") or q.get("must"))
