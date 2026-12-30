"""Sessions of Claude Code -> one time-ordered stream of tokens. Stays on this Mac: the output goes to the folder given."""
import sys, json, glob, os, datetime, hashlib
import numpy as np
from tokenizers import Tokenizer
out = sys.argv[1]; tok = Tokenizer.from_file(sys.argv[2]); CAP = 40000
KIND = {"context": 0, "prose": 1, "code": 2}
seen, ev = set(), []   # ev: (time, session, kind, text)
def strings(x):
    if isinstance(x, str): yield x
    elif isinstance(x, dict):
        for v in x.values(): yield from strings(v)
    elif isinstance(x, list):
        for v in x: yield from strings(v)
for f in glob.glob(os.path.expanduser("~/.claude/projects/**/*.jsonl"), recursive=True):
    for line in open(f, encoding="utf-8", errors="replace"):
        try: d = json.loads(line)
        except ValueError: continue
        if d.get("type") not in ("user", "assistant") or not d.get("timestamp"): continue
        c = (d.get("message") or {}).get("content")
        for b in ([{"type": "text", "text": c}] if isinstance(c, str) else c or []):
            if not isinstance(b, dict): continue
            t = b.get("type")
            if d["type"] == "assistant" and t == "text": k, s = "prose", b.get("text") or ""
            elif d["type"] == "assistant" and t == "tool_use": k, s = "code", "\n".join(strings(b.get("input")))
            elif t == "text": k, s = "context", b.get("text") or ""
            elif t == "tool_result":
                r = b.get("content"); k = "context"
                s = r if isinstance(r, str) else "\n".join(x.get("text", "") for x in r or [] if isinstance(x, dict) and x.get("type") == "text")
            else: continue
            if not s.strip(): continue
            h = hashlib.md5((d["timestamp"] + k + s[:2000]).encode()).digest()   # a resumed session repeats its lines
            if h in seen: continue
            seen.add(h); ev.append((d["timestamp"], f, KIND[k], s[:CAP]))
ev.sort(key=lambda e: e[0])
sess = {}; toks, rows, pos = [], [], 0
for i in range(0, len(ev), 2000):
    part = ev[i:i + 2000]
    for (ts, f, k, _), e in zip(part, tok.encode_batch([p[3] for p in part], add_special_tokens=False)):
        a = np.array(e.ids, dtype=np.uint32)
        day = (datetime.datetime.fromisoformat(ts.replace("Z", "+00:00")) + datetime.timedelta(hours=4)).toordinal()
        rows.append((day, sess.setdefault(f, len(sess)), k, pos, len(a))); toks.append(a); pos += len(a)
np.concatenate(toks).tofile(f"{out}/tokens.u32"); np.array(rows, dtype=np.int64).tofile(f"{out}/events.i64")
r = np.array(rows); print("events", len(r), "sessions", len(sess), "tokens", pos, "days", r[:, 0].max() - r[:, 0].min() + 1)
for n, k in KIND.items(): print(" ", n, int(r[r[:, 2] == k][:, 4].sum()))
