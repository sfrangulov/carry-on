"""cjk_test.py SESSION: Chinese characters in Russian answers: does the engine bring them in or the model? The answers of a pi session that hold some are read again by the core and by MLX (other code, same weights);
at each token: how probable is a token with Chinese, Japanese or Korean letters after the usual top_k 20 and top_p 0.95 at temperature 1? And how far is it above the best other token?"""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import json, re, time, numpy as np, carry, core
from transformers import AutoTokenizer
CJK = re.compile(r"[\u3000-\u30ff\u3400-\u9fff\uac00-\ud7af]"); e = carry.Engine(gb=4.0); tok = AutoTokenizer.from_pretrained(e.model_path); e.V.exact = True
# GPT-2's way of writing bytes as letters
bs = [*range(33, 127), *range(161, 173), *range(174, 256)]; b2u = {chr(b): b for b in bs}; b2u |= {chr(256 + k): b for k, b in enumerate(x for x in range(256) if x not in bs)}
V = 248320; far = np.zeros(V, bool)
for t, i in tok.get_vocab().items():
    if i < V: b = bytes(b2u.get(c, 0) for c in t); far[i] = any(0xE3 <= x <= 0xED for x in b) or b"\xef\xbc" in b or b"\xef\xbd" in b
print("tokens with such letters:", int(far.sum()), "of", V, flush=True)
parts, todo = [], []
for l in open(sys.argv[1]):
    m = json.loads(l).get("message") or {}; c = m.get("content")
    if m.get("role") not in ("user", "assistant", "toolResult"): continue
    c = c if isinstance(c, list) else [{"type": "text", "text": c}]; text = "".join(x.get("text", "") for x in c if x["type"] == "text"); role = {"toolResult": "tool"}.get(m["role"], m["role"]); think = "".join(x.get("thinking", "") for x in c if x["type"] == "thinking")
    if role == "assistant" and CJK.search(text): todo.append(("".join(parts)[-9000:] + f"<|im_start|>assistant\n<think>\n{think}\n</think>\n\n", text))
    parts.append(f"<|im_start|>{role}\n{'<think>' + chr(10) + think + chr(10) + '</think>' + chr(10) * 2 if think else ''}{text or json.dumps([x.get('arguments') for x in c if x['type'] == 'toolCall'], ensure_ascii=False)}<|im_end|>\n")
def odds(z):   # chance of a far token as drawn, and its lead over the best other one
    k = np.argpartition(-z, 19)[:20]; k = k[np.argsort(-z[k])]; p = np.exp((z[k] - z[k[0]]).astype(np.float64)); p /= p.sum(); n = max(1, int((np.cumsum(p) - p < .95).sum())); p = p[:n] / p[:n].sum(); return p[far[k[:n]]].sum(), z[far].max() - z[~far].max()
c = core.Core(e); al = []
for before, text in todo:
    a, x = tok.encode(before, add_special_tokens=False), tok.encode(text, add_special_tokens=False); a, first = a[:-1], a[-1:]; x = first + x; st = e.fresh(); t = time.time(); e.read(a, st); c.begin(st, len(a)); C, M = [], []
    for i in range(0, len(x) - 1, 8): y = x[i:i + 8]; C += list(core.real(c.step(y)).copy()); M += list(np.array(e.logits(e.step(y, st))))
    rc, rm = np.array([odds(z) for z in C]), np.array([odds(z) for z in M]); al.append((len(x) - 1, rc[:len(x) - 1, 0].sum(), rm[:len(x) - 1, 0].sum()))
    print(f"answer of {len(x) - 1} tokens after {len(a)}: expected far tokens, core {al[-1][1]:.2f}, MLX {al[-1][2]:.2f} ({time.time() - t:.0f} s)", flush=True)
    for i in range(len(x) - 1):
        if far[x[i + 1]] and not far[x[i]]: print("   ", repr(tok.decode(x[max(0, i - 5):i + 2])), f"| chance: core {rc[i, 0]:.2f}, MLX {rm[i, 0]:.2f} | lead over others: core {rc[i, 1]:+.1f}, MLX {rm[i, 1]:+.1f} | instead: {[tok.decode([int(k)]) for k in np.argsort(-np.where(far, -1e9, C[i]))[:3]]}", flush=True)
n, a, b = np.sum(al, 0); print(f"all: {n:.0f} tokens, expected far tokens: core {a:.2f}, MLX {b:.2f}, that is {1000 * a / n:.1f} and {1000 * b / n:.1f} of 1,000")
