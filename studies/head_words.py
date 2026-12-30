"""head_words.py [COUNT]: the words the look-ahead head may guess, core/head_words.npy: the most frequent tokens of open talks in Russian and English, calls of tools, library code and web pages' sources. Its product with all 248,320 words
took two thirds of its time; a word that is missing costs a guess, never the text. Shown at the end: how much of what the model has really written the list covers."""
import os, sys; sys.path[:0] = [__file__.rsplit("/", 2)[0], __file__.rsplit("/", 1)[0] + "/oracle"]
import glob, json, sysconfig, numpy as np, dream; argv, sys.argv = sys.argv, ["", "/private/tmp", "0", "none"]; import collect2; sys.argv = argv
from transformers import AutoTokenizer
N = int(sys.argv[1]) if len(sys.argv) > 1 else 49152; tok = AutoTokenizer.from_pretrained(json.load(open(f"{dream.HOME}/index.json"))["model"]); V = 248320
def count(texts): return np.bincount(np.concatenate([np.array(x, np.int64) for x in tok(texts, add_special_tokens=False)["input_ids"]]), minlength=V)
talks = collect2.chats(); w = np.zeros(V)
for k in ("ru", "en", "tools"): c = count([m["content"] for t in talks[k][:9000] for m in t if m["content"]]); w += c / c.sum(); print(k, f"{c.sum() / 1e6:.1f} million tokens, {np.count_nonzero(c)} kinds")
lib = sysconfig.get_paths()["stdlib"]; f = sorted(glob.glob(lib + "/**/*.py", recursive=True) + glob.glob(".venv/lib/python3*/site-packages/**/*.py", recursive=True) + glob.glob(os.path.expanduser("~/.cache/dream-engine/**/*.md"), recursive=True))[::3]; c = count([open(x, errors="ignore").read()[:30000] for x in f]); w += 2 * c / c.sum(); print("code", f"{c.sum() / 1e6:.1f} million tokens")
special = [i for i in tok.added_tokens_decoder if i < V]; w[special] += 1; w += 1e-9 / (1 + np.arange(V))   # never seen: an early token is a frequent one
real = count([json.loads(l).get("text") or "" for g in glob.glob("results/*.jsonl") for l in open(g)]); ru = count([l for l in open(sys.argv[2])] if len(sys.argv) > 2 else ["Небо днём голубое из-за рассеяния света в атмосфере."])
order = np.argsort(-w, kind="stable")
for n in (16384, 32768, 49152, 65536): print(f"{n} words: {100 * real[order[:n]].sum() / real.sum():.2f}% of the model's answers in results/, {100 * ru[order[:n]].sum() / ru.sum():.2f}% of the Russian text")
np.save("core/head_words.npy", np.sort(order[:N]).astype(np.uint32)); print("kept", N)
