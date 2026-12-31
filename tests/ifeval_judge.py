"""Judges results/ifeval-*.jsonl with Google's own code (strict: the answer as it is) and compares each with ifeval-exact.jsonl on the same prompts: won, lost, exact McNemar test.
The judge guesses at random in places (the language of an answer in capitals or small letters): both sources are seeded. Another seed moves a count by one or two."""
import glob, json, math, os, random, sys
B = os.path.expanduser("~/.cache/carry-on/bench"); sys.path.insert(0, B)
import langdetect, nltk; nltk.download("punkt", quiet=True); nltk.download("punkt_tab", quiet=True)
from instruction_following_eval import evaluation_lib as lib
inp = lib.read_prompt_list(f"{B}/ifeval.jsonl"); did = {}
def wilson(k, n, z=1.959964): p, d = k / n, 1 + z * z / n; c, h = (p + z * z / 2 / n) / d, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d; return f"{100 * p:.1f}% ({100 * (c - h):.1f} to {100 * (c + h):.1f})"
def mcnemar(w, l): return min(1, 2 * sum(math.comb(w + l, i) for i in range(min(w, l) + 1)) / 2 ** (w + l))
for f in sorted(glob.glob("results/ifeval-*.jsonl")):
    random.seed(1); langdetect.DetectorFactory.seed = 1; said = {r["prompt"]: r["text"] for r in map(json.loads, open(f))}; res = {i.key: lib.test_instruction_following_strict(i, said) for i in inp if i.prompt in said}
    one = [x for r in res.values() for x in r.follow_instruction_list]; did[f] = {k: r.follow_all_instructions for k, r in res.items()}; k = sum(did[f].values()); print(f"{f}: {len(res)} questions, did all it was told in {k}, {wilson(k, len(res))}, single demands met {sum(one)} of {len(one)}")
base = did["results/ifeval-exact.jsonl"]
for f, d in did.items():
    if d is not base: both = [k for k in d if k in base]; w, l = sum(d[k] and not base[k] for k in both), sum(base[k] and not d[k] for k in both); print(f"{f} against exact on {len(both)}: won {w}, lost {l}, p = {mcnemar(w, l):.2f}")
