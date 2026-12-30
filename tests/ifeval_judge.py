"""Judges results/ifeval-*.jsonl with Google's own code (strict: the answer as it is)."""
import glob, json, os, sys
B = os.path.expanduser("~/.cache/dream-engine/bench"); sys.path.insert(0, B)
import nltk; nltk.download("punkt", quiet=True); nltk.download("punkt_tab", quiet=True)
from instruction_following_eval import evaluation_lib as lib
inp = lib.read_prompt_list(f"{B}/ifeval.jsonl")
for f in sorted(glob.glob("results/ifeval-*.jsonl")):
    rows = [json.loads(l) for l in open(f)]; said = {r["prompt"]: r["text"] for r in rows}; res = [lib.test_instruction_following_strict(i, said) for i in inp if i.prompt in said]; one = [x for r in res for x in r.follow_instruction_list]
    print(f"{f}: {len(res)} questions, did all it was told in {sum(r.follow_all_instructions for r in res)}, single demands met {sum(one)} of {len(one)}")
