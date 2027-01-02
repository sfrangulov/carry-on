"""own.py OUT: traces of texts that the model wrote itself (the answers in results/ with the pack gsq), as talks in its own format: nothing of them was learned from. 4,096 tokens a piece, 5 of each kind at most."""
import sys, json, os; sys.path[:0] = [__file__.rsplit("/", 3)[0], __file__.rsplit("/", 2)[0] + "/oracle"]
import runpy, collections
R = __file__.rsplit("/", 3)[0] + "/results/"; L = lambda f: [json.loads(l) for l in open(R + f)]; talk = lambda q, a: [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
def chats():
    res = {"ownru": [talk("Ответь подробно.", x["text"]) for x in L("slips.jsonl") + L("slips-new.jsonl") if "gsq" in x["way"] or x["way"] in ("before", "after")], "ownen": [talk(x["prompt"], x["text"]) for x in L("ifeval-exact-gsq.jsonl")], "owncode": [talk("Write the function.", x["text"]) for x in L("humaneval-gsq.jsonl")], "ownmath": [talk("Реши задачу.", x["text"]) for x in L("mgsm_ru-exact-gsq.jsonl")]}
    print({k: len(v) for k, v in res.items()}); return res
src = open(__file__.rsplit("/", 2)[0] + "/oracle/collect2.py").read(); a = "    its[k] = it()\n"; assert a in src
sys.argv = [sys.argv[0], sys.argv[1], str(20 * 4096), "hidden"]; head, body = src.split('if __name__ == "__main__":\n'); g = {"__name__": "__main__", "__file__": __file__.rsplit("/", 2)[0] + "/oracle/collect2.py"}
exec(compile(head, "collect2", "exec"), g); g["chats"] = chats; exec(compile('if __name__ == "__main__":\n' + body, "collect2", "exec"), g)
