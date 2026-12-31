"""ifeval_pair.py: results/ifeval-exact.jsonl against ifeval-quick.jsonl question by question (sign test), the first hundred and the second apart. Run like ifeval_judge.py."""
import json, os, sys
from math import comb
B=os.path.expanduser("~/.cache/carry-on/bench"); sys.path.insert(0,B)
from instruction_following_eval import evaluation_lib as lib
inp=lib.read_prompt_list(f"{B}/ifeval.jsonl"); R={}; K={}
for w in ("exact","quick"):
    said={r["prompt"]:r["text"] for r in map(json.loads,open(f"results/ifeval-{w}.jsonl"))}
    for i in inp:
        if i.prompt in said:
            r=lib.test_instruction_following_strict(i,said); R[w,i.key]=r.follow_all_instructions; K[i.key]=r.instruction_id_list
order=[i.key for i in inp]
for name,ks in (("first 100",order[:100]),("fresh 100",order[100:200]),("all 200",order[:200])):
    b=sum(R["exact",k] and not R["quick",k] for k in ks); c=sum(R["quick",k] and not R["exact",k] for k in ks); n=b+c
    print(name,"exact",sum(R["exact",k] for k in ks),"quick",sum(R["quick",k] for k in ks),"| only exact",b,"only quick",c,"| p",round(min(1,2*sum(comb(n,j) for j in range(min(b,c)+1))/2**n),3))
