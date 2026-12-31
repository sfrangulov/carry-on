"""rest.py DARE: what a pass spends outside the GPU, by step of the writing loop."""
import sys,os,time; sys.path.insert(0,'.'); import numpy as np, carry; from transformers import AutoTokenizer; from tasks import TASKS; from talk import copied
e=carry.Engine(gb=6); e.home=0; e.dare=int(sys.argv[1]); tok=AutoTokenizer.from_pretrained(e.model_path); stop=set()
ids=tok.encode(tok.apply_chat_template([{"role":"user","content":TASKS["code"]}],tokenize=False,add_generation_prompt=True,enable_thinking=False),add_special_tokens=False); st=e.fresh(); e.read(ids[:-4],st); tail=e.tail
T={}
def wrap(o,n,label=None):
    f=getattr(o,n)
    def g(*a,**k):
        t=time.perf_counter(); r=f(*a,**k); T[label or n]=T.get(label or n,0)+time.perf_counter()-t; return r
    setattr(o,n,g)
list(e.write(ids[-4:],copied(st),len(ids)-4,8,stop,ids[:-4])); c=e.core
class L:
    def __init__(s,l): s.l=l
    def __getattr__(s,n): return getattr(s.l,n)
l=L(c.l); 
for n in ("core_step","core_guess"):
    f=getattr(c.l,n)
    def g(*a,f=f,n=n): t=time.perf_counter(); r=f(*a); T[n]=T.get(n,0)+time.perf_counter()-t; return r
    setattr(l,n,g)
c.l=l; wrap(c,"step","step in all"); wrap(c,"guess","guess in all"); wrap(carry,"pick"); wrap(carry,"real"); wrap(carry.Echo,"say","echo say"); wrap(carry.Echo,"add","echo add")
e.tail=tail; g=e.write(ids[-4:],copied(st),len(ids)-4,200,stop,ids[:-4]); next(g); c.stat[:]=0; T.clear(); t=time.time(); n=len(list(g)); w=time.time()-t; q=dict(zip(c.STAT,c.stat)); p=e.passes
print(f"{n/w:.1f} tok/s, pass {1000*w/p:.2f} ms: gpu {q['gpu_ms']/p:.2f} run {q['run_ms']/p:.2f} encode {q['encode_ms']/p:.2f} head gpu {q['head_ms']/p:.2f} |"," | ".join(f"{k} {1000*v/p:.2f}" for k,v in T.items()))
