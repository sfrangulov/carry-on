"""waits.py GB: where the time of a pass goes: GPU, SSD, head, encoding, rest."""
import sys,os,time; sys.path.insert(0,'.'); import numpy as np, carry; from transformers import AutoTokenizer; from tasks import TASKS; from talk import copied
e=carry.Engine(gb=float(sys.argv[1])); e.home=0; tok=AutoTokenizer.from_pretrained(e.model_path); stop={tok.convert_tokens_to_ids("<|im_end|>")}
for rnd in range(2):
  for name in ("ru","code"):
    ids=tok.encode(tok.apply_chat_template([{"role":"user","content":TASKS[name]}],tokenize=False,add_generation_prompt=True,enable_thinking=False),add_special_tokens=False); st=e.fresh(); e.read(ids[:-4],st); tail=e.tail
    for dare in (1,2):
      e.dare=dare; e.tail=tail; g=e.write(ids[-4:],copied(st),len(ids)-4,160,stop,ids[:-4]); next(g); e.core.stat[:]=0; full=int((e.pool.owner>=0).sum()); t=time.time(); n=len(list(g)); w=time.time()-t; q=dict(zip(e.core.STAT,e.core.stat)); p=e.passes
      print(f"{name} dare {dare}: {n/w:.1f} tok/s, {n/p:.2f} a pass of {1000*w/p:.1f} ms: GPU {(q['gpu_ms']-q['wait_ms'])/p:.1f}, SSD {q['wait_ms']/p:.1f}, head {q['head_ms']/p:.1f}, encode {q['encode_ms']/p:.1f}, rest {(1000*w-q['gpu_ms']-q['head_ms']-q['encode_ms'])/p:.1f} | asked {q['asked']/p:.0f}, missed {q['missed']/p:.1f} (ahead {q['ahead']/p:.1f}), waits {q['waits']/p:.1f} of {q['wait_ms']/max(1,q['waits']):.2f} ms, {q['missed']/n:.1f} misses a token | slots filled {full} of {e.pool.n}",flush=True)
