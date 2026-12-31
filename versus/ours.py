"""ours.py GB TOKENS TASK[,TASK] [BLOCK] [PACE]: our engine on the same questions, its speed, memory and power."""
import os, signal, sys, time; signal.alarm(170); sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from tasks import TASKS; from power import Power; import carry
from transformers import AutoTokenizer
rule = float(os.environ.get("HOME_RULE", 0)); gb, N, block = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[4]) if len(sys.argv) > 4 else 8; pace = float(sys.argv[5]) if len(sys.argv) > 5 else 0; e = carry.Engine(gb=gb); tok = AutoTokenizer.from_pretrained(e.model_path); print(f"ours, {gb:g} GB for experts, block {block}, pace {pace or 'full'}, {'exact' if not rule else f'empty chairs up to {rule:g}'}:", flush=True)
for name in sys.argv[3].split(","):
    ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": TASKS[name]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
    def go(n):
        st = e.fresh(); t = time.time(); e.read(ids[:-4], st); out = []; stamps = []
        for x in e.write(ids[-4:], st, len(ids) - 4, n, (), ids[:-4], block, pace): out.append(x); stamps.append(time.time())
        return out, stamps, stamps[0] - t
    go(8)
    with Power() as p: out, stamps, first = go(N); 
    v = (len(out) - 1) / (stamps[-1] - stamps[0]); used = os.popen(f"footprint -p {os.getpid()} 2>/dev/null | grep -m1 -o 'Footprint: [0-9.]* [GM]B'").read().strip()
    print(f"  {name}: {v:.1f} tok/s over {len(out)}, first token {first:.1f} s, reading {len(ids)} tokens at {len(ids) / first:.0f} a second | {used} | {p.line(v)} | {tok.decode(out)[:80]!r}", flush=True)
