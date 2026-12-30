"""moe_offload.py GB TOKENS TASK...: mlx-vlm's own expert offload on the same model, bits, questions and memory for experts."""
import os, signal, sys, time; signal.alarm(int(os.environ.get('LIMIT', 170))); sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import mlx.core as mx; from tasks import TASKS; from power import Power
from mlx_vlm import load, stream_generate
D = os.path.expanduser("~/.cache/dream-engine/rivals/moe_offload_ple"); gb, N = float(sys.argv[1]), int(sys.argv[2]); t = time.time(); model, proc = load(D, expert_cache_gb=gb); print(f"loaded in {time.time() - t:.0f} s, holds {mx.get_active_memory() / 1e9:.1f} GB", flush=True); tok = getattr(proc, "tokenizer", proc)
for name in sys.argv[3:]:
    p = tok.apply_chat_template([{"role": "user", "content": TASKS[name]}], tokenize=False, add_generation_prompt=True, enable_thinking=False); stamps, text, t = [], "", time.time(); count = len(tok.encode(p, add_special_tokens=False))
    with Power() as w:
        for r in stream_generate(model, proc, p, max_tokens=N, temperature=0.0, prefill_step_size=256):
            stamps.append(time.time()); text += r.text
            if time.time() - t > 75: break
    n = len(stamps); used = os.popen(f"footprint -p {os.getpid()} 2>/dev/null | grep -m1 -o 'Footprint: [0-9.]* [GM]B'").read().strip(); print(f"{name}: first token {stamps[0] - t:.1f} s, reading {count} tokens at {count / (stamps[0] - t):.0f} a second, then {(n - 1) / (stamps[-1] - stamps[0]):.1f} tok/s over {n} tokens | peak MLX {mx.get_peak_memory() / 1e9:.1f} GB, {used} | {w.line((n - 1) / (stamps[-1] - stamps[0]))} | {text[:110]!r}", flush=True)
