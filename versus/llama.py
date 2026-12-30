"""llama.py TOKENS LABEL TASK[,TASK] [llama-server options...]: llama.cpp on the same questions, its speed, memory and power."""
import glob, json, os, signal, subprocess, sys, time, urllib.request; signal.signal(signal.SIGALRM, lambda *_: sys.exit('out of time')); signal.alarm(int(os.environ.get('LIMIT', 85))); sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
from tasks import TASKS; from power import Power
M = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/*-00001-of-*.gguf"))[0]; N = int(sys.argv[1]); url = "http://127.0.0.1:8799"
log = open(os.path.join(os.environ.get("TMPDIR", "/tmp"), "llama-versus.log"), "w"); t = time.time(); s = subprocess.Popen(["llama-server", "-m", M, "--port", "8799", "-c", "9216", "-np", "1", "--no-warmup", *sys.argv[4:]], stdout=log, stderr=log)
def ask(path, body=None, limit=150): return json.load(urllib.request.urlopen(urllib.request.Request(url + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"}), timeout=limit))
try:
    while True:
        try: ask("/health"); break
        except Exception:
            if s.poll() is not None or time.time() - t > 100: print(sys.argv[2], "did not start:", open(log.name).read()[-700:]); sys.exit(1)
            time.sleep(.3)
    print(f"{sys.argv[2]}: ready in {time.time() - t:.0f} s", flush=True)
    for name in sys.argv[3].split(","):
        first = ask("/v1/chat/completions", dict(messages=[dict(role="user", content=TASKS[name])], max_tokens=8, temperature=0, chat_template_kwargs=dict(enable_thinking=False)))
        first = first["timings"]; print(f"    {name}: read {first['prompt_n']} tokens at {first['prompt_per_second']:.0f} a second", flush=True)
        with Power() as p: r = ask("/v1/chat/completions", dict(messages=[dict(role="user", content=TASKS[name])], max_tokens=N, temperature=0, chat_template_kwargs=dict(enable_thinking=False)))
        g = r["timings"]; used = os.popen(f"footprint -p {s.pid} 2>/dev/null | grep -m1 -o 'Footprint: [0-9.]* [GM]B'").read().strip(); rss = int(os.popen(f"ps -o rss= -p {s.pid}").read()) / 1e6
        print(f"  {name}: {g['predicted_per_second']:.1f} tok/s over {g['predicted_n']}, reading {first['prompt_n']} tokens at {first['prompt_per_second']:.0f} a second | {used}, with file pages {rss:.1f} GB | {p.line(g['predicted_per_second'])} | {r['choices'][0]['message']['content'][:80]!r}", flush=True)
finally: s.terminate(); s.wait(10)
