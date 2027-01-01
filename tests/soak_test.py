"""soak_test.py MINUTES [GB]: a server of its own works without a break: new texts of some thousand tokens, short questions, a talk that goes on, a client that leaves. Does its memory stay where it is, does the pace, does every answer come? Port 8769, nothing is saved. ROOT=FOLDER: another copy of the engine."""
import json, os, random, re, signal, subprocess, sys, time, urllib.request, glob
here = os.environ.get("ROOT", __file__.rsplit("/", 2)[0]); long, gb = float(sys.argv[1]) * 60, sys.argv[2] if len(sys.argv) > 2 else "4"; U = "http://127.0.0.1:8769"
V = subprocess.Popen([sys.executable, f"{here}/serve.py", "serve", "--port", "8769", "--gb", gb, "--no-save"], cwd=here, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); src = "\n".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob(f"{__file__.rsplit('/', 2)[0]}/.venv/lib/python3.13/site-packages/mlx_vlm/models/*/language.py"))); rng = random.Random(1)
def held(): t = subprocess.run(["footprint", "-p", str(V.pid), "-f", "bytes"], capture_output=True, text=True).stdout; return float(re.search(r"Footprint: (\d+)", t)[1]) / 1e6
def ask(ms, n=60, leave=False):
    r = urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps(dict(messages=ms, max_tokens=n, reasoning_effort="none", temperature=0, stream=leave)).encode(), {"Content-Type": "application/json"}), timeout=300)
    if leave: r.read(600); r.close(); return None
    return json.load(r)
say = lambda t: [{"role": "user", "content": t}]; bad = 0; rows = []; t0 = time.time()
try:
    for _ in range(120):
        try: urllib.request.urlopen(U + "/v1/models", timeout=2); break
        except OSError: time.sleep(.5)
    while time.time() - t0 < long or len(rows) < 3:
        a = rng.randrange(len(src) - 20000); t = time.time(); wrote = 0
        try:
            talk = say(src[a:a + rng.randrange(6000, 16000)] + "\n\nWhat does this code do? Two sentences."); r = ask(talk); talk += [r["choices"][0]["message"], {"role": "user", "content": "Name its longest function."}]; q = ask(talk, 30); ask(say("Расскажи длинную сказку про кота."), 400, True)
            z = ask(say("Столица Франции? Одно слово."), 8); wrote = r["usage"]["completion_tokens"] + q["usage"]["completion_tokens"]; ok = "Париж" in z["choices"][0]["message"]["content"] and wrote > 5
        except Exception as e: ok = False; print("  !", repr(e)[:200], flush=True)
        bad += not ok; rows.append((time.time() - t, held()))
        if len(rows) in (1, 2, 3) or len(rows) % 10 == 0: print(f"{time.time() - t0:6.0f} s, round {len(rows):3}: {rows[-1][0]:5.1f} s, holds {rows[-1][1]:.0f} MB", flush=True)
finally: V.send_signal(signal.SIGTERM); V.wait(30)
half = rows[2:] if len(rows) > 5 else rows; k = max(1, len(half) // 3); a, b = (sorted(x[1] for x in h)[len(h) // 2] for h in (half[:k], half[-k:])); c, d = (sorted(x[0] for x in h)[len(h) // 2] for h in (half[:k], half[-k:]))
print(f"{len(rows)} rounds in {(time.time() - t0) / 60:.1f} min, wrong or lost {bad} | memory, first third {a:.0f} MB, last third {b:.0f} MB, at most {max(x[1] for x in rows):.0f} | a round {c:.1f} s, then {d:.1f} s"); sys.exit(bool(bad) or b - a > 300)
