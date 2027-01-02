"""leave_test.py: a server of its own is told to end, once while idle and once in the middle of reading; the next one must know the talk. It uses port 8767 and a folder of its own for states."""
import json, os, shutil, signal, subprocess, sys, tempfile, threading, time, urllib.request
root = __file__.rsplit("/", 2)[0]; env = {**os.environ, "STATES": (d := tempfile.mkdtemp())}; text = open(f"{root}/README.md").read(); more = open(f"{root}/carry.py").read(); bad = 0
def start():
    p = subprocess.Popen([f"{root}/carry-on", "serve", "--port", "8767", "--gb", "2"], cwd=root, env=env, stdout=subprocess.PIPE, text=True); p.stdout.readline(); return p
def ask(ms): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8767/v1/chat/completions", json.dumps(dict(messages=ms, reasoning_effort="none", temperature=0, max_tokens=30)).encode(), {"Content-Type": "application/json"}), timeout=300))
def end(p): t = time.time(); p.send_signal(signal.SIGTERM); p.wait(30); return time.time() - t
p = start(); ms = [{"role": "user", "content": text[:9000] + "\nWhat is this? One sentence."}]; a = ask(ms); ms += [a["choices"][0]["message"], {"role": "user", "content": text[9000:17000] + "\nAnd this?"}]; b = ask(ms); s = end(p); print(f"ended in {s:.1f} s, code {p.returncode}, files {len(os.listdir(d))}")
p = start(); ms += [b["choices"][0]["message"], {"role": "user", "content": "Shorter still."}]; c = ask(ms)["timings"]; print(f"after the restart: {c['prompt']} tokens, knew {c['known']} of the {b['timings']['prompt']} read before, started after {c['first_s']} s"); bad |= c["known"] < b["timings"]["prompt"] - 1500   # Talk.LONG: a state that is longer than the one on the disk by less is not worth a new file
long = [{"role": "user", "content": more}]; w = threading.Thread(target=lambda: [None for _ in [0] if not quiet(long)], daemon=True)
def quiet(ms):
    try: ask(ms)
    except Exception: pass
w.start(); time.sleep(6); s = end(p); print(f"ended in the middle of reading in {s:.1f} s, code {p.returncode}"); bad |= s > 8 or p.returncode != 0
shutil.rmtree(d); print("BROKEN" if bad else "all right"); sys.exit(bool(bad))
