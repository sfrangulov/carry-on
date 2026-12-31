"""while_idle.py FROM TO LOG < COMMANDS: long measurements at night that give way to whoever works. Each line of COMMANDS is `name | command`.
Between the hours FROM and TO (local, 1 and 8) they run one after another, only while the server on port 8765 holds no model. When somebody asks it something the measurement is stopped, waits and goes on where it was: every command has to be one that can be started again."""
import datetime, json, os, shlex, signal, subprocess, sys, time, urllib.request
HEALTH, STEP = os.environ.get("HEALTH", "http://127.0.0.1:8765/health"), float(os.environ.get("STEP", 10)); START, END, LOG = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
def say(*x): open(LOG, "a").write(f"{datetime.datetime.now():%d %H:%M} {' '.join(map(str, x))}\n")
def in_use():
    try: return bool(json.load(urllib.request.urlopen(HEALTH, timeout=3))["loaded"])
    except (OSError, ValueError, KeyError): return False
def night(): n = datetime.datetime.now(); h = n.hour + n.minute / 60; return START <= h < END if START < END else h >= START or h < END
def one(name, cmd):
    tries = 0
    while tries < 3:
        while in_use() or not night(): time.sleep(STEP)
        t = time.time(); out = open(LOG + ".out", "w+"); p = subprocess.Popen(shlex.split(cmd), stdout=out, stderr=subprocess.STDOUT, start_new_session=True, env={**os.environ, **dict(x.split("=", 1) for x in os.environ.get("WITH", "").split())}); gave_way = False
        while p.poll() is None:
            time.sleep(min(STEP, 2))
            if in_use() or not night(): gave_way = True; os.killpg(p.pid, signal.SIGTERM); p.wait()
        out.seek(0); last = [l for l in out.read().split("\n") if l.strip() and not l.startswith("[tr")]
        if gave_way and p.returncode: say(name, f"gave way after {time.time() - t:.0f} s"); continue
        tries += 1
        for l in last[-3:]: say(" ", l[:400])
        say(name, f"exit {p.returncode}, {time.time() - t:.0f} s")
        if p.returncode == 0: return True
    return False
if __name__ == "__main__":
    say("waiting for", f"{START:g} to {END:g} o'clock,", subprocess.run(["git", "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip())
    ok = [one(*[x.strip() for x in l.split("|", 1)]) for l in sys.stdin if l.strip() and not l.startswith("#")]; say(f"finished: {sum(ok)} of {len(ok)} done")
