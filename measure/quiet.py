"""quiet.py [SECONDS]: wait, at most so long, until other programs leave the Mac alone (under 1.5 cores three times in a row). Exit 1: still busy."""
import subprocess, sys, time
def others(): return sum(float(l.split()[0]) for l in subprocess.run(["ps", "-Aro", "%cpu,command"], capture_output=True, text=True).stdout.splitlines()[1:] if "dream-engine" not in l and "llama-server" not in l and "ps -Aro" not in l and ".venv/bin/python" not in l)
if __name__ == "__main__":
    end = time.time() + float(sys.argv[1] if len(sys.argv) > 1 else 60); calm = 0
    while calm < 3 and time.time() < end: calm = calm + 1 if others() < 150 else 0; time.sleep(1)
    print("quiet" if calm >= 3 else f"! still busy, others take {others():.0f}% of a core", flush=True); sys.exit(calm < 3)
