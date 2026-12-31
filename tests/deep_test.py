"""deep_test.py TOKENS: facts hidden at six depths of a text of so many tokens, asked for through the server one after another. Are they found, how long does reading take, what does the server hold?
The text is real code; the facts are made up for each run, so nothing can be known beforehand."""
import glob, json, os, random, re, subprocess, sys, time, urllib.request; sys.path.insert(0, __file__.rsplit("/", 2)[0])
from transformers import AutoTokenizer
n = int(sys.argv[1]); port = int(os.environ.get("PORT", 8765)); tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/.cache/carry-on/qwen4-35b-a3b-4bit-half/model")); r = random.Random(n)
src = "\n".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob(__file__.rsplit("/", 2)[0] + "/.venv/lib/python3*/site-packages/mlx_vlm/models/*/language.py"))); ids = tok.encode(src[:n * 6])[:n - 400]; assert len(ids) == n - 400
things = ["the blue door", "the old lighthouse", "the night train", "the glass garden", "the paper boat", "the copper bell"]; codes = [str(r.randint(10000, 99999)) for _ in things]; depth = [.02, .2, .4, .6, .8, .97]; out, at = [], 0
for x, c, d in zip(things, codes, depth): b = int(d * len(ids)); out += ids[at:b] + tok.encode(f"\n# Note: the number of {x} is {c}.\n"); at = b
ms = [{"role": "user", "content": tok.decode(out + ids[at:]) + "\n\nSomewhere in this code there are notes about numbers. I will ask for them one by one. Answer with the number only. What is the number of " + things[0] + "?"}]; ok = 0
pid = subprocess.run(["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"], capture_output=True, text=True).stdout.split()[0]; swap = lambda: subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.split()[5]
for i, (x, c) in enumerate(zip(things, codes)):
    if i: ms.append({"role": "user", "content": f"And of {x}?"})
    q = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(dict(messages=ms, reasoning_effort="none", temperature=0, max_tokens=30)).encode(), {"Content-Type": "application/json"}); a = json.load(urllib.request.urlopen(q, timeout=1500)); t = a["timings"]; m = a["choices"][0]["message"]["content"]; ms.append({"role": "assistant", "content": m}); ok += c in m
    held = re.findall(r"(?:Footprint|phys_footprint_peak): ([\d.]+ [GM]B)", subprocess.run(["footprint", pid], capture_output=True, text=True).stdout)
    print(f"{depth[i]:4.0%} deep: {m!r} {'right' if c in m else 'WRONG, ' + c} | talk {t['prompt']}, read {t['prompt'] - t['known']} in {t['read_s']} s = {(t['prompt'] - t['known']) / max(.01, t['read_s']):.0f} tok/s | holds {held[0]}, at most {held[-1]} | swap {swap()}", flush=True)
print(f"{ok} of {len(things)} found in {n} tokens"); sys.exit(ok < len(things))
