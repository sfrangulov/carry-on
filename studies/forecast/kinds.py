"""kinds.py: which size of slot each layer of the pack gsq uses, for the replay."""
import sys, os, json, itertools, numpy as np; sys.path.insert(0, __file__.rsplit("/", 3)[0]); import carry, rows
size = np.array([2 * rows.PAGES[a] + rows.PAGES[b] for a, b in (tuple(k) for k in json.load(open(carry.HOME + "/index.json"))["experts"])]); sizes = sorted(set(size.tolist()))
room = min((g for n in range(1, 4) for g in itertools.combinations(sizes, n) if g[-1] == sizes[-1]), key=lambda g: sum(min(r for r in g if r >= z) - z for z in size))   # as carry.Pages
kind = np.array([int(np.flatnonzero(np.array(room) >= z)[0]) for z in size], np.uint8); np.savez(os.path.expanduser(os.environ.get("TRACES", "~/.cache/carry-on/lab/forecast")) + "/kinds.npz", kind=kind, size=size); print(np.bincount(kind), "layers of each size")
