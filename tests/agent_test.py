"""agent_test.py [LETTERS] [TURNS]: a real agent task through the server. The model looks round a small project, finds two bugs, adds a feature and runs the tests itself; hidden tests judge the result.
URL=http://127.0.0.1:8799 sends it to another server, llama.cpp for one.
LETTERS: how much of a public handbook goes before the task, as the long instructions of real agents do."""
import json, os, shutil, subprocess, sys, tempfile, time, urllib.request
pad, turns = int(sys.argv[1]) if len(sys.argv) > 1 else 16000, int(sys.argv[2]) if len(sys.argv) > 2 else 30; home = os.path.realpath(tempfile.mkdtemp(prefix="agent-"))
FILES = {"shop/__init__.py": "", "shop/stock.py": '''class Stock:
    def __init__(self):
        self.items = {}

    def add(self, name, count):
        if count <= 0:
            raise ValueError("count must be positive")
        self.items[name] = count

    def take(self, name, count):
        have = self.items.get(name, 0)
        if count > have:
            raise ValueError(f"only {have} of {name}")
        self.items[name] = have - count
''', "shop/prices.py": '''from decimal import Decimal, ROUND_HALF_UP


def with_tax(price, rate):
    """Price with tax, rounded to cents."""
    return (Decimal(price) * (1 + Decimal(rate) / 10)).quantize(Decimal("0.01"), ROUND_HALF_UP)
''', "shop/order.py": '''from .prices import with_tax


class Order:
    def __init__(self, stock, rate="5"):
        self.stock = stock
        self.rate = rate
        self.lines = []

    def add(self, name, count, price):
        self.stock.take(name, count)
        self.lines.append((name, count, price))

    def total(self):
        return sum(with_tax(price, self.rate) * count for _, count, price in self.lines)
''', "tests/__init__.py": "", "tests/test_shop.py": '''import unittest
from decimal import Decimal
from shop.order import Order
from shop.prices import with_tax
from shop.stock import Stock


class ShopTest(unittest.TestCase):
    def test_tax(self):
        self.assertEqual(with_tax("100", "5"), Decimal("105.00"))

    def test_add_twice(self):
        s = Stock(); s.add("pen", 3); s.add("pen", 4)
        self.assertEqual(s.items["pen"], 7)

    def test_total(self):
        s = Stock(); s.add("pen", 10); o = Order(s); o.add("pen", 2, "10")
        self.assertEqual(o.total(), Decimal("21.00"))
'''}
HIDDEN = '''import unittest
from decimal import Decimal
from shop.order import Order
from shop.stock import Stock
class Hidden(unittest.TestCase):
    def test_cancel(self):
        s = Stock(); s.add("pen", 5); s.add("ink", 2); o = Order(s, "20"); o.add("pen", 3, "10"); o.add("ink", 1, "1.50"); o.cancel("pen")
        self.assertEqual(s.items, {"pen": 5, "ink": 1}); self.assertEqual(o.total(), Decimal("1.80"))
    def test_unknown(self):
        with self.assertRaises(KeyError): Order(Stock()).cancel("pen")
'''
for p, t in FILES.items(): os.makedirs(os.path.dirname(f"{home}/{p}"), exist_ok=True); open(f"{home}/{p}", "w").write(t)
def path(p):
    q = os.path.realpath(os.path.join(home, p))
    if not q.startswith(home + "/") and q != home: raise ValueError("outside the project")
    return q
def list_files(): return "\n".join(sorted(os.path.relpath(os.path.join(d, f), home) for d, _, fs in os.walk(home) for f in fs if "__pycache__" not in d))
def read_file(path_): return open(path(path_)).read() or "(empty)"
def edit_file(path_, old, new):
    t = open(path(path_)).read(); n = t.count(old)
    if n != 1: return f"error: old text found {n} times, must be once"
    open(path(path_), "w").write(t.replace(old, new)); return "ok"
def run_tests(): r = subprocess.run(["sandbox-exec", "-p", '(version 1)(allow default)(deny network*)(deny file-write* (subpath "/Users"))', "python3", "-m", "unittest", "discover", "-s", "tests", "-t", "."], cwd=home, capture_output=True, text=True, timeout=30, env={"PATH": os.environ["PATH"], "PYTHONDONTWRITEBYTECODE": "1"}); return (r.stdout + r.stderr)[-3000:]
DO = {"list_files": lambda a: list_files(), "read_file": lambda a: read_file(a["path"]), "edit_file": lambda a: edit_file(a["path"], a["old"], a["new"]), "run_tests": lambda a: run_tests()}
tool = lambda n, d, **p: {"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": {k: {"type": "string", "description": v} for k, v in p.items()}, "required": list(p)}}}
TOOLS = [tool("list_files", "List all files of the project"), tool("read_file", "Read a file", path="path in the project"), tool("edit_file", "Replace a piece of text that occurs exactly once in a file", path="path in the project", old="exact text to replace", new="new text"), tool("run_tests", "Run all tests of the project")]
book = open(os.path.expanduser("~/projects/claude-code-handbook-ru/README.md"), encoding="utf-8").read()[:pad]
ms = [{"role": "system", "content": "You are a careful coding agent. Work with the tools until the task is done, then answer in two sentences.\n\nReference, not part of the task:\n" + book}, {"role": "user", "content": "The tests of this project fail. Find the causes in shop/ and fix them there, do not touch the tests. Then add a method Order.cancel(name): it removes all lines of that item from the order and puts their count back into the stock; KeyError if the order has no such item. Run the tests at the end."}]
t0 = time.time(); wrote = read = 0; rs = ws = 0.0; bad = 0
for i in range(turns):
    r = json.load(urllib.request.urlopen(urllib.request.Request(os.environ.get("URL", "http://127.0.0.1:8765") + "/v1/chat/completions", json.dumps(dict(messages=ms, tools=TOOLS, max_tokens=4000, seed=7)).encode(), {"Content-Type": "application/json"}), timeout=1500)); m = r["choices"][0]["message"]; x = r["timings"]
    if "prompt_ms" in x: x = dict(prompt=x["cache_n"] + x["prompt_n"], known=x["cache_n"], written=x["predicted_n"], per_s=round(x["predicted_per_second"], 1), first_s=round(x["prompt_ms"] / 1000, 1))   # llama.cpp
    new = x["prompt"] - x["known"]; wrote += x["written"]; read += new; rs += x["first_s"]; ws += x["written"] / x["per_s"] if x["per_s"] else 0; ms.append(m); calls = m.get("tool_calls") or []
    print(f"{i + 1:2} | {x['prompt']:6} tokens, new {new:5}, first word after {x['first_s']:4.1f} s, wrote {x['written']:4} at {x['per_s']} tok/s | " + (", ".join(f"{c['function']['name']}({c['function']['arguments'][:60]})" for c in calls) or (m["content"] or "")[:200].replace("\n", " ")), flush=True)
    if not calls: break
    for c in calls:
        try: out = DO[c["function"]["name"]](json.loads(c["function"]["arguments"]))
        except Exception as e: out = f"error: {type(e).__name__}: {e}"; bad += 1
        ms.append({"role": "tool", "tool_call_id": c["id"], "content": out})
open(f"{home}/tests/test_hidden.py", "w").write(HIDDEN); last = run_tests().strip().splitlines()[-1]; print(f"done in {time.time() - t0:.0f} s, {i + 1} turns: waiting for first words {rs:.0f} s for {read} new tokens, writing {ws:.0f} s for {wrote} tokens = {wrote / max(ws, .1):.1f} tok/s, bad calls {bad} | own and hidden tests: {last} | tests untouched: {open(f'{home}/tests/test_shop.py').read() == FILES['tests/test_shop.py']}"); shutil.rmtree(home)
