"""A model that checks itself: it writes a function, runs it on the examples from the task's own text, sees what went wrong and tries again, with thoughts from the second try on. Everything stays on this Mac.
solve(ask, task) -> (code, story). ask(messages, think, seed) -> text."""
import ast, doctest, os, re, subprocess, sys, tempfile
BOX = '(version 1)(allow default)(deny network*)(deny file-write* (subpath "/Users"))'
def run(code, seconds=10):
    """Code of the model in a box: no network, no writing at home. Returns what it said when it failed, or None."""
    with tempfile.TemporaryDirectory(dir="/private/tmp") as d:
        f = os.path.join(os.path.realpath(d), "t.py"); open(f, "w").write(code)
        try: r = subprocess.run(["sandbox-exec", "-p", BOX, sys.executable, "-I", f], cwd=d, capture_output=True, text=True, timeout=seconds)
        except subprocess.TimeoutExpired: return f"no answer within {seconds} seconds"
        return None if r.returncode == 0 else (r.stderr or r.stdout or "failed")[-1200:]
def block(text): m = re.findall(r"```(?:python)?\n(.*?)(?:```|$)", text, re.S); return max(m, key=len) if m else text
def whole(task, code):   # the answer with the imports and helpers that stand before the function in the task
    name = re.findall(r"^def (\w+)", task, re.M)[-1]; body = block(code); return task.split(f"def {name}")[0] + "\n" + (body if f"def {name}" in body else task + body), name
def given(task):
    """Checks that the task itself gives as doctests: (expression, expected)."""
    try: ex = [(e.source.strip(), e.want.strip()) for e in doctest.DocTestParser().get_examples(task)]
    except ValueError: ex = []
    good = []
    for s, w in ex:
        try: ast.literal_eval(w); good.append((ast.unparse(ast.parse(s, mode="eval")), w))   # without the comments
        except (SyntaxError, ValueError): pass
    return good
def checks(ask, task, name):
    """The examples as lines of code. Where they are not doctests, the model copies them out of the text, without seeing any answer."""
    ex = given(task)
    if ex: return [f"assert _same({s}, {w}), {s + ' must be ' + w!r} + ', got ' + repr({s})" for s, w in ex]
    t = ask([{"role": "user", "content": f"Here is the text of a task.\n```python\n{task}```\nCopy out every example that the text itself gives, each as one line `assert {name}(...) == ...`. Only examples that stand in the text, invent none. If there are none, answer NONE."}], False, 0); lines = []
    for l in t.splitlines():
        l = l.strip().strip("`")
        if l.startswith("assert ") and name + "(" in l:
            try: a = ast.parse(l).body[0].test
            except SyntaxError: continue
            if isinstance(a, ast.Compare) and len(a.ops) == 1 and isinstance(a.ops[0], ast.Eq): s, w = ast.unparse(a.left), ast.unparse(a.comparators[0]); lines.append(f"assert _same({s}, {w}), {s + ' must be ' + w!r} + ', got ' + repr({s})")
    return lines
SAME = "def _same(a, b):\n    return abs(a - b) < 1e-6 if isinstance(a, float) or isinstance(b, float) else a == b\n"
def solve(ask, task, first=None, tries=3):
    """first: an answer that is already there. The story: a line for every try."""
    q = f"Complete this Python function. Answer with the whole function in one code block, no explanations.\n```python\n{task}```"; talk = [{"role": "user", "content": q}]; text = first or ask(talk, False, 0); name = whole(task, text)[1]; tests = checks(ask, task, name); story, best = [], None
    for k in range(tries):
        code = whole(task, text)[0]; said = run(code + "\n\n" + SAME + "\n".join(tests) + "\n"); story.append("ok" if said is None else said.strip().splitlines()[-1][:160]); best = best or code
        if said is None: return code, dict(tests=len(tests), tries=k + 1, story=story)
        talk = talk[:1] + [{"role": "assistant", "content": f"```python\n{block(text)}\n```"}, {"role": "user", "content": f"I ran it on the examples from the task and it failed:\n```\n{said}\n```\nRead the task again, find the mistake and answer with the whole corrected function in one code block. If an example in the task contradicts its text, follow the text."}]; 
        if k + 1 < tries: text = ask(talk, True, k + 1)
    return best, dict(tests=len(tests), tries=tries, story=story)
