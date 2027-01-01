"""pi_test.py [LEVEL] [SECONDS]: the task of agent_test.py given to the pi coding agent (pi.dev) in Russian, through the running server. Needs the provider carry-on in ~/.pi/agent/models.json.
Hidden tests judge the result. LEVEL: off, low, high or xhigh, how much the model thinks. SECONDS: pi is stopped after them, 300 if not given. BOX=1 starts pi through `my pi --sandbox`. MODEL=provider/id: another model of pi than ours. WORK=logs: another task, a script that keeps the newest logs."""
import ast, json, os, shutil, subprocess, sys, tempfile, threading, time
level, most = sys.argv[1] if len(sys.argv) > 1 else "high", float(sys.argv[2]) if len(sys.argv) > 2 else 300; here = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); home = os.path.realpath(tempfile.mkdtemp(prefix="pi-")); given = {}
for n in ast.parse(open(f"{here}/tests/agent_test.py").read()).body:
    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("FILES", "HIDDEN"): given[n.targets[0].id] = ast.literal_eval(n.value)
for p, t in given["FILES"].items(): os.makedirs(os.path.dirname(f"{home}/{p}"), exist_ok=True); open(f"{home}/{p}", "w").write(t)
LOGS = '''import os
import sys


def rotate(folder, keep):
    """Delete old .log files, keep the newest ones. Returns the names that were deleted."""
    names = sorted(os.listdir(folder))
    old = names[keep:]
    for name in old:
        os.remove(os.path.join(folder, name))
    return old


if __name__ == "__main__":
    gone = rotate(sys.argv[1], int(sys.argv[2]))
    print(f"kept {sys.argv[2]}, deleted {len(gone)}")
'''
TASK = "Тесты этого проекта падают. Найди причины в shop/ и исправь их там, сами тесты не трогай. Потом добавь метод Order.cancel(name): он убирает из заказа все строки с этим товаром и возвращает их количество на склад; если такого товара в заказе нет, бросает KeyError. В конце запусти тесты: python3 -m unittest discover -s tests -t . Ответь двумя фразами по-русски."
if os.environ.get("WORK") == "logs":
    shutil.rmtree(home); os.makedirs(f"{home}/logs"); os.makedirs(f"{home}/tests"); open(f"{home}/rotate.py", "w").write(LOGS); given["FILES"] = {"tests/test_shop.py": "import unittest\n"}; open(f"{home}/tests/test_shop.py", "w").write("import unittest\n"); open(f"{home}/tests/__init__.py", "w")
    for i, n in enumerate(("b.log", "a.log")): open(f"{home}/logs/{n}", "w").write(n); os.utime(f"{home}/logs/{n}", (1.7e9 + i, 1.7e9 + i))
    TASK = "Скрипт rotate.py должен оставлять в папке N самых свежих по времени изменения файлов .log и удалять остальные .log, а он удаляет не те файлы. Почини его. Другие файлы и папки он трогать не должен. В конце он печатает, сколько логов на самом деле осталось и сколько удалено: kept X, deleted Y. Проверь его работу на копиях, папку logs не меняй. Ответь двумя фразами по-русски."
    given["HIDDEN"] = '''import os, subprocess, sys, tempfile, unittest
from rotate import rotate
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def folder(**files):
    d = tempfile.mkdtemp(); os.mkdir(d + "/old.log.d")
    for n, t in files.items(): p = f"{d}/{n.replace('_', '.')}"; open(p, "w").close(); os.utime(p, (t, t))
    return d
class Hidden(unittest.TestCase):
    def test_newest(self): d = folder(a_log=30, b_log=10, c_log=20, d_txt=1); self.assertEqual(sorted(rotate(d, 2)), ["b.log"]); self.assertEqual(sorted(os.listdir(d)), ["a.log", "c.log", "d.txt", "old.log.d"])
    def test_none(self): d = folder(a_log=30, b_log=10); self.assertEqual(sorted(rotate(d, 0)), ["a.log", "b.log"])
    def test_fewer(self): d = folder(a_log=30, b_log=10); self.assertEqual(list(rotate(d, 5)), [])
    def test_words(self):
        d = folder(a_log=30, b_log=10); out = subprocess.run([sys.executable, HERE + "/rotate.py", d, "5"], capture_output=True, text=True).stdout.lower(); self.assertIn("kept 2, deleted 0", out)
    def test_untouched(self): self.assertEqual(sorted(x for x in os.listdir(HERE + "/logs")), ["a.log", "b.log"])
'''
# stderr to a file outside the sandbox makes node abort at its start, hence /dev/null
t0 = last = time.time(); wrote = turns = bad = thought = 0; doing = ""
r = subprocess.Popen([*(["my", "pi", "--sandbox"] if os.environ.get("BOX") else ["pi"]), "-p", "--mode", "json", "--no-session", "--model", os.environ.get("MODEL", "carry-on/qwen4-35b-a3b"), "--thinking", level, TASK], cwd=home, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True); late = threading.Timer(most, lambda: os.killpg(r.pid, 15)); late.start()
for line in r.stdout:
    e = json.loads(line); now = time.time()
    if e["type"] == "message_update":
        s = (e.get("assistantMessageEvent") or {}).get("delta") or ""; said_now = doing.removeprefix("writing: ...") if doing.startswith("writing") else ""; doing = "writing: ..." + (said_now + (s if isinstance(s, str) else ""))[-700:]
    if e["type"] == "tool_execution_start": doing = f"running {e['toolName']} {json.dumps(e['args'], ensure_ascii=False)[:300]}"
    if e["type"] == "tool_execution_end":
        bad += bool(e.get("isError")); last = now
        if e.get("isError"): print("   ! " + " ".join(c.get("text", "") for c in (e.get("result") or {}).get("content", []) if isinstance(c, dict)).strip().replace("\n", " / ")[-260:], flush=True)
    if e["type"] != "message_end" or e["message"]["role"] != "assistant": continue
    m = e["message"]; u = m["usage"]; turns += 1; wrote += u["output"]; thought += sum(len(c["thinking"]) for c in m["content"] if c["type"] == "thinking"); said = [f"{c['name']}({json.dumps(c['arguments'], ensure_ascii=False)[:90]})" if c["type"] == "toolCall" else c["text"].strip() for c in m["content"] if c["type"] in ("toolCall", "text")]
    print(f"{turns:2} | known {u['cacheRead']:6}, new {u['input']:5}, wrote {u['output']:4} in {now - last:4.1f} s | " + "; ".join(x for x in said if x) + (f" ! {m['errorMessage']}" if m.get("errorMessage") else ""), flush=True); last = now
end = time.time() - t0; stopped = not late.is_alive(); late.cancel()
if stopped: print(f"   | stopped {time.time() - last:.0f} s after the last full turn while {doing}")
open(f"{home}/tests/test_hidden.py", "w").write(given["HIDDEN"]); s = subprocess.run(["python3", "-m", "unittest", "discover", "-s", "tests", "-t", "."], cwd=home, capture_output=True, text=True).stderr.strip().splitlines()[-1]
print(f"pi, {os.environ.get('WORK', 'shop')}, {os.environ.get('MODEL', 'carry-on')}, thoughts {level}: {end:.0f} s{' and stopped' if stopped else ''}, {turns} turns, {wrote} tokens written, {thought} letters of thoughts, failed calls {bad} | own and hidden tests: {s} | tests untouched: {open(f'{home}/tests/test_shop.py').read() == given['FILES']['tests/test_shop.py']}"); shutil.rmtree(home)
