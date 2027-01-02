"""silence_test.py: programs hang up when a server says nothing for some minutes (pi after 300 s). Does ours keep saying something while a long tool call is written, while a question waits for its turn and while the model is loaded, and does it notice within seconds that the program has gone? A stand-in for the model, no GPU, about 15 s."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import http.client, json, threading, time, types
from http.server import ThreadingHTTPServer
log = []
class Talk:   # a call of 4 s, a step every 0.2 s, as talk.Talk.answer() gives it
    def __init__(self, **k): time.sleep(2)
    def prompt(self, messages, tools, effort): return messages
    def shy_for(self, messages): return None
    def answer(self, ids, tick=None, **how):
        log.append("begun"); yield "text", "Пишу файл."
        try:
            for i in range(20): time.sleep(.2); yield "call", 64 * i
            yield "tool", {"name": "write", "arguments": {"path": "a.html", "content": "<p>" * 1000}}; log.append("whole"); yield "end", dict(reason="tool", prompt=1, known=0, written=1)
        except GeneratorExit: log.append("broken off"); raise
sys.modules["talk"] = types.SimpleNamespace(Talk=Talk); import serve; serve.Api.QUIET = .5
serve.Api.worker = serve.Worker(); s = ThreadingHTTPServer(("127.0.0.1", 0), serve.Api); s.daemon_threads = True; threading.Thread(target=s.serve_forever, daemon=True).start(); bad = 0
def ask(leave=None):   # the longest silence and the text of the stream
    c = http.client.HTTPConnection("127.0.0.1", s.server_port, timeout=30); c.request("POST", "/v1/chat/completions", json.dumps(dict(messages=[{"role": "user", "content": "?"}], stream=True))); r = c.getresponse(); last = t0 = time.time(); gap, text = 0, b""
    while b := r.read1(65536):
        now = time.time(); gap = max(gap, now - last); last = now; text += b
        if leave and now - t0 > leave: r.close(); c.close(); return gap, text
    return gap, text
def check(name, ok, more=""): global bad; bad += not ok; print("right" if ok else "WRONG", "|", name, more, flush=True)
def whole(text): return sum(len(json.loads(d["function"]["arguments"])["content"]) for l in text.decode().split("\n") if l.startswith("data: {") for d in (json.loads(l[6:])["choices"] or [{}])[0].get("delta", {}).get("tool_calls", []))
gap, text = ask(); check("the model is loaded, then a long call", gap < 1.2 and whole(text) == 3000, f"longest silence {gap:.1f} s, the call has {whole(text)} letters")
two = []; w = [threading.Thread(target=lambda: two.append(ask())) for _ in range(2)]; [x.start() for x in w]; [x.join() for x in w]; check("two at once, one waits", max(g for g, _ in two) < 1.2 and all(whole(t) == 3000 for _, t in two), f"longest silence {max(g for g, _ in two):.1f} s")
log.clear(); ask(leave=1); t = time.time()
while "broken off" not in log and "whole" not in log and time.time() - t < 6: time.sleep(.05)
check("the program goes in the middle of a call", log == ["begun", "broken off"], f"noticed after {time.time() - t:.1f} s, {log}"); print("all right" if not bad else f"{bad} WRONG"); sys.exit(bool(bad))
