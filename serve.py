"""carry-on chat | carry-on serve [--port 8765]: Qwen4-35B-A3B on this Mac, in the terminal or for programs that speak the OpenAI chat API.
One model, one answer at a time; others wait their turn. Without work for --idle minutes the model leaves the memory and comes back in about two seconds."""
import argparse, json, os, queue, signal, sys, threading, time, traceback, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
NAME = "qwen4-35b-a3b"

class Gone(Exception): "Nobody waits for the answer any more."
class Worker(threading.Thread):
    """The only thread that touches the model."""
    def __init__(self, **talk): super().__init__(daemon=True); self.make, self.jobs, self.talk, self.idle, self.now = talk, queue.Queue(), None, 0, None; self.start()
    def ask(self, messages, **how): out = queue.Queue(); gone = threading.Event(); self.jobs.put((messages, how, out, gone)); return out, gone
    def end(self):
        """What is being answered is broken off, the newest talk goes to the disk."""
        with self.jobs.mutex: waiting = [j[3] for j in self.jobs.queue]; self.jobs.queue.clear()
        for gone in [*waiting, self.now]: gone and gone.set()
        out = queue.Queue(); self.jobs.put((None, {}, out, None))
        try: out.get(timeout=15)
        except queue.Empty: pass
    def run(self):
        while True:
            try: messages, how, out, gone = self.jobs.get(timeout=self.idle * 60 or None)
            except queue.Empty:
                if self.talk: import gc, mlx.core as mx; self.talk.leave(); self.talk = None; gc.collect(); mx.clear_cache()
                continue
            if messages is None:   # the server is told to end
                if self.talk: self.talk.leave()
                return out.put(None)
            self.now = gone
            try:
                if gone.is_set(): continue
                if not self.talk: from talk import Talk; self.talk = Talk(**self.make)
                def tick(p):
                    if gone.is_set(): raise Gone
                    out.put(("read", p))
                effort = how.pop("effort", "high"); ids = self.talk.prompt(messages, how.get("tools"), effort); g = self.talk.answer(ids, tick=tick, shy=self.talk.shy_for(messages), **how)
                for e in g:
                    out.put(e)
                    if gone.is_set(): g.close(); break
            except Gone: pass
            except Exception as e: out.put(("error", f"{type(e).__name__}: {e}")); print(f"! {type(e).__name__}: {e}", file=sys.stderr, flush=True); traceback.print_exc()

EFFORT = {"none": "off", "off": "off", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}
class Api(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"; worker = None; QUIET = 10   # seconds without a word at most: programs hang up after some minutes of silence (pi after 300 s), and only a word tells that they are gone
    def log_message(self, *a): pass
    def send(self, code, body):
        b = json.dumps(body, ensure_ascii=False).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"): self.send(200, {"object": "list", "data": [{"id": NAME, "object": "model", "created": 0, "owned_by": "local"}]})
        elif self.path == "/health": self.send(200, {"status": "ok", "loaded": bool(self.worker.talk)})
        else: self.send(404, {"error": {"message": "not found"}})
    def do_POST(self):
        # a page in a browser must not be able to use the model behind the user's back
        if self.headers.get("Origin") and not self.headers["Origin"].startswith(("http://localhost", "http://127.0.0.1")): return self.send(403, {"error": {"message": "foreign origin"}})
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"): return self.send(404, {"error": {"message": "not found"}})
        try:
            q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)))); extra = q.get("chat_template_kwargs") or {}; effort = EFFORT[q.get("reasoning_effort") or extra.get("reasoning_effort") or ("off" if extra.get("enable_thinking") is False or q.get("enable_thinking") is False else "high")]
            how = {k: q[k] for k in ("temperature", "top_p", "top_k", "min_p", "seed") if q.get(k) is not None}; limit = int(q.get("max_completion_tokens") or q.get("max_tokens") or 8192); messages = q["messages"]; ends = q.get("stop") or []; ends = [ends] if isinstance(ends, str) else ends
        except (ValueError, KeyError, TypeError) as e: return self.send(400, {"error": {"message": f"bad request: {e}"}})
        out, gone = self.worker.ask(messages, effort=effort, limit=limit, tools=q.get("tools") if q.get("tool_choice") != "none" else None, **how); id_ = f"chatcmpl-{uuid.uuid4().hex[:24]}"; made = int(time.time())
        head = lambda kind: {"id": id_, "object": kind, "created": made, "model": NAME}
        def events():   # stop strings are cut here; the model is told to end
            text = ""
            while True:
                try: kind, x = out.get(timeout=self.QUIET)
                except queue.Empty: yield "wait", None; continue   # its turn has not come, the model is being loaded
                if kind == "text" and ends:
                    text += x; at = min((i for s in ends if (i := text.find(s)) >= 0), default=-1)
                    if at >= 0: gone.set(); yield "text", x[:max(0, len(x) - (len(text) - at))]; yield "end", dict(reason="stop", prompt=0, written=0, known=0); return
                yield kind, x
                if kind in ("end", "error"): return
        use = lambda e: {"prompt_tokens": e["prompt"], "completion_tokens": e["written"], "total_tokens": e["prompt"] + e["written"], "prompt_tokens_details": {"cached_tokens": e["known"]}}; why = {"stop": "stop", "length": "length", "tool": "tool_calls"}; calls = 0
        call = lambda x, i: {"index": i, "id": f"call_{uuid.uuid4().hex[:16]}", "type": "function", "function": {"name": x["name"], "arguments": json.dumps(x["arguments"], ensure_ascii=False)}}
        try:
            if not q.get("stream"):
                text, think, tools = "", "", []
                for kind, x in events():
                    if kind == "text": text += x
                    elif kind == "think": think += x
                    elif kind == "tool": tools.append({k: v for k, v in call(x, 0).items() if k != "index"})
                    elif kind == "error": return self.send(500, {"error": {"message": x}})
                    elif kind == "end": m = {"role": "assistant", "content": text.strip("\n") or None if tools else text}; m |= {"reasoning_content": think} if think else {}; m |= {"tool_calls": tools} if tools else {}; return self.send(200, {**head("chat.completion"), "choices": [{"index": 0, "message": m, "finish_reason": why[x["reason"]]}], "usage": use(x), "timings": x})
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache"); self.send_header("Connection", "close"); self.end_headers(); self.close_connection = True
            say = lambda delta, end=None: (self.wfile.write(f"data: {json.dumps({**head('chat.completion.chunk'), 'choices': [{'index': 0, 'delta': delta, 'finish_reason': end}]}, ensure_ascii=False)}\n\n".encode()), self.wfile.flush()); say({"role": "assistant", "content": ""})
            for kind, x in events():
                if kind == "read": self.wfile.write(f": reading {100 * x:.0f}%\n\n".encode()); self.wfile.flush()
                elif kind in ("wait", "call"): self.wfile.write(b": waiting\n\n" if kind == "wait" else f": a tool call, {x} tokens so far\n\n".encode()); self.wfile.flush()
                elif kind == "text": say({"content": x})
                elif kind == "think": say({"reasoning_content": x})
                elif kind == "tool": say({"tool_calls": [call(x, calls)]}); calls += 1
                elif kind == "error": self.wfile.write(f"data: {json.dumps({'error': {'message': x}}, ensure_ascii=False)}\n\n".encode()); break
                elif kind == "end":
                    say({}, why[x["reason"]])
                    if (q.get("stream_options") or {}).get("include_usage"): self.wfile.write(f"data: {json.dumps({**head('chat.completion.chunk'), 'choices': [], 'usage': use(x), 'timings': x})}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError): gone.set()

def chat(worker, effort):
    import readline  # noqa: arrows and history in the prompt
    print("Qwen4-35B-A3B. /file ПУТЬ прочитать файл, /think вкл/выкл размышления, /new новый разговор, /quit выход; Ctrl+C прерывает ответ."); messages = []; grey, plain = "\033[90m", "\033[0m"; files = ""
    while True:
        try: line = input("\n› ").strip()
        except (EOFError, KeyboardInterrupt): print(); return
        if not line: continue
        if line == "/quit": return
        if line == "/new": messages, files = [], ""; print("Новый разговор."); continue
        if line == "/think": effort = "high" if effort == "off" else "off"; print("Размышления", "включены." if effort != "off" else "выключены."); continue
        if line.startswith("/file "):
            try: p = os.path.expanduser(line[6:].strip()); files += f"\n\n<file name=\"{os.path.basename(p)}\">\n{open(p, encoding='utf-8').read()}\n</file>"; print(f"Файл {os.path.basename(p)} уйдёт со следующим вопросом.")
            except (OSError, UnicodeDecodeError) as e: print(f"! не читается: {e}")
            continue
        messages += ([{"role": "user", "content": files.strip()}] if files else []) + [{"role": "user", "content": line}]; files = ""; out, gone = worker.ask(list(messages), effort=effort, limit=16384); text, think, was = "", "", ""
        while True:
            try: kind, x = out.get()
            except KeyboardInterrupt: gone.set(); print(plain + "\n(прервано)"); break
            if kind == "read": print(f"\r{grey}читаю {100 * x:.0f}%{plain}", end="", flush=True); was = "read"; continue
            if was == "read": print("\r\033[K", end="")
            if kind == "think": think += x; print(grey + x + plain, end="", flush=True)
            elif kind == "text": print(("\n\n" if was == "think" else "") + x, end="", flush=True); text += x
            elif kind == "error": print(f"\n! {x}"); break
            elif kind == "end": print(f"\n{grey}{x['written']} токенов, {x['per_s']} ток/с; начал через {x['first_s']} с, из {x['prompt']} токенов вопроса {x['known']} уже знал{plain}"); break
            was = kind
        messages.append({"role": "assistant", "content": text, **({"reasoning_content": think} if think else {})})

if __name__ == "__main__":
    a = argparse.ArgumentParser(prog="carry-on", description=__doc__); a.add_argument("mode", choices=["chat", "serve"]); a.add_argument("--port", type=int, default=8765); a.add_argument("--pace", type=float, default=0, help="not more tokens a second than this: the Mac stays cooler"); a.add_argument("--gb", type=float, default=4.0, help="memory for experts at most, 1.4 to 8: 4 is calm, 6 is quicker, 8 the quickest while little else is open; less while the Mac stays short of memory"); a.add_argument("--quick", action="store_true", help="do not wait for experts with a small say: quicker, and the answers differ a little from the exact model"); a.add_argument("--foreign", action="store_true", help="do not hold back Chinese and Korean words in other texts: the model's own odds"); a.add_argument("--whole-words", action=argparse.BooleanOptionalAction, default=True, help="hold back Latin letters that go on with a Russian word"); a.add_argument("--idle", type=float, default=15, help="minutes without work before the model leaves the memory, 0: never"); a.add_argument("--no-think", action="store_true"); a.add_argument("--no-save", action="store_true", help="do not keep states of long texts on the disk"); o = a.parse_args()
    w = Worker(gb=o.gb, save=not o.no_save, pace=o.pace, quick=o.quick, foreign=o.foreign, whole=o.whole_words); w.idle = o.idle
    if o.mode == "chat": chat(w, "off" if o.no_think else "high")
    else:
        Api.worker = w; s = ThreadingHTTPServer(("127.0.0.1", o.port), Api); s.daemon_threads = True; print(f"● http://127.0.0.1:{o.port}/v1  model {NAME}", flush=True)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        try: s.serve_forever()
        except KeyboardInterrupt: signal.signal(signal.SIGTERM, signal.SIG_IGN); s.socket.close(); w.end()
