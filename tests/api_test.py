"""A live check of the server: answer, stream, saved state, tool call, thinking, foreign origin."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import json, time, urllib.request, urllib.error
U = "http://127.0.0.1:8765/v1/chat/completions"
def post(body, **h): return urllib.request.urlopen(urllib.request.Request(U, json.dumps(body).encode(), {"Content-Type": "application/json", **h}), timeout=120)
off = {"reasoning_effort": "none", "temperature": 0}
def ask(ms, **k): t = time.time(); r = json.load(post({"messages": ms, **off, **k})); return r["choices"][0], r["timings"], time.time() - t
ms = [{"role": "user", "content": "Столица Казахстана? Одно слово."}]; c, t, s = ask(ms); print("1 answer:", c["message"], t)
ms += [c["message"], {"role": "user", "content": "А раньше какой город был столицей? Одно слово."}]; c, t, s = ask(ms); print("2 next turn:", c["message"]["content"], t)
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Погода в городе", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city", "days"]}}}]
ms = [{"role": "user", "content": "Какая погода будет в Дубае на три дня? Используй инструмент."}]; c, t, s = ask(ms, tools=tools); print("3 tool:", c["finish_reason"], json.dumps(c["message"], ensure_ascii=False), t)
ms += [c["message"], {"role": "tool", "tool_call_id": c["message"]["tool_calls"][0]["id"], "content": "ясно, 24-26 градусов все три дня"}]; c, t, s = ask(ms, tools=tools); print("4 after the tool:", c["finish_reason"], c["message"]["content"], t)
n = 0; text = think = ""
for l in post({"messages": [{"role": "user", "content": "Сколько будет 17*23? Ответь числом."}], "stream": True, "max_tokens": 700, "stream_options": {"include_usage": True}, "seed": 1, "reasoning_effort": "low"}):
    l = l.decode().strip()
    if l.startswith("data: {"):
        d = json.loads(l[6:]); n += 1
        if d["choices"]: x = d["choices"][0]["delta"]; text += x.get("content") or ""; think += x.get("reasoning_content") or ""
        else: print("5 stream:", n, "chunks |", think[:80].replace("\n", " "), "... |", text, "|", d["usage"], d["timings"]["per_s"])
c, t, s = ask([{"role": "user", "content": "Перечисли числа от 1 до 20 через запятую."}], stop=["7"]); print("6 stop string:", repr(c["message"]["content"]))
try: post({"messages": ms}, Origin="https://example.com")
except urllib.error.HTTPError as e: print("7 foreign origin:", e.code)
