"""carry-on chat in a real terminal: a file, a question, a second turn, a new talk, the way out."""
import os, pty, re, select, sys, time
here = __file__.rsplit("/", 2)[0]; pid, fd = pty.fork()
if pid == 0: os.execv(f"{here}/carry-on", ["carry-on", "chat", "--no-think", "--no-save"])
def until(what, limit=60):
    b = b""; t = time.time()
    while time.time() - t < limit:
        if select.select([fd], [], [], .5)[0]:
            try: b += os.read(fd, 65536)
            except OSError: break
        s = b.decode("utf-8", "ignore")
        if what in s: return re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", s).replace("\r", "")
    raise SystemExit(f"no {what!r} in {limit} s: {b[-400:]!r}")
say = lambda s: os.write(fd, (s + "\n").encode())
print(until("›")); say(f"/file {here}/tasks.py"); print(until("вопросом")); say("Какие ключи есть в словаре TASKS этого файла? Перечисли через запятую."); print(until("уже знал")); say("А сколько их?"); print(until("уже знал")); say("/new"); print(until("Новый")); say("/quit")
while True:   # macOS lets a program go only when its last words are read
    try:
        if not os.read(fd, 65536): break
    except OSError: break
print("exit", os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
