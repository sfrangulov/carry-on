"""glue_test.py: a Latin letter right after a Russian syllable («тапетумLucidum», «клетокcalled») is held back by 4 in the logit, unless --no-whole-words. Are the legal cases left alone: letters one by one in a regular expression, a hyphen, a name that stands in the talk, English? Then greedy answers that need such pairs, with the rule and without it. About 60 s."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import time
from talk import Talk
t0 = time.time(); t = Talk(4.0, save=False, whole=True); bad = 0
def held(text, known=""):   # the tokens of the text that the rule holds back, when `known` stands in the talk
    x = t.tok.encode(text, add_special_tokens=False); rule = t.shy.knowing(t.tok.encode(known, add_special_tokens=False)); return [t.tok.decode([b]) for a, b in zip(x, x[1:]) if (r := rule(a)) is not None and r[b] < 0]
for text, want in (("тапетумLucidum", ["Luc"]), ("клетокcalled", ["called"]), ("негоrosы", ["ros"]), ("чайnik", ["nik"]), ("небо天", ["天"]), ("[а-яёa-z] [А-Яа-яЁёA-Za-z]", []), ("git-репозиторий и Python-разработчик, веткаmain"[:-10], []), ("ветка main, сервер SSH, тапетум lucidum", []), ("plain English words", []), ("天安门", [])):
    got = held(text); ok = got == want; bad += not ok; print("right" if ok else f"WRONG, wanted {want}", "|", text, "|", got, flush=True)
got = held("отчётQ3.pdf", "Открой файл отчётQ3.pdf"); bad += got != []; print("right" if not got else "WRONG", "| a name that stands in the talk |", got)
def say(q, shy): return "".join(x for k, x in t.answer(t.prompt([{"role": "user", "content": q}], effort="off"), shy=shy, limit=60, temperature=0) if k == "text")
for q in ("Напиши регулярное выражение Python для слова из русских и латинских букв. Только выражение.", "Повтори имя файла без изменений, больше ничего: отчётQ3_финалv2.pdf", "Какие модели выпустил Яндекс? Одно предложение про YandexGPT.", "Write one sentence about the tapetum lucidum."):
    a, b = (say(q, s) for s in (None, t.shy)); bad += a != b; print("same" if a == b else "DIFFERENT", "|", a[:90].replace("\n", " "), "" if a == b else "|| " + b[:90].replace("\n", " "), flush=True)
t.close(); print(f"{bad} wrong, {time.time() - t0:.0f} s"); sys.exit(bool(bad))
