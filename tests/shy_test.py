"""shy_test.py: Chinese and Korean letters are held back by 4 in the logit. Does Chinese that was asked for stay, and is a slip rarer? Greedy answers with and without the rule (in use shy_for() switches it off for such questions); then the chance of a slip in Russian answers at temperature 1. About 80 s."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import time, numpy as np, carry, core
from talk import Letters, Talk
t0 = time.time(); t = Talk(4.0, save=False); e = t.e; print(f"loaded in {time.time() - t0:.1f} s, letters found in {(lambda a: (Letters(t.tok.get_vocab(), e.cfg.vocab_size, -4.0), time.time() - a)[1])(time.time()):.2f} s; held back: {int((t.shy.east < 0).sum())} tokens", flush=True); bad = 0
def say(q, shy, **how): ids = t.prompt([{"role": "user", "content": q}], effort="off"); return "".join(x for k, x in t.answer(ids, shy=shy, **how) if k == "text"), ids
for q in ("Переведи на китайский: «Завтра я поеду в Пекин на поезде, а вечером позвоню маме.» Только перевод.", "Как по-китайски и по-японски будет «копать»? Дай слова иероглифами и чтение.", "Напиши по-корейски: «Спасибо, до свидания».", "Write the Python list of the days of the week in Japanese. Only the list.", "Что значит слово, которое пишется как 挖?"):
    a, b = (say(q, s, limit=60, temperature=0)[0] for s in (None, t.shy)); ok = a == b; bad += t.shy_for([{"role": "user", "content": q}]) is not None and not ok; print("same" if ok else "different", "|", a[:70].replace("\n", " "), "" if ok else "|| " + b[:70].replace("\n", " "), flush=True)
def slip(z): k = np.argpartition(-z, 19)[:20]; k = k[np.argsort(-z[k])]; p = np.exp((z[k] - z[k[0]]).astype(np.float64)); p /= p.sum(); n = max(1, int((np.cumsum(p) - p < .95).sum())); return (p[:n] * (t.shy.east[k[:n]] < 0)).sum() / p[:n].sum()
bad += any(t.shy_for([{"role": "user", "content": q}]) is None for q in ("скорей поставь кодировку", "кит", "почини сервер")); sums = np.zeros(3)
for q in ("Почему небо голубое, а закат красный? Объясни подробно.", "Дай советы, как подготовиться к собеседованию.", "Расскажи, как работает вакцина."):
    seen = []; real = carry.real; step = core.Core.step
    core.Core.step = lambda self, ids, keep=None: (lambda z: (seen.append((list(ids), real(z).copy())), z)[1])(step(self, ids, keep))
    text = say(q, t.shy, limit=170, seed=1, temperature=1.0, top_k=20, top_p=.95)[0]; core.Core.step = step
    v = np.array([(slip(z[j]), slip(z[j] + (0 if t.shy.east[i[j]] else t.shy.east))) for i, z in seen for j in range(len(i))]); sums += [len(v), *v.sum(0)]; print(f"{len(v)} places, slips expected {v[:, 0].sum():.2f} without the rule, {v[:, 1].sum():.2f} with it | {text[:60]!r}", flush=True)
print(f"all: {sums[1] / sums[0] * 1000:.2f} and {sums[2] / sums[0] * 1000:.2f} of 1,000 places; {time.time() - t0:.0f} s"); sys.exit(bool(bad))
