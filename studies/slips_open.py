"""slips_open.py OUT.jsonl NAME [SEEDS] [KEY=VALUE...]: 20 open questions in Russian, many with Latin terms, answered without thoughts by the pack in PACK. Settings: temperature 0.7, top_p 0.8, top_k 20, or what follows, as min_p=.1. slips_count.py OUT.jsonl then counts words of two alphabets and words the dictionary does not know, for each NAME. Goes on where it stopped."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import json, os, time, talk
ASK = ["Почему небо голубое, а закат красный? Объясни простыми словами.", "Чем git rebase отличается от git merge и когда что выбирать? Без кода.", "Напиши вежливое письмо соседям: в субботу с 10 до 14 будет шумный ремонт.",
       "Как работает Docker и чем контейнер отличается от виртуальной машины?", "Расскажи, как выбрать ноутбук для учёбы: MacBook или ноутбук с Windows.", "Что такое HTTPS и зачем сайту сертификат?", "Составь план выходных в Казани для семьи с двумя детьми.",
       "Объясни школьнику, что такое Python и с чего начать его учить.", "Сравни PostgreSQL и SQLite для небольшого приложения.", "Почему у кошек светятся глаза в темноте?", "Напиши короткую сказку о лисе, которая потеряла хвост.",
       "Как настроить SSH-ключ для GitHub? Опиши шаги словами.", "Дай советы, как подготовиться к собеседованию на должность аналитика.", "Что происходит с памятью Mac, когда открыто много вкладок в Chrome?", "Расскажи историю чая в России.",
       "Как работает языковая модель? Объясни бабушке.", "Напиши отзыв о гостинице: чисто, тихо, но завтрак скудный.", "В чём разница между REST и GraphQL?", "Как сварить борщ на четверых? Перечисли продукты и шаги.", "Почему зимой птицы улетают на юг, а воробьи остаются?"]
how = {**dict(temperature=.7, top_p=.8, top_k=20), **{k: int(v) if v.isdigit() else float(v) for k, v in (a.split("=") for a in sys.argv[4:])}}; out, name, seeds = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4; done = {(d["n"], d["way"], d["seed"]) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
t = talk.Talk(gb=4.0, save=False); far = open(out, "a"); total, t0 = 0, time.time()
for n, text in enumerate(ASK):
    x = t.prompt([{"role": "user", "content": text}], None, "off"); s = None
    for seed in range(seeds):
        if (n, name, seed) in done: continue
        if s is None: s = t.e.fresh(); t.e.read(x[:-1], s)
        o = [k for k in t.e.write(x[-1:], talk.copied(s), len(x) - 1, 420, t.stop, x[:-1], seed=seed, shy=t.shy, **how) if k not in t.stop]; total += len(o); far.write(json.dumps(dict(n=n, way=name, seed=seed, tokens=len(o), text=t.tok.decode(o)), ensure_ascii=False) + "\n"); far.flush()
print(f"{name}: {total} tokens, {total / (time.time() - t0):.0f} tok/s")
