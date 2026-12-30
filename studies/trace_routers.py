"""trace_routers.py DIR TOKENS PART OF: the router's scores for every written token (float16, tokens x 40 x 256), exact mode, for studies of the pool."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import os, numpy as np, dream
from transformers import AutoTokenizer
from tasks import TASKS
MORE = {"list": "Составь список из 12 дел перед переездом в другую страну, с коротким пояснением к каждому.", "sql": "Write SQL for a small library: tables for books, members and loans, then three useful queries with explanations.", "letter": "Напиши вежливое письмо арендодателю: в квартире третий день нет горячей воды, нужен срок ремонта и перерасчёт.",
        "js": "Write a small React component with a search box and a list of results fetched from an API, with loading and error states.", "history": "Explain in English how the printing press changed Europe, in five paragraphs.", "rust": "Implement an LRU cache in Rust with get and put in O(1), and tests.", "math": "Поезд вышел в 14:20 и прошёл 240 км со скоростью 80 км/ч, постоял 25 минут и прошёл ещё 150 км со скоростью 60 км/ч. Когда он прибыл? Рассуждай по шагам.", "recipe": "Придумай рецепт ужина на четверых из курицы, риса и овощей, с граммами и временем."}
os.makedirs(sys.argv[1], exist_ok=True); e = dream.Engine(gb=6.0); e.home = 0.0; tok = AutoTokenizer.from_pretrained(e.model_path); jobs = list({**TASKS, **MORE}.items())[int(sys.argv[3])::int(sys.argv[4])]
for name, q in jobs:
    ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=name in ("math", "rust")), add_special_tokens=False); st = e.fresh(); e.read(ids[:-4], st); Z = []
    for _ in e.write(ids[-4:], st, len(ids) - 4, int(sys.argv[2]), (), ids[:-4], 1): r = e.core.view("orouter", (40, 8, 256), np.float32); Z.append(r[:, 3 if not Z else 0].astype(np.float16).copy())
    np.save(f"{sys.argv[1]}/{name}.npy", np.stack(Z)); print(name, len(Z), flush=True)
