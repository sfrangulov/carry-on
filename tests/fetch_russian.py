"""fetch_russian.py: two public benchmarks in Russian into ~/.cache/carry-on/bench. mgsm_ru: 250 school maths questions of GSM8K translated by people (MGSM, CC BY-SA 4.0). mmlu_ru: 800 questions with four answers, 40 places spread evenly over the 14,042 of Global-MMLU (Apache 2.0), 35 of the 57 subjects."""
import json, os, time, urllib.parse, urllib.request
B = os.path.expanduser("~/.cache/carry-on/bench"); os.makedirs(B, exist_ok=True)
get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python"}), timeout=60).read()
def rows(**q):
    for k in range(6):
        try: return [r["row"] for r in json.loads(get("https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(q)))["rows"]]
        except OSError as e: time.sleep(5 * (k + 1))
    raise SystemExit(f"not read: {q}")
m = [dict(question=r["question"], answer=str(r["answer_number"])) for k in range(3) for r in rows(dataset="juletxara/mgsm", config="ru", split="test", offset=k * 100, length=100)]
open(f"{B}/mgsm_ru.jsonl", "w").write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in m)); print("mgsm_ru", len(m))
u = [r for k in range(40) for r in rows(dataset="CohereLabs/Global-MMLU", config="ru", split="test", offset=k * 351, length=20)]
open(f"{B}/mmlu_ru.jsonl", "w").write("".join(json.dumps(dict(question=r["question"] + "\n\n" + "\n".join(f"{c}. {r['option_' + c.lower()]}" for c in "ABCD"), answer=r["answer"], subject=r["subject"]), ensure_ascii=False) + "\n" for r in u)); print("mmlu_ru", len(u), "subjects", len({r["subject"] for r in u}))
