"""calm_test.py: thoughts are drawn with the model's own temperature, the answer after them more calmly; what a program asks for holds everywhere."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import carry, talk
t = talk.Talk(gb=2.0, save=False); real, seen, ok = carry.pick, [], True
def watched(z, dice, place, temperature=0.0, words=None, **how):
    b = real(z, dice, place, temperature, words, **how)
    if words is None: seen.append((b, temperature, how.get("top_p")))   # with words: only a guess of the head
    return b
carry.pick = watched; own, calm = (t.how["temperature"], t.how["top_p"]), (t.CALM["temperature"], t.CALM["top_p"])
def check(what, effort, before, after, **how):
    global ok; seen.clear(); ids = t.prompt([{"role": "user", "content": "Сколько будет 7 * 8? Ответь одним предложением."}], None, effort); end = [x for x in t.answer(ids, limit=400, seed=1, **how)][-1][1]
    at = next((i for i, s in enumerate(seen) if s[0] == t.unthink), -1); a, b = {s[1:] for s in seen[:at + 1]}, {s[1:] for s in seen[at + 1:]}; right = a == ({before} if before else set()) and b == {after} and end["reason"] == "stop"; ok &= right
    print("right" if right else "WRONG", what, "| thoughts", a, "| answer", b, "|", end["written"], "tokens", flush=True)
check("by default", "low", own, calm); check("without thoughts", "off", None, calm); check("temperature 0.3 asked for", "low", (.3, own[1]), (.3, own[1]), temperature=.3); check("greedy", "low", (0, own[1]), (0, own[1]), temperature=0); check("only top_p asked for", "low", (own[0], .5), (calm[0], .5), top_p=.5)
t.close(); print("all right" if ok else "BROKEN"); sys.exit(not ok)
