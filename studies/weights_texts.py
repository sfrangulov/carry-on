"""weights_texts.py: the three texts on which the packings of the weights are compared, always the same: two articles of Wikipedia at a fixed revision and a file of transformers 5.27.1. They go to ~/.cache/carry-on/texts."""
import json, os, urllib.parse, urllib.request, transformers
D = os.path.expanduser("~/.cache/carry-on/texts"); os.makedirs(D, exist_ok=True)
def article(lang, rev):
    """Only the running text: paragraphs of over 200 characters, without references and tables."""
    from html.parser import HTMLParser
    class P(HTMLParser):
        out, deep, skip = [], 0, 0
        def handle_starttag(self, t, a):
            if t == "p": self.deep = 1; self.out.append("")
            if t in ("sup", "style"): self.skip += 1
        def handle_endtag(self, t):
            if t == "p": self.deep = 0
            if t in ("sup", "style"): self.skip = max(0, self.skip - 1)
        def handle_data(self, x):
            if self.deep and not self.skip: self.out[-1] += x
    q = urllib.parse.urlencode(dict(action="parse", oldid=rev, prop="text", format="json", formatversion=2)); r = urllib.request.Request(f"https://{lang}.wikipedia.org/w/api.php?{q}", headers={"User-Agent": "weights-texts/1.0"})
    p = P(); p.out = []; p.feed(json.load(urllib.request.urlopen(r, timeout=60))["parse"]["text"]); return "\n".join(" ".join(x.split()) for x in p.out if len(x) > 200)
REVS = json.load(open(__file__.replace(".py", ".json")))
for name, x in (*((n, article(*r)) for n, r in REVS.items()), ("code.txt", open(f"{os.path.dirname(transformers.__file__)}/trainer_utils.py", encoding="utf-8").read())): open(f"{D}/{name}", "w", encoding="utf-8").write(x); print(name, len(x), "characters")
