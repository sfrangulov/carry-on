"""slips_count.py DRAWS.jsonl: words to be judged in the answers of slips_draw.py: letters of two alphabets in one word, words the Russian dictionary of macOS does not know, English words in small letters outside code."""
import collections, json, re, subprocess, sys
SWIFT = 'import AppKit; let c = NSSpellChecker.shared; while let w = readLine() { let r = c.checkSpelling(of: w, startingAt: 0, language: "ru", wrap: false, inSpellDocumentWithTag: 0, wordCount: nil); if r.location != NSNotFound { print(w) } }'
D = [json.loads(l) for l in open(sys.argv[1])]; words = lambda t: re.findall(r"[A-Za-zА-Яа-яЁё]+(?:-[A-Za-zА-Яа-яЁё]+)*", re.sub(r"```.*?```|`[^`]*`|https?://\S+|<\|.*?\|>|\S+\.(?:py|com|ru|md)\b", " ", t, flags=re.S)); ru, en = re.compile("[А-Яа-яЁё]"), re.compile("[A-Za-z]")
al = sorted({w for d in D for w in words(d["text"]) if ru.search(w) and not en.search(w)}); wrong = set(subprocess.run(["swift", "-e", SWIFT], input="\n".join(al), capture_output=True, text=True, check=True).stdout.split("\n"))
by = collections.defaultdict(lambda: [0, 0, [], [], []])
for d in D:
    r = by[d["way"]]; r[0] += d["tokens"]
    for w in words(d["text"]):
        r[1] += bool(ru.search(w)); mixed = any(ru.search(p) and en.search(p) for p in w.split("-"))
        if mixed: r[2].append(w)
        elif w in wrong: r[3].append(w)
        elif en.fullmatch(w[0]) and not ru.search(w) and w == w.lower() and len(w) > 2: r[4].append(w)
for way, (n, k, a, b, c) in by.items(): print(f"== {way}: {n} tokens, {k} Russian words\n  two alphabets {len(a)}: {dict(collections.Counter(a))}\n  not in the dictionary {len(b)}: {dict(collections.Counter(b))}\n  English {len(c)}: {dict(collections.Counter(c).most_common(30))}")
