"""polite_test.py: how the pool behaves when macOS runs short of memory, with made-up readings: it bears the seconds after somebody took memory, gives way to a shortage that lasts, comes back only between answers and more and more slowly, and never grows over its size."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import carry
class Fake:
    gb, polite, fit = 8.0, True, carry.Engine.fit; short, seen, shrunk, back, wait = (getattr(carry.Engine, k) for k in ("short", "seen", "shrunk", "back", "wait"))
    class pool: n = int(8e9 / carry.EXPERT)
    def resize(self, gb): self.pool.n = int(gb * 1e9 / carry.EXPERT)
f = Fake(); ok = True; now = 0.0; carry.clock = lambda: now
def go(what, seconds, p, must, between=False):
    global now, ok
    for _ in range(seconds): now += 1; carry.pressure = lambda: p; f.fit(between)
    have = f.pool.n * carry.EXPERT / 1e9; ok &= abs(have - must) < .02; print(f"{what}: pool {have:.1f} GB, must be {must}")
go("short for 11 seconds after the start", 11, 2, 8); go("calm", 20, 1, 8); go("short for 13 seconds", 13, 2, 6); go("and 12 more", 12, 2, 4.5); go("calm for 2 minutes in the middle of an answer", 120, 1, 4.5); go("the next answer", 1, 1, 8, True)
go("critical for 5 seconds", 5, 4, 4.8); go("a minute and a half of calm: too early after the last time", 90, 1, 4.8, True); go("another minute", 60, 1, 8, True); go("critical for long", 60, 4, 2); now += 9999; go("one bad look after hours", 1, 2, 2); go("calm again", 1, 1, 8, True)
print("right:", ok); sys.exit(not ok)
