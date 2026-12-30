"""polite_test.py: how the pool behaves when macOS runs short of memory, with made-up readings: it goes down at once, comes back only to memory that is really free and never grows over its size."""
import sys; sys.path.insert(0, __file__.rsplit("/", 2)[0])
import dream
class Fake:
    gb, polite = 4.0, True
    class pool: n = int(4e9 / dream.EXPERT)
    def resize(self, gb): self.pool.n = int(gb * 1e9 / dream.EXPERT)
f = Fake(); ok = True
for p, room, must in ((1, 9, 4), (2, .1, 3), (2, 9, 3), (4, .1, 2), (1, .5, 2), (1, 2.5, 2), (1, 3.2, 4), (1, 12, 4)):
    dream.pressure, dream.free = lambda: p, lambda: room; dream.Engine.fit(f); have = f.pool.n * dream.EXPERT / 1e9; ok &= abs(have - must) < .01; print(f"pressure {p}, free {room} GB: pool {have:.1f} GB, must be {must}")
print("right:", ok); sys.exit(not ok)
