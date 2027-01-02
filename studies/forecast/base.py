"""base.py: the rivals on the 24 pieces that judge, at three sizes of the pool."""
from ceiling import *
if __name__ == "__main__":
    fs = pieces()[-24:]; own = pieces(D + '-own'); best = ((1.43, 8.24, 49.01, 405.85), (1, .051, .0127, .0002))
    for gb in (3, 4, 6): table(f"{gb} GB, the engine's rule", fs, gb=gb)
    table("4 GB, the best simple rule", fs, rule=best); table("4 GB, the future known", fs, future=1)
    table("own texts, the engine's rule", own); table("own texts, the best simple rule", own, rule=best); table("own texts, the future known", own, future=1)
    for a in (4, 8, 16): table(f"4 GB, the future known, {a} unasked", fs, future=1, ahead=a)
