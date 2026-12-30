"""The same questions for our engine and for the rivals."""
TASKS = {"ru": "Расскажи простыми словами, почему небо голубое, а закат красный. Ответь в трёх абзацах.",
         "code": "Write a Python function that parses a cron expression and returns the next run time. Include type hints and handle ranges, lists and steps.",
         "tool": "Исправь ошибку и верни файл целиком:\n```python\ndef mean(xs):\n    total = 0\n    for x in xs:\n        total += x\n    return total / len(x)\n\ndef median(xs):\n    xs = sorted(xs)\n    n = len(xs)\n    if n % 2:\n        return xs[n // 2]\n    return (xs[n // 2 - 1] + xs[n // 2]) / 2\n```",
         "edit": """Add a parameter `currency: str = "USD"` to `Invoice` and show it in `render`. Return the whole file.
```python
from dataclasses import dataclass, field
from datetime import date, timedelta


@dataclass
class Line:
    title: str
    price: float
    count: int = 1

    @property
    def total(self) -> float:
        return round(self.price * self.count, 2)


@dataclass
class Invoice:
    number: str
    customer: str
    issued: date
    days: int = 30
    lines: list[Line] = field(default_factory=list)

    @property
    def due(self) -> date:
        return self.issued + timedelta(days=self.days)

    @property
    def total(self) -> float:
        return round(sum(line.total for line in self.lines), 2)

    def add(self, title: str, price: float, count: int = 1) -> "Invoice":
        if price < 0:
            raise ValueError("price must not be negative")
        if count < 1:
            raise ValueError("count must be at least 1")
        self.lines.append(Line(title, price, count))
        return self

    def render(self) -> str:
        rows = [f"Invoice {self.number} for {self.customer}", f"Issued {self.issued}, due {self.due}", ""]
        for line in self.lines:
            rows.append(f"{line.title:<30}{line.count:>5}{line.price:>12.2f}{line.total:>12.2f}")
        rows.append("")
        rows.append(f"Total: {self.total:.2f}")
        return "\\n".join(rows)
```"""}
# about 6,000 tokens to read: a file that is the same for everybody
import glob as _g, os as _o
TASKS["long"] = "Here is a Python module.\n```python\n" + open(_g.glob(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)), ".venv/lib/python3*/site-packages/mlx_vlm/models/qwen4_exp/language.py"))[0], encoding="utf-8").read()[:26000] + "\n```\nExplain in five sentences what it does and name its three most important classes."
