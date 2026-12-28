"""Small neural carry/borrow cell for explicitly requested integer arithmetic."""

from __future__ import annotations

import re

import torch
from torch import Tensor, nn
from torch.nn import functional as F

EXPRESSION = re.compile(
    r"(?:please )?(?:(?:what is|calculate|compute|evaluate|find)\s+)?"
    r"([0-9]{1,12}) *(plus|minus|\+|-) *([0-9]{1,12})[.?]?"
    r"(?: (?:give|return|write|show) (?:just |only )?(?:the )?(?:answer|result|number)(?: only)?[.!]?)?",
    re.IGNORECASE | re.ASCII,
)


class ColumnCell(nn.Module):
    """Predict a digit and next state from two digits, carry-in and operation."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(22, 96), nn.SiLU(), nn.Linear(96, 20))

    def forward(self, rows: Tensor) -> Tensor:
        digits = F.one_hot(rows[:, :2], 10).flatten(1)
        x = torch.cat([digits, rows[:, 2:]], dim=1)
        return self.layers(x.to(self.layers[0].weight.dtype))

    @torch.no_grad()
    def solve(self, match: re.Match) -> tuple[str, float]:
        # Align columns and establish sign. The learned transition handles
        # each digit, including carries or borrows through runs of zeros.
        a, op, b = match.groups()
        subtract = op.lower() in ("-", "minus")
        width = max(len(a), len(b))
        a, b = a.zfill(width), b.zfill(width)
        negative = subtract and a < b
        if negative:
            a, b = b, a
        digits = []
        confidence, state = 1.0, 0
        for left, right in zip(reversed(a), reversed(b), strict=True):
            x = torch.tensor([[int(left), int(right), state, int(subtract)]], device=self.layers[0].weight.device)
            p, action = self(x).softmax(-1)[0].max(0)
            state, digit = divmod(int(action), 10)
            confidence *= float(p)
            digits.append(str(digit))
        if state and subtract:
            return "", 0.0
        if state:
            digits.append("1")
        magnitude = "".join(reversed(digits)).lstrip("0") or "0"
        return ("-" if negative else "") + magnitude, confidence


def fit_cell(cell: ColumnCell) -> dict:
    """Learn the complete one-column transition table, never multi-digit test answers."""
    samples = []
    labels = []
    for op in (0, 1):
        for carry in (0, 1):
            for a in range(10):
                for b in range(10):
                    samples.append([a, b, carry, op])
                    raw = a - b - carry if op else a + b + carry
                    labels.append(raw % 10 + 10 * int(raw < 0 or raw >= 10))
    x, y = torch.tensor(samples), torch.tensor(labels)
    optimizer = torch.optim.Adam(cell.parameters(), lr=0.035)
    for _ in range(600):
        loss = F.cross_entropy(cell(x), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        probability = float(cell(x).softmax(1).gather(1, y[:, None]).min())
    if not probability >= 0.995:
        raise RuntimeError("Incomplete carry/borrow table.")
    return {"steps": 600, "transitions": len(samples), "minimum_probability": probability}
