"""Recalculate the metrics implied by Figure 5.5 on page 43 of TFG.pdf."""

from collections.abc import Iterator
from dataclasses import dataclass

# Preserve the axis order printed on the figure. Rows are reference labels.
LABELS = ("Cardiomegaly", "Pneumothorax", "Pleural effusion", "Mass")
MATRIX = (
    (364, 19, 108, 11),
    (29, 317, 139, 54),
    (116, 234, 1354, 128),
    (38, 142, 170, 307),
)


@dataclass(frozen=True)
class Finding:
    """The diagonal entry and its two denominators."""

    label: str
    correct: int
    reference: int
    predicted: int

    @property
    def recall(self) -> float:
        return self.correct / self.reference

    @property
    def precision(self) -> float:
        return self.correct / self.predicted

    @property
    def f1(self) -> float:
        return 2 * self.correct / (self.reference + self.predicted)


def counts() -> Iterator[Finding]:
    """Read each reference row and the corresponding prediction column."""
    for i, (label, row) in enumerate(zip(LABELS, MATRIX, strict=True)):
        yield Finding(label, row[i], sum(row), sum(r[i] for r in MATRIX))


def report() -> str:
    """Summarise this figure alone, without pooling different tables or runs."""
    rows = list(counts())
    hits = sum(row.correct for row in rows)
    total = sum(row.reference for row in rows)
    lines = ["Figure 5.5         Correct / Total    Recall   Precision      F1"]
    for row in rows:
        lines.append(
            f"{row.label:17} {row.correct:7} / {row.reference:5} "
            f"{row.recall:9.2%} {row.precision:11.2%} {row.f1:7.3f}"
        )
    lines.append(f"Accuracy: {hits}/{total} = {hits / total:.2%}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
