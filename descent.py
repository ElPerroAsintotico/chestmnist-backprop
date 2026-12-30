"""Trace one weight through a sigmoid and a squared loss."""

from dataclasses import dataclass
from math import exp


@dataclass(frozen=True)
class Step:
    output: float
    loss: float
    gradient: float


def evaluate(weight: float) -> Step:
    """Input = 1, bias = 0, target = 1. The pre-activation equals the weight."""
    output = 1 / (1 + exp(-weight))
    error = output - 1
    slope = output * (1 - output)
    return Step(output, error**2 / 2, error * slope)


if __name__ == "__main__":
    print(" weight   output      loss      dL/dw")
    for start in (-4.0, -1.0):
        w = start
        for _ in range(5):
            step = evaluate(w)
            print(
                f"{w:7.3f}  {step.output:7.4f}  {step.loss:8.5f}  {step.gradient:9.5f}"
            )
            w -= 4 * step.gradient
        print()
