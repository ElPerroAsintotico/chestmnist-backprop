from math import isclose

from descent import evaluate
from figure55 import counts, report


def test_chain_rule_matches_a_numerical_derivative() -> None:
    h = 1e-5
    for w in (-4.0, -1.0, 0.0, 1.0, 4.0):
        state = evaluate(w)
        estimate = (evaluate(w + h).loss - evaluate(w - h).loss) / (2 * h)
        assert isclose(state.gradient, estimate, abs_tol=1e-9)
        assert evaluate(w - 4 * state.gradient).loss < state.loss
    assert abs(evaluate(-4).gradient) < abs(evaluate(-1).gradient)


def test_figure_55_totals_follow_the_printed_axis_labels() -> None:
    rows = list(counts())
    assert [row.label for row in rows] == [
        "Cardiomegaly",
        "Pneumothorax",
        "Pleural effusion",
        "Mass",
    ]
    assert [row.reference for row in rows] == [502, 539, 1832, 657]
    assert [row.predicted for row in rows] == [547, 712, 1771, 500]
    assert [row.correct for row in rows] == [364, 317, 1354, 307]
    assert rows[-1].precision == 307 / 500
    assert rows[-1].recall == 307 / 657
    assert rows[-1].f1 == 614 / 1157
    assert "2342/3530 = 66.35%" in report()
