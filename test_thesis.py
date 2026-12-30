from math import isclose

from descent import evaluate


def test_chain_rule_matches_a_numerical_derivative() -> None:
    h = 1e-5
    for w in (-4.0, -1.0, 0.0, 1.0, 4.0):
        state = evaluate(w)
        estimate = (evaluate(w + h).loss - evaluate(w - h).loss) / (2 * h)
        assert isclose(state.gradient, estimate, abs_tol=1e-9)
        assert evaluate(w - 4 * state.gradient).loss < state.loss
    assert abs(evaluate(-4).gradient) < abs(evaluate(-1).gradient)
