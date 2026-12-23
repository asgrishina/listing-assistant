import json

from listing_assistant.retrain import GATE, find_losses

LIMITS = {("models", "transformer", "saved"): 0.01}


def metrics(value: float) -> dict:
    return {"models": {"transformer": {"saved": value}}}


def test_small_differences_pass_the_gate():
    assert find_losses(metrics(0.640), metrics(0.632), LIMITS) == []
    assert find_losses(metrics(0.640), metrics(0.700), LIMITS) == []


def test_a_worse_model_is_rejected():
    assert find_losses(metrics(0.640), metrics(0.600), LIMITS) == [
        "models.transformer.saved: 0.64 -> 0.6"
    ]


def test_gate_uses_values_that_exist_in_the_reports():
    for path, limits in GATE.items():
        with open(path) as file:
            report = json.load(file)
        assert find_losses(report, report, limits) == []
