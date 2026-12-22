import numpy as np

from listing_assistant.evaluate_image import confidence_limit


def test_limit_accepts_as_many_answers_as_the_target_permits():
    confidence = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    correct = np.array([True, True, True, False, False])
    assert confidence_limit(confidence, correct, 0.75) == 0.6
    assert confidence_limit(confidence, correct, 1.0) == 0.7


def test_limit_rejects_all_when_the_target_is_out_of_reach():
    assert confidence_limit(np.array([0.9]), np.array([False]), 0.9) == 1.0
