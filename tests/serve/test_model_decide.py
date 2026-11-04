from serve.model import decide


def test_the_cascade_decides_from_the_two_thresholds():
    assert decide(0.96, 0.03, 0.95) == "in_reach"
    assert decide(0.02, 0.03, 0.95) == "out_of_reach"
    assert decide(0.5, 0.03, 0.95) == "defer"
