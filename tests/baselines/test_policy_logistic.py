import numpy as np

from baselines.policy_logistic import CAP, FLAGS, fit, floor_curve, policy_features, rise_intervals, rises


def row(title, description, label=True):
    return {"job_url": title + description, "title": title, "description": description, "lane": "full_time",
            "label": label}


class TestFeatures:
    def test_the_floor_is_the_largest_count_stated_beside_experience(self):
        features = policy_features(row("Software Engineer", "2 years of Go experience, 4+ years of experience overall."))
        assert features[0] == 4
        assert dict(zip(FLAGS, features[1:], strict=True))["no_floor"] == 0

    def test_a_posting_stating_no_floor_is_flagged(self):
        features = policy_features(row("Software Engineer", "Write tests and ship services."))
        assert features[0] == 0
        assert dict(zip(FLAGS, features[1:], strict=True))["no_floor"] == 1

    def test_a_floor_over_the_cap_is_capped(self):
        assert policy_features(row("Engineer", "14 years of experience required."))[0] == CAP

    def test_each_flag_reads_its_term(self):
        flags = dict(zip(FLAGS, policy_features(row("Senior Engineer", "Master's degree. Work with senior staff. "
                                                                          "New grads welcome."))[1:], strict=True))
        assert flags == {"no_floor": 1, "title_level": 1, "body_senior": 1, "graduate_degree": 1, "new_grad": 1}


class TestRises:
    def test_each_run_from_a_minimum_to_the_next_maximum(self):
        assert rises([0.0, 0.3, 0.4, 0.1, -1.0, -2.0, -1.5, -1.2]) == [(0, 2), (5, 7)]

    def test_a_curve_that_never_rises_has_none(self):
        assert rises([0.0, 0.0, -1.0, -3.0]) == []


def falling_rows():
    """Postings whose share in reach falls with the stated floor, the policy's direction."""
    rng = np.random.default_rng(0)
    rows = []
    for floor in range(11):
        for index in range(40):
            rows.append(row(f"Engineer {floor}-{index}", f"{floor}+ years of experience.",
                            bool(rng.random() < (0.9 if floor <= 5 else 0.1))))
    return rows


def test_a_floor_falling_in_the_labels_falls_in_the_curve():
    curve = floor_curve(fit(falling_rows()))
    assert curve[8] < curve[5] - 1


def test_a_rise_the_data_does_not_support_has_an_interval_reaching_zero():
    rows = falling_rows()
    model = fit(rows)
    features = np.array([policy_features(r) for r in rows])
    labels = np.array([r["label"] for r in rows])
    knots = np.unique(np.quantile(features[:, 0], np.linspace(0, 1, 5))).reshape(-1, 1)
    intervals = rise_intervals(features, labels, list(range(len(rows))), knots, [(0, 2)], resamples=50)
    assert intervals[0]["low"] <= 0 <= intervals[0]["high"]
    assert floor_curve(model)[0] == 0
