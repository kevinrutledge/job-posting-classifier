from encoder.floor_check import EXPECTED_IN_REACH_UP_TO, raise_floors, stated_floors, templates


class TestTemplates:
    def test_each_floor_is_labeled_by_the_policy(self):
        """The classify prompt puts a stated floor of five years or fewer in range, and a posting naming no years."""
        cases = templates()
        assert {case["floor"] for case in cases} == {None, *range(11)}
        for case in cases:
            assert case["expected"] == (case["floor"] is None or case["floor"] <= EXPECTED_IN_REACH_UP_TO)

    def test_a_template_states_its_floor_in_the_text(self):
        case = next(c for c in templates() if c["floor"] == 7)
        assert "7" in case["row"]["description"]


class TestFloors:
    def test_a_floor_beside_experience_is_found(self):
        text = "Requirements: 3+ years of professional experience in Python. Benefits: 401k."
        assert stated_floors(text) == [3]

    def test_a_number_not_about_experience_is_left(self):
        assert stated_floors("Founded 25 years ago, we have 401 employees and 3 offices.") == []

    def test_raising_adds_to_every_floor_and_nothing_else(self):
        text = "At least 2 years of experience with Go, and 4+ years of experience overall. Team of 12."
        assert raise_floors(text, 5) == "At least 7 years of experience with Go, and 9+ years of experience overall. Team of 12."

    def test_an_experience_phrase_before_the_number_counts(self):
        assert stated_floors("Experience: minimum 4 years building APIs.") == [4]
