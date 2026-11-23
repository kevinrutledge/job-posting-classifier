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

    def test_a_range_states_its_lower_end_as_the_floor(self):
        """A range's floor is its lower end, so 5-12+ years is a five-year floor, not twelve."""
        assert stated_floors("Production ML at Scale: 5-12+ years of experience delivering ML.") == [5]
        assert stated_floors("3 to 5 years of experience with SQL.") == [3]
        assert stated_floors("2\u20134 yrs of experience.") == [2]

    def test_raising_a_range_raises_both_ends(self):
        assert raise_floors("3-5 years of experience in Go.", 5) == "8-10 years of experience in Go."

    def test_a_count_over_fifteen_years_is_not_a_floor(self):
        """Over 15 the counts in train are a company's age or a legal age, not a requirement."""
        assert stated_floors("For more than 25 years of experience serving clients, we have grown.") == []
        assert stated_floors("Are 18 years of age or older. Experience with Python.") == []
        assert stated_floors("12+ years of experience in programming.") == [12]

    def test_the_years_a_degree_is_equivalent_to_are_not_the_floor(self):
        """The years named as a degree's equivalent are the path without the degree, not the floor with it."""
        text = "Bachelor's degree or equivalent (minimum 12 years) work experience. 3+ years of experience with React."
        assert stated_floors(text) == [3]
