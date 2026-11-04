from baselines.title_rule import names_level, predict


def test_a_full_time_title_naming_a_level_predicts_out_of_reach():
    for title in ("Senior Data Engineer", "Sr. Software Engineer", "Staff ML Engineer", "Engineering Manager", "Mgr, Analytics",
                  "Director, Analytics", "Tech Lead, Payments", "Principal Engineer"):
        assert predict(title, "full_time") is False


def test_a_full_time_title_naming_no_level_predicts_in_reach():
    for title in ("Software Engineer", "Data Engineer III", "Machine Learning Engineer 2", "Leadership Analyst"):
        assert predict(title, "full_time") is True


def test_a_new_grad_title_is_never_a_level():
    assert names_level("Software Engineer, New Grad - Staff Platform") is False


def test_member_of_technical_staff_names_no_level():
    assert predict("Member of the Technical Staff, ML", "full_time") is True
    assert predict("Senior Member of Technical Staff", "full_time") is False


def test_a_title_open_at_a_lower_level_predicts_in_reach():
    for title in ("Engineer/Senior Engineer", "Software Engineer (SE / Sr SE)", "Engineer - Mid/Senior/Lead",
                  "Junior/Senior AI Engineer"):
        assert predict(title, "full_time") is True


def test_two_senior_levels_joined_by_a_slash_predict_out_of_reach():
    assert predict("Senior/Staff Software Engineer", "full_time") is False
    assert predict("Sr./Senior Data Engineer", "full_time") is False


def test_an_internship_title_asking_for_a_phd_alone_predicts_out_of_reach():
    assert predict("PhD Software Engineering Intern", "internship") is False
    assert predict("Research Scientist Intern", "internship") is False


def test_an_internship_title_naming_another_degree_beside_a_phd_predicts_in_reach():
    assert predict("MS/PhD Machine Learning Intern", "internship") is True


def test_the_senior_rule_does_not_apply_to_an_internship():
    assert predict("Senior Software Engineering Intern", "internship") is True
