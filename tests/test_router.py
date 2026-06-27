import step4_branch as s4


def test_route_to_calc_when_digits_and_op():
    assert s4.needs_calc("3 + 4 알려줘") == "calc"


def test_route_to_answer_when_no_math():
    assert s4.needs_calc("오늘 기분이 어때?") == "answer"
