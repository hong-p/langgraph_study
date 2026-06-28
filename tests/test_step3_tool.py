import step3_tool as s3


def test_concat_numbers_joins_as_string():
    # 더하지 않고 문자처럼 이어 붙임: 3, 2 -> "32"
    assert s3.concat_numbers.invoke({"a": 3, "b": 2}) == "32"


def test_concat_numbers_other_values():
    assert s3.concat_numbers.invoke({"a": 10, "b": 5}) == "105"
