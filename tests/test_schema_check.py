import pytest

from mongo_query_lm.generator import format_filter, generate_queries
from mongo_query_lm.schema_check import find_schema_problem

QUERY_COUNT = 500
SEED = 0


def test_every_generated_filter_fits_the_schema() -> None:
    for query in generate_queries(QUERY_COUNT, SEED):
        assert find_schema_problem(format_filter(query["filter"])) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"age": 30', "not JSON"),
        ("[1, 2]", "not an object"),
        ("{}", "empty filter"),
        ('{"age": 30, "age": 40}', "repeated key: 'age'"),
        ('{"colour": "red"}', "unknown or mixed fields"),
        ('{"age": 30, "price": {"$gt": 5}}', "unknown or mixed fields"),
        ('{"age": "thirty"}', "wrong type: age must be integer"),
        ('{"age": 30.5}', "wrong type: age must be integer"),
        ('{"is_gift": 1}', "wrong type: is_gift must be boolean"),
        ('{"city": "Paris"}', "value not allowed: 'Paris' for city"),
        ('{"rating": {"$gte": 9}}', "out of range: rating 9"),
        ('{"stock": {"$gtx": 5}}', "unknown operator: $gtx"),
        ('{"city": {"$in": "Ankara"}}', "bad $in"),
        ('{"$or": {"age": 30}}', "bad $or"),
        ('{"$or": [{"age": 30}, {"status": "pending"}]}', "unknown or mixed fields"),
    ],
)
def test_problem_is_named(text: str, expected: str) -> None:
    problem = find_schema_problem(text)
    assert problem is not None
    assert problem.startswith(expected)


def test_or_branches_and_decimal_ints_fit() -> None:
    assert find_schema_problem('{"$or": [{"age": 30}, {"city": "Izmir"}]}') is None
    assert find_schema_problem('{"total": {"$gte": 100}}') is None
