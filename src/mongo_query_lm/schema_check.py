"""Does a generated filter fit our schema: real fields, one collection, right value types?"""

import json

from mongo_query_lm.schema import SCHEMA, Field, FieldKind

ALLOWED_OPERATORS = ("$ne", "$in", "$gt", "$gte", "$lt", "$lte")
FIELD_BY_NAME = {
    (collection, field.name): field
    for collection, fields in SCHEMA.items()
    for field in fields
}


class SchemaProblem(Exception):
    """Why a filter does not fit the schema, as "kind: detail"."""

    def __init__(self, kind: str, detail: str) -> None:
        super().__init__(f"{kind}: {detail}")


def reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    # json.loads silently keeps the last of two equal keys; we want to see them.
    keys = [key for key, _ in pairs]
    for key in keys:
        if keys.count(key) > 1:
            raise SchemaProblem("repeated key", repr(key))
    return dict(pairs)


def parse_filter(text: str) -> dict:
    try:
        parsed = json.loads(text, object_pairs_hook=reject_duplicate_keys)
    except json.JSONDecodeError as error:
        raise SchemaProblem("not JSON", text) from error
    if not isinstance(parsed, dict):
        raise SchemaProblem("not an object", text)
    return parsed


def collect_field_conditions(query_filter: dict) -> list[tuple[str, object]]:
    """Every (field name, condition) pair, looking inside $or branches."""
    pairs = []
    for key, condition in query_filter.items():
        if key != "$or":
            pairs.append((key, condition))
            continue
        if not isinstance(condition, list) or not condition:
            raise SchemaProblem("bad $or", "needs a non-empty list")
        for branch in condition:
            if not isinstance(branch, dict):
                raise SchemaProblem("bad $or", "branch is not an object")
            pairs.extend(collect_field_conditions(branch))
    return pairs


def find_collection(field_names: list[str]) -> str:
    for collection in SCHEMA:
        if all((collection, name) in FIELD_BY_NAME for name in field_names):
            return collection
    raise SchemaProblem("unknown or mixed fields", str(sorted(set(field_names))))


def check_value(field: Field, value: object) -> None:
    is_number = isinstance(value, int | float) and not isinstance(value, bool)
    if field.kind is FieldKind.BOOLEAN:
        is_right_type = isinstance(value, bool)
    elif field.kind is FieldKind.STRING:
        is_right_type = isinstance(value, str)
    elif field.kind is FieldKind.INTEGER:
        is_right_type = is_number and isinstance(value, int)
    else:
        is_right_type = is_number
    if not is_right_type:
        raise SchemaProblem(
            "wrong type", f"{field.name} must be {field.kind}, got {value!r}"
        )
    if field.choices and value not in field.choices:
        raise SchemaProblem("value not allowed", f"{value!r} for {field.name}")
    if is_number and not field.minimum <= value <= field.maximum:
        raise SchemaProblem("out of range", f"{field.name} {value}")


def check_condition(field: Field, condition: object) -> None:
    if not isinstance(condition, dict):
        check_value(field, condition)
        return
    if not condition:
        raise SchemaProblem("empty condition", field.name)
    for operator, operand in condition.items():
        if operator not in ALLOWED_OPERATORS:
            raise SchemaProblem("unknown operator", operator)
        if operator != "$in":
            check_value(field, operand)
            continue
        if not isinstance(operand, list) or not operand:
            raise SchemaProblem("bad $in", "needs a non-empty list")
        for item in operand:
            check_value(field, item)


def find_schema_problem(text: str) -> str | None:
    """None if the filter fits the schema, otherwise the first problem found."""
    try:
        pairs = collect_field_conditions(parse_filter(text))
        if not pairs:
            raise SchemaProblem("empty filter", text)
        collection = find_collection([name for name, _ in pairs])
        for name, condition in pairs:
            check_condition(FIELD_BY_NAME[(collection, name)], condition)
    except SchemaProblem as problem:
        return str(problem)
    return None
