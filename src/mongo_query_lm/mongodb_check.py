"""Run generated filters on a real MongoDB and measure how many of them really work."""

import json
import random
import time
from collections import Counter
from dataclasses import dataclass

from pymongo import MongoClient
from pymongo.database import Database
from pymongo.errors import OperationFailure, ServerSelectionTimeoutError

from mongo_query_lm.attention import generate_attention_queries
from mongo_query_lm.bigram import GENERATED_QUERY_COUNT, SAMPLING_SEED
from mongo_query_lm.generator import pick_value
from mongo_query_lm.metrics import is_valid_json_object
from mongo_query_lm.schema import SCHEMA
from mongo_query_lm.schema_check import (
    SchemaProblem,
    collect_field_conditions,
    find_collection,
    find_schema_problem,
)
from mongo_query_lm.split import load_split_texts
from mongo_query_lm.tokenizer import CharTokenizer
from mongo_query_lm.transformer import load_checkpoint

MONGODB_URI = "mongodb://localhost:27017"
DATABASE_NAME = "mongo_query_lm"
SERVER_TIMEOUT_MILLISECONDS = 2_000
DOCUMENTS_PER_COLLECTION = 500
DOCUMENT_SEED = 99
EXAMPLES_PER_RESULT = 3


@dataclass
class QueryReport:
    """Counts for one set of filters, each step stricter than the one before."""

    total: int
    valid_json: int = 0
    accepted: int = 0
    schema_valid: int = 0
    returns_documents: int = 0


def connect_to_mongodb() -> Database:
    client = MongoClient(
        MONGODB_URI, serverSelectionTimeoutMS=SERVER_TIMEOUT_MILLISECONDS
    )
    try:
        client.admin.command("ping")
    except ServerSelectionTimeoutError as error:
        raise RuntimeError(
            f"No MongoDB at {MONGODB_URI}. Start one with: "
            "docker run -d --name mongo-query-lm -p 27017:27017 mongo:8.0"
        ) from error
    return client[DATABASE_NAME]


def seed_database(database: Database, seed: int) -> None:
    """Replace every collection with fresh synthetic documents drawn from the schema."""
    rng = random.Random(seed)
    for collection, fields in SCHEMA.items():
        documents = [
            {field.name: pick_value(field, rng) for field in fields}
            for _ in range(DOCUMENTS_PER_COLLECTION)
        ]
        database[collection].drop()
        database[collection].insert_many(documents)


def count_matches(database: Database, text: str) -> int | None:
    """How many documents the filter matches, or None if MongoDB rejects it."""
    query_filter = json.loads(text)
    try:
        pairs = collect_field_conditions(query_filter)
        collection = find_collection([name for name, _ in pairs])
    except SchemaProblem:
        # MongoDB checks operators the same way in any collection.
        collection = next(iter(SCHEMA))
    try:
        return database[collection].count_documents(query_filter)
    except OperationFailure:
        return None


def measure_filters(database: Database, texts: list[str]) -> QueryReport:
    report = QueryReport(total=len(texts))
    for text in texts:
        if not is_valid_json_object(text):
            continue
        report.valid_json += 1
        match_count = count_matches(database, text)
        if match_count is None:
            continue
        report.accepted += 1
        if find_schema_problem(text) is None:
            report.schema_valid += 1
            report.returns_documents += match_count > 0
    return report


def print_report_row(name: str, report: QueryReport) -> None:
    cells = (
        report.valid_json,
        report.accepted,
        report.schema_valid,
        report.returns_documents,
    )
    print(
        f"  {name:<18}" + "".join(f"{count / report.total:>14.1%}" for count in cells)
    )


def print_rejected_examples(database: Database, texts: list[str]) -> None:
    valid = [text for text in texts if is_valid_json_object(text)]
    rejected = [text for text in valid if count_matches(database, text) is None]
    print(f"\nRejected by MongoDB ({len(rejected)}), first {EXAMPLES_PER_RESULT}:")
    for text in rejected[:EXAMPLES_PER_RESULT]:
        print(f"  {text}")


def print_schema_problems(texts: list[str]) -> None:
    """Schema problems grouped by kind, each with one example filter."""
    valid = [text for text in texts if is_valid_json_object(text)]
    kinds: Counter[str] = Counter()
    example_by_kind = {}
    for text in valid:
        problem = find_schema_problem(text)
        if problem is not None:
            kind = problem.split(":")[0]
            kinds[kind] += 1
            example_by_kind.setdefault(kind, text)
    print(f"\nWhy {kinds.total()} filters do not fit the schema:")
    for kind, count in kinds.most_common():
        print(f"  {count:>4}  {kind}")
        print(f"        e.g. {example_by_kind[kind]}")


def main() -> None:
    database = connect_to_mongodb()
    seed_database(database, DOCUMENT_SEED)
    counts = {name: database[name].count_documents({}) for name in SCHEMA}
    print(f"Seeded {DATABASE_NAME} with {counts} (seed {DOCUMENT_SEED})")

    train_texts, _ = load_split_texts()
    tokenizer = CharTokenizer(train_texts)
    model = load_checkpoint(tokenizer.vocabulary_size)
    start = time.perf_counter()
    generated = generate_attention_queries(
        model, tokenizer, GENERATED_QUERY_COUNT, SAMPLING_SEED
    )
    print(f"Generated {len(generated)} filters in {time.perf_counter() - start:.0f} s")

    print(
        f"\n  {'filters':<18}{'valid JSON':>14}{'MongoDB OK':>14}"
        f"{'fits schema':>14}{'finds docs':>14}"
    )
    print_report_row("training data", measure_filters(database, train_texts))
    print_report_row("transformer", measure_filters(database, generated))
    print_rejected_examples(database, generated)
    print_schema_problems(generated)


if __name__ == "__main__":
    main()
