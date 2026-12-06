import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

CONTRACTS = Path(__file__).parent.parent / "contracts"
SCHEMAS = {p.name: json.loads(p.read_text()) for p in CONTRACTS.glob("*.schema.json")}
REGISTRY = Registry().with_resources(
    (name, Resource.from_contents(schema)) for name, schema in SCHEMAS.items()
)


def validator(file, definition=None):
    schema = SCHEMAS[file]
    if definition is not None:
        schema = {"$ref": f"{file}#/$defs/{definition}"}
    return Draft202012Validator(schema, registry=REGISTRY, format_checker=Draft202012Validator.FORMAT_CHECKER)


TARGETS = [
    ("chunk.schema.json", None),
    ("retrieve.schema.json", "request"),
    ("retrieve.schema.json", "response"),
    ("generate.schema.json", "request"),
    ("generate.schema.json", "response"),
]


def examples(file, definition):
    schema = SCHEMAS[file]
    return (schema["$defs"][definition] if definition else schema)["examples"]


@pytest.mark.parametrize("schema", SCHEMAS.values(), ids=SCHEMAS.keys())
def test_schemas_are_valid(schema):
    Draft202012Validator.check_schema(schema)


@pytest.mark.parametrize(("file", "definition"), TARGETS)
def test_examples_validate(file, definition):
    for example in examples(file, definition):
        validator(file, definition).validate(example)


def test_chunk_rejects_bad_records():
    v = validator("chunk.schema.json")
    good = examples("chunk.schema.json", None)[0]
    for field, bad in [("commit_sha", "main"), ("kind", "image"), ("start_line", 0), ("extra", 1)]:
        record = copy.deepcopy(good)
        record[field] = bad
        assert not v.is_valid(record), field
    missing = copy.deepcopy(good)
    del missing["source_url"]
    assert not v.is_valid(missing)


def test_stage_examples_end_at_the_retrieve_contract():
    documented = json.loads((CONTRACTS / "examples.json").read_text())
    response = documented["retrieve_response"]
    validator("retrieve.schema.json", "response").validate(response)
    assert response == examples("retrieve.schema.json", "response")[0]
    scores = dict(
        zip(
            documented["reranking"]["chunk_ids_in_fusion_order"],
            documented["reranking"]["yes_probability"],
            strict=True,
        )
    )
    assert [hit["score"] for hit in response["results"]] == [scores[hit["chunk"]["id"]] for hit in response["results"]]
    for hit in documented["ranking"]["rrf"]:
        score = 1 / (60 + hit["bm25_rank"])
        if hit["cosine_rank"] is not None:
            score += 1 / (60 + hit["cosine_rank"])
        assert hit["score"] == pytest.approx(score, abs=1e-6)


def test_sample_chunks_match_schema():
    v = validator("chunk.schema.json")
    lines = (CONTRACTS.parent / "samples" / "chunks.jsonl").read_text().splitlines()
    assert len(lines) == 100
    for line in lines:
        v.validate(json.loads(line))
