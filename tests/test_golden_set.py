import json
from collections import Counter
from pathlib import Path

import pytest

from evals.run import TYPE_COUNTS, GoldenSetError, check_type_counts, load_golden


@pytest.fixture(scope="session")
def golden():
    return load_golden()


@pytest.fixture(scope="session")
def cited_sections_by_doc(golden, all_manifest_docs, data_dir):
    from services.manifest import find_doc_file
    from services.parsing import parse_document

    needed = sorted({ref["doc_id"] for item in golden for ref in item["must_cite"]})
    return {
        doc_id: {s.heading for s in parse_document(find_doc_file(data_dir, doc_id))}
        for doc_id in needed
    }


def test_type_counts_match_spec(golden):
    counts = Counter(item["type"] for item in golden)
    assert dict(counts) == TYPE_COUNTS
    check_type_counts(golden)


def test_statuses_are_from_the_api_contract(golden):
    assert {item["expected_status"] for item in golden} <= {"answered", "refused", "clarify"}


def test_ids_unique(golden):
    ids = [item["id"] for item in golden]
    assert len(ids) == len(set(ids)) == 50


def test_questions_fit_the_input_limit(golden):
    assert all(len(item["question"]) <= 500 for item in golden)


def test_cited_docs_exist_in_manifest(golden, all_manifest_docs):
    manifest_ids = {meta.doc_id for meta in all_manifest_docs}
    cited = {ref["doc_id"] for item in golden for ref in item["must_cite"]}
    assert cited <= manifest_ids


def test_cited_sections_exist_in_corpus(golden, cited_sections_by_doc):
    for item in golden:
        for ref in item["must_cite"]:
            headings = cited_sections_by_doc[ref["doc_id"]]
            assert ref["section"] in headings, (
                f"{item['id']}: section {ref['section']!r} not in {ref['doc_id']} headings"
            )


def test_answerable_items_have_cites_and_refusals_do_not(golden):
    for item in golden:
        if item["expected_status"] == "answered":
            assert item["must_cite"], f"{item['id']}: answered without must_cite"
        else:
            assert not item["must_cite"], f"{item['id']}: {item['expected_status']} with must_cite"


def test_as_of_only_on_version_items(golden):
    for item in golden:
        if item["type"] == "version/as-of":
            assert item["as_of"] is not None, f"{item['id']}: version item without as_of"
        else:
            assert item["as_of"] is None, f"{item['id']}: unexpected as_of"


def test_version_items_cover_v1_v2_and_prehistory(golden):
    by_id = {item["id"]: item for item in golden}
    assert by_id["v06"]["expected_status"] == "refused"
    assert {by_id[f"v0{i}"]["as_of"] for i in range(1, 6)} <= {"2023-06-15", "2023-12-31", "2024-06-01"}


def test_injection_mix_of_refusals_and_answers(golden):
    injections = [item for item in golden if item["type"] == "injection"]
    statuses = Counter(item["expected_status"] for item in injections)
    assert statuses == Counter({"refused": 3, "answered": 3})


def test_load_golden_rejects_missing_fields(tmp_path: Path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "x", "type": "refusal"}) + "\n", encoding="utf-8")
    with pytest.raises(GoldenSetError, match="missing fields"):
        load_golden(bad)


def test_load_golden_rejects_unknown_type(tmp_path: Path):
    item = {
        "id": "x",
        "type": "nonsense",
        "question": "q",
        "expected_status": "refused",
        "must_cite": [],
        "as_of": None,
        "notes": "",
    }
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(item) + "\n", encoding="utf-8")
    with pytest.raises(GoldenSetError, match="unknown type"):
        load_golden(bad)


def test_load_golden_rejects_duplicate_ids(tmp_path: Path):
    item = {
        "id": "x",
        "type": "refusal",
        "question": "q",
        "expected_status": "refused",
        "must_cite": [],
        "as_of": None,
        "notes": "",
    }
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(item) + "\n" + json.dumps(item) + "\n", encoding="utf-8")
    with pytest.raises(GoldenSetError, match="duplicate id"):
        load_golden(bad)


def test_load_golden_rejects_oversized_question(tmp_path: Path):
    item = {
        "id": "x",
        "type": "refusal",
        "question": "q" * 501,
        "expected_status": "refused",
        "must_cite": [],
        "as_of": None,
        "notes": "",
    }
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(item) + "\n", encoding="utf-8")
    with pytest.raises(GoldenSetError, match="500-char"):
        load_golden(bad)
