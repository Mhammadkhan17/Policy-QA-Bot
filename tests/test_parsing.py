from pathlib import Path

import pytest
from services.errors import IngestionError
from services.manifest import find_doc_file
from services.parsing import parse_document


@pytest.fixture(scope="session")
def parsed_by_doc(all_manifest_docs, data_dir):
    return {meta.doc_id: parse_document(find_doc_file(data_dir, meta.doc_id)) for meta in all_manifest_docs}


def test_every_document_parses_to_sections(parsed_by_doc, all_manifest_docs):
    assert set(parsed_by_doc) == {m.doc_id for m in all_manifest_docs}
    for doc_id, sections in parsed_by_doc.items():
        assert sections, f"{doc_id} produced no sections"
        assert all(s.text.strip() for s in sections), f"{doc_id} has an empty section"


def test_heading_paths_include_document_title(parsed_by_doc):
    for doc_id, sections in parsed_by_doc.items():
        for section in sections:
            assert section.heading_path, f"{doc_id}: section without heading path"
            assert section.heading_path[0], f"{doc_id}: heading path without title"


def test_markdown_doc_has_nested_headings(parsed_by_doc):
    remote = parsed_by_doc["remote-work-v1"]
    assert remote[0].level == 1
    assert any(s.level == 2 for s in remote)
    accrual = next(s for s in parsed_by_doc["sick-leave"] if s.heading.startswith("1."))
    assert accrual.heading_path == ["Sick Leave Policy", "1. Accrual"]


def test_docx_headings_detected(parsed_by_doc):
    annual = parsed_by_doc["annual-leave"]
    assert len(annual) >= 6
    assert annual[0].heading == "Annual Leave Policy"
    assert any(s.heading.startswith("4.") for s in annual)


def test_pdf_headings_detected(parsed_by_doc):
    infosec = parsed_by_doc["infosec"]
    assert len(infosec) >= 8
    assert infosec[0].heading == "Information Security Policy"
    assert any("incident" in s.heading.lower() for s in infosec)


def test_parsed_title_matches_manifest(parsed_by_doc, all_manifest_docs):
    for meta in all_manifest_docs:
        first = parsed_by_doc[meta.doc_id][0]
        assert first.level == 1, f"{meta.doc_id}: first section is not the title"
        assert first.heading == meta.title, f"{meta.doc_id}: parsed H1 {first.heading!r} != manifest title {meta.title!r}"


def test_unsupported_extension_raises(tmp_path: Path):
    bad = tmp_path / "x.txt"
    bad.write_text("hello", encoding="utf-8")
    with pytest.raises(IngestionError, match="unsupported"):
        parse_document(bad)
