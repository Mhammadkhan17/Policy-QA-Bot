from datetime import date
from pathlib import Path

import pytest
from services.errors import IngestionError
from services.manifest import find_doc_file, load_manifest, valid_doc_ids


def test_manifest_loads_eleven_documents(all_manifest_docs):
    assert len(all_manifest_docs) == 11
    doc_ids = [d.doc_id for d in all_manifest_docs]
    assert len(set(doc_ids)) == len(doc_ids)
    assert {d.family_id for d in all_manifest_docs} == {
        "remote-work",
        "annual-leave",
        "sick-leave",
        "parental-leave",
        "expenses",
        "travel",
        "code-of-conduct",
        "infosec",
        "onboarding",
        "equipment",
    }


def test_every_manifest_entry_has_exactly_one_file(all_manifest_docs, data_dir):
    for meta in all_manifest_docs:
        path = find_doc_file(data_dir, meta.doc_id)
        assert path.exists()


def test_remote_work_family_has_two_versions(all_manifest_docs):
    versions = sorted(d.version for d in all_manifest_docs if d.family_id == "remote-work")
    assert versions == [1, 2]


def test_valid_doc_ids_default_picks_newest_per_family(all_manifest_docs):
    ids = valid_doc_ids(all_manifest_docs)
    assert len(ids) == 10
    assert "remote-work-v2" in ids
    assert "remote-work-v1" not in ids
    assert {"annual-leave", "expenses", "equipment"} <= ids


def test_valid_doc_ids_as_of_2023_resolves_versions_and_drops_future(all_manifest_docs):
    ids = valid_doc_ids(all_manifest_docs, as_of=date(2023, 6, 1))
    assert ids == {
        "remote-work-v1",
        "annual-leave",
        "sick-leave",
        "code-of-conduct",
        "onboarding",
    }
    assert "remote-work-v2" not in ids
    assert "expenses" not in ids


def test_valid_doc_ids_as_of_before_all_families_is_empty(all_manifest_docs):
    assert valid_doc_ids(all_manifest_docs, as_of=date(2021, 1, 1)) == set()


def test_missing_file_raises(tmp_path: Path):
    with pytest.raises(IngestionError, match="no corpus file"):
        find_doc_file(tmp_path, "ghost-doc")


def test_bad_manifest_raises(tmp_path: Path):
    bad = tmp_path / "manifest.yaml"
    bad.write_text("- doc_id: x\n", encoding="utf-8")
    with pytest.raises(IngestionError, match="missing fields"):
        load_manifest(bad)
