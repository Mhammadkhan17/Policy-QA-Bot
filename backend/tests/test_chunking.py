import pytest
from services.chunking import (
    HARD_MAX,
    HARD_MIN,
    TARGET_MAX,
    TARGET_MIN,
    chunk_document,
    count_tokens,
)
from services.errors import IngestionError
from services.manifest import find_doc_file
from services.parsing import Section, parse_document


@pytest.fixture(scope="session")
def chunked_by_doc(all_manifest_docs, data_dir):
    result = {}
    for meta in all_manifest_docs:
        sections = parse_document(find_doc_file(data_dir, meta.doc_id))
        result[meta.doc_id] = chunk_document(meta.doc_id, sections)
    return result


def test_all_chunks_within_hard_bounds(chunked_by_doc):
    for doc_id, chunks in chunked_by_doc.items():
        for chunk in chunks:
            tokens = count_tokens(chunk.text)
            assert HARD_MIN <= tokens <= HARD_MAX, f"{doc_id}#{chunk.chunk_index}: {tokens} tokens"


def test_chunk_sizes_cluster_around_target(chunked_by_doc):
    all_tokens = sorted(
        count_tokens(c.text) for chunks in chunked_by_doc.values() for c in chunks
    )
    median = all_tokens[len(all_tokens) // 2]
    within = [t for t in all_tokens if TARGET_MIN <= t <= TARGET_MAX]
    assert 250 <= median <= 400, f"median {median} drifted from target {TARGET_MIN}-{TARGET_MAX}"
    assert len(within) >= len(all_tokens) // 4


def test_chunk_text_starts_with_title_and_breadcrumbs(chunked_by_doc, all_manifest_docs):
    titles = {m.doc_id: m.title for m in all_manifest_docs}
    for doc_id, chunks in chunked_by_doc.items():
        for chunk in chunks:
            assert chunk.text.startswith(titles[doc_id]), f"{doc_id}#{chunk.chunk_index} missing title breadcrumb"


def test_chunk_section_is_meaningful(chunked_by_doc):
    for doc_id, chunks in chunked_by_doc.items():
        for chunk in chunks:
            assert chunk.section, f"{doc_id}#{chunk.chunk_index} has empty section"


def test_chunk_indices_are_sequential(chunked_by_doc):
    for chunks in chunked_by_doc.values():
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunking_is_deterministic(all_manifest_docs, data_dir):
    meta = next(m for m in all_manifest_docs if m.doc_id == "expenses")
    sections = parse_document(find_doc_file(data_dir, meta.doc_id))
    first = chunk_document(meta.doc_id, sections)
    second = chunk_document(meta.doc_id, sections)
    assert [c.text for c in first] == [c.text for c in second]


def test_total_corpus_size_is_sane(chunked_by_doc):
    total = sum(len(c) for c in chunked_by_doc.values())
    assert total >= 20


def test_unsplittable_text_fails_loudly():
    wall = Section(level=2, heading="Wall", heading_path=["Doc", "Wall"], text="x" * 4000)
    with pytest.raises(IngestionError, match="unsplittable"):
        chunk_document("doc", [wall])


def test_tiny_document_fails_loudly():
    tiny = Section(level=2, heading="Short", heading_path=["Doc", "Short"], text="Too short to chunk.")
    with pytest.raises(IngestionError, match="outside"):
        chunk_document("doc", [tiny])
