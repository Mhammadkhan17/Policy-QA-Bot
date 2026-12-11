
import pytest
from services.query import (
    AsOfResult,
    extract_as_of,
    extract_section_ref,
    family_named_in,
    looks_like_followup,
    section_matches,
)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("what was allowed as of 2023-06-15?", "2023-06-15"),
        ("as of June 15, 2023, what is the policy?", "2023-06-15"),
        ("what changed on 15 June 2023?", "2023-06-15"),
        ("what was the rule in June 2023?", "2023-06-01"),
        ("what was the rule in 2023?", "2023-12-31"),
        ("what is the rule at the end of 2023?", "2023-12-31"),
        ("what was the rule before 2024?", "2023-12-31"),
        ("what was the rule mid-2024?", "2024-07-01"),
    ],
)
def test_extract_as_of_resolves_dates(question, expected):
    result = extract_as_of(question)
    assert result.needs_llm is False
    assert result.date is not None and result.date.isoformat() == expected


def test_extract_as_of_needs_llm_for_bare_month():
    result = extract_as_of("what was the rule last month?")
    assert result.date is None
    assert result.needs_llm is True


def test_extract_as_of_no_date_words():
    result = extract_as_of("what is the remote work policy?")
    assert result == AsOfResult()


def test_extract_section_ref_article():
    assert extract_section_ref("what does Article 6 require?") == ("article", "6")
    assert extract_section_ref("what does article 12.1 require?") == ("article", "12.1")


def test_extract_section_ref_section_leading_number():
    assert extract_section_ref("what is section 3 about?") == ("section", "3")


def test_extract_section_ref_normalizes_leading_zeros():
    assert extract_section_ref("what does Article 06 require?") == ("article", "6")


def test_extract_section_ref_none():
    assert extract_section_ref("what is the remote work policy?") is None


def test_section_matches_article():
    assert section_matches("Article 6 — Receipts", ("article", "6"))
    assert not section_matches("Article 60 — Fees", ("article", "6"))
    assert not section_matches("3. Onsite days", ("article", "6"))


def test_section_matches_leading_number():
    assert section_matches("3. Onsite days", ("section", "3"))
    assert not section_matches("30. Parking", ("section", "3"))
    assert not section_matches("", ("section", "3"))


def test_section_matches_none_ref():
    assert not section_matches("Article 6 — Receipts", None)


def test_family_named_in_by_id_words():
    docs = [type("Doc", (), {"family_id": "remote-work", "title": "Remote Work Policy"})()]
    assert family_named_in("what does the remote work policy say?", docs)
    assert not family_named_in("what is the annual leave policy?", docs)


def test_family_named_in_by_title_without_suffix():
    docs = [type("Doc", (), {"family_id": "infosec", "title": "InfoSec Policy"})()]
    assert family_named_in("summarize InfoSec", docs)
    assert not family_named_in("anything else", docs)


def test_looks_like_followup_requires_history():
    assert not looks_like_followup("what about expenses?", [])


def test_looks_like_followup_detects_pronoun_and_short():
    history = [{"content": "Can I work remotely?"}]
    assert looks_like_followup("what about that?", history)
    assert looks_like_followup("and expenses?", history)
    assert not looks_like_followup(
        "What is the annual leave policy for part-time staff members?", history
    )
