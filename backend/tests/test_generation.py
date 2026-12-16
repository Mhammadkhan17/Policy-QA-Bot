import json

from services.generation import (
    REFUSAL_TEXT,
    build_context_blocks,
    build_messages,
    clarify_template,
    parse_claims,
    select_claims,
    select_context_blocks,
    verify_claims,
)
from services.retrieval import HybridHit


def _hit(cid: str = "doc#000", text: str = "Employees may work remotely.") -> HybridHit:
    return HybridHit(
        chunk_id=cid,
        doc_id="doc",
        family_id="remote",
        section="1.0",
        score=0.5,
        dense_score=0.5,
        payload={
            "chunk_id": cid,
            "doc_id": "doc",
            "title": "Remote Work Policy",
            "version": 2,
            "effective_date": "2024-01-15",
            "section": "1.0",
            "page": None,
            "text": text,
        },
    )


def test_build_context_blocks_from_hits() -> None:
    blocks = build_context_blocks([_hit()])
    assert blocks[0]["index"] == 1
    assert blocks[0]["title"] == "Remote Work Policy"
    assert blocks[0]["text"].startswith("Employees")


def test_build_context_blocks_splits_embedded_sections() -> None:
    hit = _hit(
        text=(
            "Remote Work Policy > 1. Scope\n\nScope text.\n\n"
            "Remote Work Policy > 2. Eligibility\n\nEligibility text."
        )
    )
    blocks = build_context_blocks([hit])
    assert [b["index"] for b in blocks] == [1, 2]
    assert [b["section"] for b in blocks] == ["1. Scope", "2. Eligibility"]
    assert blocks[0]["chunk_id"] == blocks[1]["chunk_id"] == "doc#000"


def test_build_messages_includes_feedback() -> None:
    blocks = build_context_blocks([_hit()])
    msgs = build_messages("q?", blocks, feedback="cite 9")
    assert "cite 9" in msgs[1]["content"]
    assert "Return JSON only" in msgs[1]["content"]
    assert "Name a policy only when you cite a block from that policy" in msgs[0]["content"]


def test_build_messages_makes_named_document_feedback_actionable() -> None:
    blocks = build_context_blocks([_hit()])
    msgs = build_messages(
        "q?",
        blocks,
        feedback="claim mentions remote work policy but does not cite that document",
    )
    assert "remove the policy name" in msgs[1]["content"]


def test_parse_claims_json_and_fence() -> None:
    payload = {"claims": [{"text": "ok", "cite": [1]}]}
    assert parse_claims(json.dumps(payload)) == payload["claims"]
    fenced = f"```json\n{json.dumps(payload)}\n```"
    assert parse_claims(fenced) == payload["claims"]


def test_parse_claims_rejects_bad_shapes() -> None:
    import pytest

    with pytest.raises(ValueError):
        parse_claims("not json")
    with pytest.raises(TypeError):
        parse_claims(json.dumps({"claims": "nope"}))


def test_verify_claims_ok() -> None:
    blocks = build_context_blocks([_hit(text="Policy caps reimbursements at 500.")])
    claims = [{"text": "Reimbursements cap at 500.", "cite": [1]}]
    result = verify_claims(claims, blocks)
    assert result.ok
    assert result.answer == "Reimbursements cap at 500."
    assert result.citations[0].chunk_id == "doc#000"


def test_verify_claims_allows_numbers_from_block_metadata() -> None:
    blocks = build_context_blocks([_hit(text="Policy caps reimbursements at 500.")])
    claims = [{"text": "Effective 2024-01-15, the cap is 500.", "cite": [1]}]
    result = verify_claims(claims, blocks)
    assert result.ok


def test_verify_claims_allows_numbers_from_question() -> None:
    blocks = build_context_blocks([_hit(text="Policy caps reimbursements at 500.")])
    claims = [{"text": "The 700 claim exceeds the 500 cap.", "cite": [1]}]
    assert verify_claims(claims, blocks, question="Is 700 reimbursable?").ok
    assert not verify_claims(claims, blocks).ok


def test_verify_claims_requires_citation_for_named_document() -> None:
    blocks = build_context_blocks(
        [
            _policy_hit("equipment#002", "equipment", "Equipment Policy", "2. Stipend", "Stipend is 500."),
            _policy_hit("expenses#006", "expenses", "Expense Policy", "Article 6 — Receipts", "Receipts are required."),
        ]
    )
    claim = [{"text": "The Equipment Policy stipend is 500 and the Expense Policy requires receipts.", "cite": [1]}]
    result = verify_claims(claim, blocks)
    assert not result.ok
    assert "expense policy" in (result.failure or "").lower()


def test_verify_claims_allows_named_policy_mentioned_in_cited_text() -> None:
    blocks = build_context_blocks(
        [
            _policy_hit(
                "equipment#002",
                "equipment",
                "Equipment Policy",
                "2. Stipend",
                "Employees under the Remote Work Policy receive a one-time 500 stipend.",
            )
        ]
    )
    claim = [{"text": "Employees under the Remote Work Policy receive a 500 stipend.", "cite": [1]}]
    assert verify_claims(claim, blocks).ok


def test_verify_claims_rejects_invented_number() -> None:
    blocks = build_context_blocks([_hit(text="Policy caps reimbursements at 500.")])
    claims = [{"text": "Cap is 999.", "cite": [1]}]
    result = verify_claims(claims, blocks)
    assert not result.ok
    assert "999" in (result.failure or "")


def test_verify_claims_rejects_empty_and_bad_cite() -> None:
    blocks = build_context_blocks([_hit()])
    assert not verify_claims([], blocks).ok
    assert not verify_claims([{"text": "x", "cite": [99]}], blocks).ok


def test_verify_claims_dedupes_citations() -> None:
    blocks = build_context_blocks([_hit("a#000"), _hit("b#000")])
    claims = [
        {"text": "One.", "cite": [1]},
        {"text": "Two.", "cite": [1, 2]},
    ]
    result = verify_claims(claims, blocks)
    assert result.ok
    assert len(result.citations) == 2


def test_verify_claims_keeps_distinct_sections_from_one_chunk() -> None:
    hit = _hit(
        text=(
            "Remote Work Policy > 1. Scope\n\nScope text.\n\n"
            "Remote Work Policy > 2. Eligibility\n\nEligibility text."
        )
    )
    blocks = build_context_blocks([hit])
    claims = [{"text": "One.", "cite": [1]}, {"text": "Two.", "cite": [2]}]
    result = verify_claims(claims, blocks)
    assert result.ok
    assert [c.section for c in result.citations] == ["1. Scope", "2. Eligibility"]


def test_refusal_text_fixed() -> None:
    assert REFUSAL_TEXT == "I don't have that information in the current policies"


def test_clarify_template_wording() -> None:
    assert "Did you mean" in clarify_template(["Remote Work Policy"])
    assert "or" in clarify_template(["A", "B"])
    assert "or" in clarify_template(["A", "B", "C"])
    assert "clarify" in clarify_template([]).lower()

def _policy_hit(cid: str, family: str, title: str, section: str, text: str) -> HybridHit:
    return HybridHit(
        chunk_id=cid,
        doc_id=cid.split("#", 1)[0],
        family_id=family,
        section=section,
        score=0.5,
        dense_score=0.5,
        payload={
            "chunk_id": cid,
            "doc_id": cid.split("#", 1)[0],
            "family_id": family,
            "title": title,
            "version": 1,
            "effective_date": "2024-01-01",
            "section": section,
            "page": None,
            "text": text,
        },
    )


def test_select_claims_keeps_one_named_policy() -> None:
    blocks = build_context_blocks(
        [
            _policy_hit("travel#001", "travel", "Travel Policy", "5. Meals", "Meals are 60."),
            _policy_hit("expenses#004", "expenses", "Expense Policy", "Article 4 — Meals", "Meals are 75."),
            _policy_hit("travel#000", "travel", "Travel Policy", "1. Scope", "Travel scope."),
            _policy_hit("travel#009", "travel", "Travel Policy", "9. Policy conflicts", "Later date controls."),
        ]
    )
    claims = [
        {"text": "Travel meals are 60.", "cite": [1]},
        {"text": "Expense meals are 75.", "cite": [2]},
        {"text": "Travel scope.", "cite": [3]},
        {"text": "Later date controls.", "cite": [4]},
    ]
    selected = select_claims(
        claims,
        blocks,
        "What is the daily meal allowance while traveling overnight on business?",
    )
    assert [claim["text"] for claim in selected] == ["Travel meals are 60."]


def test_select_claims_keeps_conflict_rule_for_control_question() -> None:
    blocks = build_context_blocks(
        [
            _policy_hit("travel#004", "travel", "Travel Policy", "4. Lodging", "Travel is 220."),
            _policy_hit("expenses#005", "expenses", "Expense Policy", "Article 5 — Lodging", "Expenses is 260."),
            _policy_hit("travel#000", "travel", "Travel Policy", "1. Scope", "Travel scope."),
            _policy_hit("travel#009", "travel", "Travel Policy", "9. Policy conflicts", "Later date controls."),
        ]
    )
    claims = [
        {"text": "Travel is 220.", "cite": [1]},
        {"text": "Expenses is 260.", "cite": [2]},
        {"text": "Travel scope.", "cite": [3]},
        {"text": "Later date controls.", "cite": [4]},
    ]
    selected = select_claims(claims, blocks, "Which policy controls for a $280 hotel?")
    assert [claim["text"] for claim in selected] == [
        "Travel is 220.",
        "Expenses is 260.",
        "Later date controls.",
    ]


def test_select_claims_keeps_scope_when_question_asks_applicability() -> None:
    blocks = build_context_blocks(
        [_policy_hit("travel#000", "travel", "Travel Policy", "1. Scope", "Travel scope.")]
    )
    claims = [{"text": "Travel scope.", "cite": [1]}]
    selected = select_claims(claims, blocks, "Does the travel policy apply to contractors?")
    assert selected == claims

def test_select_context_blocks_keeps_named_policy_and_renumbers() -> None:
    blocks = build_context_blocks(
        [
            _policy_hit("travel#001", "travel", "Travel Policy", "5. Meals", "Meals are 60."),
            _policy_hit("expenses#004", "expenses", "Expense Policy", "Article 4 — Meals", "Meals are 75."),
            _policy_hit("travel#000", "travel", "Travel Policy", "1. Scope", "Travel scope."),
            _policy_hit("travel#009", "travel", "Travel Policy", "9. Policy conflicts", "Later date controls."),
        ]
    )
    selected = select_context_blocks(
        blocks,
        "What is the daily meal allowance while traveling overnight on business?",
    )
    assert [(block["index"], block["family_id"], block["section"]) for block in selected] == [
        (1, "travel", "5. Meals"),
    ]


def test_select_context_blocks_keeps_comparison_policies() -> None:
    blocks = build_context_blocks(
        [
            _policy_hit("travel#001", "travel", "Travel Policy", "5. Meals", "Meals are 60."),
            _policy_hit("expenses#004", "expenses", "Expense Policy", "Article 4 — Meals", "Meals are 75."),
        ]
    )
    selected = select_context_blocks(
        blocks,
        "While traveling, is the meal cap the travel rate or the customer rate?",
    )
    assert [block["section"] for block in selected] == ["5. Meals", "Article 4 — Meals"]
