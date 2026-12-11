import json

from services.generation import (
    REFUSAL_TEXT,
    build_context_blocks,
    build_messages,
    clarify_template,
    parse_claims,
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


def test_build_messages_includes_feedback() -> None:
    blocks = build_context_blocks([_hit()])
    msgs = build_messages("q?", blocks, feedback="cite 9")
    assert "cite 9" in msgs[1]["content"]
    assert "Return JSON only" in msgs[1]["content"]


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


def test_refusal_text_fixed() -> None:
    assert REFUSAL_TEXT == "I don't have that information in the current policies"


def test_clarify_template_wording() -> None:
    assert "Did you mean" in clarify_template(["Remote Work Policy"])
    assert "or" in clarify_template(["A", "B"])
    assert "or" in clarify_template(["A", "B", "C"])
    assert "clarify" in clarify_template([]).lower()
