from services.grader import Grade, family_best_scores, grade_relevance, grade_with_llm
from services.retrieval import RetrievedChunk

DOCS = [
    type("Doc", (), {"family_id": "remote-work", "title": "Remote Work Policy"})(),
    type("Doc", (), {"family_id": "annual-leave", "title": "Annual Leave Policy"})(),
]

TAU_LOW, TAU_HIGH, DELTA = 0.25, 0.45, 0.05


def _grade(top1, family_scores, *, question="q", section_ref=None):
    return grade_relevance(
        top1,
        family_scores,
        question=question,
        docs=DOCS,
        section_ref=section_ref,
        tau_low=TAU_LOW,
        tau_high=TAU_HIGH,
        delta=DELTA,
    )


def test_nothing_when_no_hits():
    assert _grade(None, []).status == "nothing"


def test_nothing_below_tau_low():
    assert _grade(0.1, [("remote-work", 0.1)]).status == "nothing"


def test_good_at_or_above_tau_high():
    assert _grade(0.5, [("remote-work", 0.5)]).status == "good"


def test_weak_between_taus():
    assert _grade(0.3, [("remote-work", 0.3)]).status == "weak"


def test_ambiguous_two_families_within_delta():
    grade = _grade(0.30, [("remote-work", 0.28), ("annual-leave", 0.27)])
    assert grade.status == "ambiguous"
    assert set(grade.close_families) == {"remote-work", "annual-leave"}


def test_ambiguous_skipped_when_family_named():
    grade = _grade(0.30, [("remote-work", 0.28), ("annual-leave", 0.27)], question="remote work policy")
    assert grade.status == "weak"


def test_ambiguous_skipped_when_section_ref():
    grade = _grade(0.30, [("remote-work", 0.28), ("annual-leave", 0.27)], section_ref=("article", "6"))
    assert grade.status == "weak"


def test_ambiguous_skipped_when_second_family_below_tau_low():
    grade = _grade(0.30, [("remote-work", 0.28), ("annual-leave", 0.10)])
    assert grade.status == "weak"


def test_close_families_sorted_by_score():
    grade = _grade(0.30, [("annual-leave", 0.27), ("remote-work", 0.29)])
    assert grade.close_families == ("remote-work", "annual-leave")


def test_family_best_scores_picks_max_per_family():
    hits = [
        RetrievedChunk("a#0", "a", "remote-work", "s1", 0.4),
        RetrievedChunk("a#1", "a", "remote-work", "s2", 0.6),
        RetrievedChunk("b#0", "b", "annual-leave", "s1", 0.3),
    ]
    assert family_best_scores(hits) == [("remote-work", 0.6), ("annual-leave", 0.3)]


def test_family_best_scores_handles_dicts():
    hits = [{"family_id": "remote-work", "score": 0.5}]
    assert family_best_scores(hits) == [("remote-work", 0.5)]


def test_grade_is_frozen():
    grade = _grade(0.5, [])
    try:
        grade.status = "weak"  # type: ignore[misc]
        raised = False
    except AttributeError:
        raised = True
    assert raised
    assert isinstance(grade, Grade)


class FakeGateLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict], *, temperature: float = 0.0) -> str:
        self.calls.append(messages)
        return self.response


def _gate(decision: str, *, family_scores=None):
    hits = [
        RetrievedChunk(
            "remote#000",
            "remote_v2",
            "remote-work",
            "1. Scope",
            0.6,
            {"title": "Remote Work Policy", "text": "Employees may work remotely."},
        )
    ]
    llm = FakeGateLLM(f'{{"decision": "{decision}", "reason": "test"}}')
    grade = grade_with_llm(
        llm,
        question="can I work remotely?",
        hits=hits,
        family_scores=family_scores or [("remote-work", 0.6)],
        delta=DELTA,
    )
    assert len(llm.calls) == 1
    return grade


def test_llm_gate_answers():
    assert _gate("answer").status == "good"


def test_llm_gate_refuses():
    assert _gate("refuse").status == "nothing"


def test_llm_gate_clarifies_with_close_families():
    grade = _gate(
        "clarify",
        family_scores=[("remote-work", 0.60), ("annual-leave", 0.57)],
    )
    assert grade.status == "ambiguous"
    assert set(grade.close_families) == {"remote-work", "annual-leave"}


def test_llm_gate_no_hits_refuses_without_calling_llm():
    llm = FakeGateLLM('{"decision": "answer"}')
    grade = grade_with_llm(
        llm,
        question="q",
        hits=[],
        family_scores=[],
        delta=DELTA,
    )
    assert grade.status == "nothing"
    assert llm.calls == []


def test_llm_gate_rejects_unknown_decision():
    llm = FakeGateLLM('{"decision": "maybe"}')
    try:
        grade_with_llm(
            llm,
            question="q",
            hits=[RetrievedChunk("a#0", "a", "remote-work", "1", 0.6, {"text": "x"})],
            family_scores=[],
            delta=DELTA,
        )
        raised = False
    except ValueError:
        raised = True
    assert raised
