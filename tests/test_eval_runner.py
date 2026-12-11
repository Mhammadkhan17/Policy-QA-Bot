import json
from pathlib import Path

import pytest

from evals.plot_tau import load_scores, plot
from evals.plot_tau import main as plot_main
from evals.run import (
    GoldenSetError,
    check_type_counts,
    load_golden,
    main,
    run_retrieval_eval,
    score_item,
    summarize,
    write_results,
)


def _item(id_: str, *, status: str = "answered", type_: str = "answerable", as_of=None, cites=None, question="q"):
    return {
        "id": id_,
        "type": type_,
        "question": question,
        "expected_status": status,
        "must_cite": cites or [],
        "as_of": as_of,
        "notes": "",
    }


def _hit(doc_id: str, section: str, score: float) -> dict:
    return {"doc_id": doc_id, "section": section, "score": score}


def _retrieve(hits, dense_top1=None):
    def retrieve(question, as_of, k):
        return {"hits": hits, "dense_top1": dense_top1}

    return retrieve


def test_score_item_doc_and_section_recall():
    item = _item(
        "m",
        type_="multi-hop",
        cites=[{"doc_id": "a", "section": "1. One"}, {"doc_id": "b", "section": "2. Two"}],
    )
    hits = [_hit("a", "1. One", 0.9), _hit("x", "1. One", 0.8)]
    record = score_item(item, hits, k=5, dense_top1=0.85)
    assert record["doc_recall"] == 0.5
    assert record["section_recall"] == 0.5
    assert record["all_required_in_topk"] is False
    assert record["top1_score"] == 0.9
    assert record["dense_top1_score"] == 0.85


def test_score_item_refusal_has_no_recall():
    record = score_item(_item("r", status="refused"), [_hit("a", "1. One", 0.4)], k=5, dense_top1=0.2)
    assert record["doc_recall"] is None
    assert record["top1_score"] == 0.4
    assert record["dense_top1_score"] == 0.2


def test_score_item_counts_hits_beyond_k_only_up_to_k():
    item = _item("a", cites=[{"doc_id": "far", "section": "9. Nine"}])
    hits = [_hit("x", "1. One", 0.9), _hit("far", "9. Nine", 0.5)]
    assert score_item(item, hits, k=1)["doc_recall"] == 0.0
    assert score_item(item, hits, k=2)["doc_recall"] == 1.0


def test_summarize_buckets_dense_top1_by_status():
    records = [
        {"doc_recall": 1.0, "section_recall": 1.0, "all_required_in_topk": True, "top1_score": 0.9, "dense_top1_score": 0.88, "expected_status": "answered"},
        {"doc_recall": 0.5, "section_recall": 0.5, "all_required_in_topk": False, "top1_score": 0.7, "dense_top1_score": 0.71, "expected_status": "answered"},
        {"doc_recall": None, "section_recall": None, "all_required_in_topk": None, "top1_score": 0.1, "dense_top1_score": 0.12, "expected_status": "refused"},
        {"doc_recall": None, "section_recall": None, "all_required_in_topk": None, "top1_score": 0.8, "dense_top1_score": 0.33, "expected_status": "clarify"},
    ]
    metrics = summarize(records, k=5)
    assert metrics["recall_at_k"] == pytest.approx(0.75)
    assert metrics["strict_all_docs_at_k"] == 0.5
    assert metrics["n_scored"] == 2
    assert metrics["top1_by_expected_status"]["answered"]["n"] == 2
    assert metrics["top1_by_expected_status"]["answered"]["mean_top1"] == pytest.approx(0.795)
    assert metrics["top1_by_expected_status"]["refused"]["mean_top1"] == pytest.approx(0.12)
    assert metrics["top1_by_expected_status"]["clarify"]["mean_top1"] == pytest.approx(0.33)


def test_run_retrieval_eval_applies_as_of_and_limit():
    items = [
        _item(
            "v",
            type_="version/as-of",
            as_of="2023-06-15",
            cites=[{"doc_id": "remote-work-v1", "section": "3. Onsite days"}],
            question="onsite days in 2023",
        ),
        _item("a", cites=[{"doc_id": "expenses", "section": "Article 6 — Receipts"}], question="receipt rules"),
        _item("r", status="refused"),
    ]
    seen: list[tuple[str, object]] = []

    def retrieve(question, as_of, k):
        seen.append((question, as_of))
        if as_of is not None:
            return {"hits": [_hit("remote-work-v1", "3. Onsite days", 0.8)], "dense_top1": 0.8}
        return {"hits": [_hit("expenses", "Article 6 — Receipts", 0.9)], "dense_top1": 0.9}

    report = run_retrieval_eval(items, retrieve, k=5, limit=2)
    assert len(report["items"]) == 2
    assert seen[0][1] is not None and seen[0][1].isoformat() == "2023-06-15"
    assert seen[1][1] is None
    assert report["metrics"]["recall_at_k"] == 1.0
    assert report["items"][0]["dense_top1_score"] == 0.8


def test_write_results_emits_json_csv_md(tmp_path: Path):
    items = [_item("a", cites=[{"doc_id": "expenses", "section": "Article 6 — Receipts"}])]
    report = run_retrieval_eval(items, _retrieve([_hit("expenses", "Article 6 — Receipts", 0.9)], dense_top1=0.9), k=5)
    paths = write_results(report, tmp_path)
    assert [p.name for p in paths] == [
        "retrieval_no_llm.json",
        "retrieval_no_llm_scores.csv",
        "retrieval_no_llm.md",
    ]
    on_disk = json.loads((tmp_path / "retrieval_no_llm.json").read_text(encoding="utf-8"))
    assert on_disk["mode"] == "no-llm"
    csv_lines = (tmp_path / "retrieval_no_llm_scores.csv").read_text(encoding="utf-8").splitlines()
    assert csv_lines[0].startswith("id,type,expected_status")
    assert "dense_top1_score" in csv_lines[0]
    assert len(csv_lines) == 2
    md = (tmp_path / "retrieval_no_llm.md").read_text(encoding="utf-8")
    assert "recall@5" in md and "1.000" in md
    assert "dense cosine" in md


def test_full_mode_without_keys_exits(monkeypatch):
    from core.config import settings

    monkeypatch.setattr(settings, "gemini_api_key", "")
    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        main([])


def test_check_type_counts_rejects_drift():
    with pytest.raises(GoldenSetError, match="type counts"):
        check_type_counts([_item("only")])


def test_loader_rejects_bad_as_of(tmp_path: Path):
    item = _item("v", type_="version/as-of", as_of="not-a-date")
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(item) + "\n", encoding="utf-8")
    with pytest.raises(GoldenSetError, match="invalid as_of"):
        load_golden(bad)


def test_loader_rejects_malformed_cite_entry(tmp_path: Path):
    item = _item("a", cites=[{"doc_id": "expenses"}])
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(item) + "\n", encoding="utf-8")
    with pytest.raises(GoldenSetError, match="must_cite entries"):
        load_golden(bad)


# --- plot_tau ----------------------------------------------------------------


def _write_csv(path: Path, rows: list[dict]) -> None:
    lines = ["id,type,expected_status,as_of,top1_score,dense_top1_score,doc_recall,section_recall"]
    for row in rows:
        lines.append(
            f"{row['id']},answerable,{row['expected_status']},,{row.get('top1_score', 0.5)},"
            f"{row['dense_top1_score']},1.0,1.0"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_load_scores_reads_dense_column(tmp_path: Path):
    csv_path = tmp_path / "scores.csv"
    _write_csv(csv_path, [
        {"id": "a1", "expected_status": "answered", "dense_top1_score": "0.8"},
        {"id": "r1", "expected_status": "refused", "dense_top1_score": "0.1"},
    ])
    rows = load_scores(csv_path)
    assert len(rows) == 2
    assert rows[0]["dense_top1_score"] == "0.8"


def test_load_scores_missing_file_exits(tmp_path: Path):
    with pytest.raises(SystemExit, match="missing"):
        load_scores(tmp_path / "nope.csv")


def test_plot_writes_png_magic(tmp_path: Path):
    rows = [
        {"expected_status": "answered", "dense_top1_score": "0.8"},
        {"expected_status": "refused", "dense_top1_score": "0.1"},
        {"expected_status": "clarify", "dense_top1_score": "0.3"},
    ]
    out = tmp_path / "tau.png"
    path = plot(rows, out, tau_low=0.25, tau_high=0.45)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_main_reads_csv_and_writes_png(tmp_path: Path):
    csv_path = tmp_path / "scores.csv"
    out = tmp_path / "tau.png"
    _write_csv(csv_path, [{"id": "a1", "expected_status": "answered", "dense_top1_score": "0.8"}])
    assert plot_main(["--csv", str(csv_path), "--out", str(out)]) == 0
    assert out.exists()
