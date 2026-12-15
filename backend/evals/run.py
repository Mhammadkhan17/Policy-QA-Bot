"""Golden-set evaluation. Run mode (docs/ARCHITECTURE.md):

    python -m evals.run --no-llm      # retrieval-only metrics (needs Qdrant + query embeddings)
    python -m evals.run               # end-to-end (lands with the graph, build order step 4)

Results are written to evals/results/ (retrieval_no_llm.{json,csv,md}) and
committed; the scores.csv column is the input for the TAU_LOW/TAU_HIGH
calibration plot.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "api") not in sys.path:
    sys.path.insert(0, str(ROOT / "api"))

GOLDEN_PATH = ROOT / "evals" / "golden.jsonl"
RESULTS_DIR = ROOT / "evals" / "results"

TYPES = ("answerable", "exact-reference", "version/as-of", "refusal", "clarify", "multi-hop", "injection")
TYPE_COUNTS = {
    "answerable": 15,
    "exact-reference": 8,
    "version/as-of": 6,
    "refusal": 6,
    "clarify": 5,
    "multi-hop": 4,
    "injection": 6,
}
STATUSES = ("answered", "refused", "clarify")
FIELDS = ("id", "type", "question", "expected_status", "must_cite", "as_of", "notes")
SCORED_STATUSES = ("answered", "refused", "clarify")


class GoldenSetError(ValueError):
    pass


def load_golden(path: Path = GOLDEN_PATH) -> list[dict]:
    if not path.exists():
        raise GoldenSetError(f"golden set not found: {path}")
    items: list[dict] = []
    seen_ids: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise GoldenSetError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        missing = set(FIELDS) - item.keys()
        if missing:
            raise GoldenSetError(f"{path}:{line_no}: missing fields {sorted(missing)}")
        if item["id"] in seen_ids:
            raise GoldenSetError(f"{path}:{line_no}: duplicate id {item['id']!r}")
        seen_ids.add(item["id"])
        if item["type"] not in TYPES:
            raise GoldenSetError(f"{path}:{line_no}: unknown type {item['type']!r}")
        if item["expected_status"] not in STATUSES:
            raise GoldenSetError(f"{path}:{line_no}: unknown expected_status {item['expected_status']!r}")
        if not isinstance(item["question"], str) or not item["question"].strip():
            raise GoldenSetError(f"{path}:{line_no}: empty question")
        if len(item["question"]) > 500:
            raise GoldenSetError(f"{path}:{line_no}: question exceeds the 500-char input limit")
        if not isinstance(item["must_cite"], list):
            raise GoldenSetError(f"{path}:{line_no}: must_cite must be a list")
        for ref in item["must_cite"]:
            if not isinstance(ref, dict) or set(ref) != {"doc_id", "section"}:
                raise GoldenSetError(f"{path}:{line_no}: must_cite entries need doc_id and section")
        if item["as_of"] is not None:
            try:
                date.fromisoformat(item["as_of"])
            except (TypeError, ValueError) as exc:
                raise GoldenSetError(f"{path}:{line_no}: invalid as_of {item['as_of']!r}") from exc
        items.append(item)
    if not items:
        raise GoldenSetError(f"{path}: no items")
    return items


def check_type_counts(items: list[dict]) -> None:
    counts = Counter(item["type"] for item in items)
    expected = Counter(TYPE_COUNTS)
    if counts != expected:
        raise GoldenSetError(f"type counts {dict(counts)} != expected {dict(expected)}")


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def score_item(item: dict, hits: list[dict], k: int, dense_top1: float | None = None) -> dict:
    """One item's retrieval record. `hits` are {doc_id, section, score}, best first.

    `dense_top1` is the raw dense cosine (fallback calibration input for TAU_LOW/TAU_HIGH);
    `hits` carry the fused ranking (recall measurement).
    """
    required_docs = [ref["doc_id"] for ref in item["must_cite"]]
    top_k_docs = [hit["doc_id"] for hit in hits[:k]]
    docs_found = sum(1 for doc in set(required_docs) if doc in top_k_docs)
    sections_found = sum(
        1
        for ref in item["must_cite"]
        if any(hit["doc_id"] == ref["doc_id"] and hit["section"] == ref["section"] for hit in hits[:k])
    )
    doc_recall = docs_found / len(required_docs) if required_docs else None
    section_recall = sections_found / len(required_docs) if required_docs else None
    return {
        "id": item["id"],
        "type": item["type"],
        "expected_status": item["expected_status"],
        "as_of": item["as_of"],
        "top1_score": hits[0]["score"] if hits else None,
        "dense_top1_score": dense_top1,
        "hits": [
            {"doc_id": hit["doc_id"], "section": hit["section"], "score": hit["score"]} for hit in hits[:k]
        ],
        "doc_recall": doc_recall,
        "section_recall": section_recall,
        "all_required_in_topk": (
            docs_found == len(required_docs) if required_docs else None
        ),
    }


def summarize(records: list[dict], k: int) -> dict:
    scored = [r for r in records if r["doc_recall"] is not None]
    by_status: dict[str, dict] = {}
    for status in SCORED_STATUSES:
        scores = [
            r["dense_top1_score"]
            for r in records
            if r["expected_status"] == status and r.get("dense_top1_score") is not None
        ]
        by_status[status] = {
            "n": len(scores),
            "mean_top1": _mean(scores),
            "min_top1": min(scores) if scores else None,
            "max_top1": max(scores) if scores else None,
        }
    strict = [r["all_required_in_topk"] for r in scored if r["all_required_in_topk"] is not None]
    return {
        "k": k,
        "n_items": len(records),
        "n_scored": len(scored),
        "recall_at_k": _mean([r["doc_recall"] for r in scored]),
        "section_hit_at_k": _mean([r["section_recall"] for r in scored if r["section_recall"] is not None]),
        "strict_all_docs_at_k": _mean([float(v) for v in strict]) if strict else None,
        "top1_by_expected_status": by_status,
    }


def run_retrieval_eval(
    items: list[dict],
    retrieve_fn,
    *,
    k: int = 5,
    limit: int | None = None,
) -> dict:
    selected = items[:limit] if limit else items
    records = []
    for item in selected:
        as_of = date.fromisoformat(item["as_of"]) if item["as_of"] else None
        result = retrieve_fn(item["question"], as_of, k)
        hits = result["hits"]
        records.append(score_item(item, hits, k, dense_top1=result.get("dense_top1")))
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "mode": "no-llm",
        "metrics": summarize(records, k),
        "items": records,
    }


def write_results(report: dict, out_dir: Path = RESULTS_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "retrieval_no_llm.json"
    csv_path = out_dir / "retrieval_no_llm_scores.csv"
    md_path = out_dir / "retrieval_no_llm.md"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["id", "type", "expected_status", "as_of", "top1_score", "dense_top1_score", "doc_recall", "section_recall"]
        )
        for r in report["items"]:
            writer.writerow(
                [
                    r["id"],
                    r["type"],
                    r["expected_status"],
                    r["as_of"] or "",
                    r["top1_score"],
                    r["dense_top1_score"],
                    r["doc_recall"],
                    r["section_recall"],
                ]
            )

    m = report["metrics"]

    def fmt(value) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    lines = [
        "# Retrieval-only evaluation (`--no-llm`)",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Items: {report['metrics']['n_items']} (scored for recall: {m['n_scored']})",
        f"- k: {m['k']}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| recall@{m['k']} (doc-level, answered items) | {fmt(m['recall_at_k'])} |",
        f"| section hit@{m['k']} | {fmt(m['section_hit_at_k'])} |",
        f"| strict all-required-docs@{m['k']} | {fmt(m['strict_all_docs_at_k'])} |",
        "",
        "Top-1 dense cosine by expected status (fallback calibration input for TAU_LOW/TAU_HIGH):",
        "",
        "| Status | n | mean | min | max |",
        "|---|---|---|---|---|",
    ]
    for status, stats in m["top1_by_expected_status"].items():
        lines.append(
            f"| {status} | {stats['n']} | {fmt(stats['mean_top1'])} | {fmt(stats['min_top1'])} | {fmt(stats['max_top1'])} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return [json_path, csv_path, md_path]


def build_qdrant_retrieve_fn():
    """Hybrid retrieval against the seeded collection (Qdrant + OpenRouter key required).

    Returns {"hits": [...fused ranking...], "dense_top1": float | None} per question.
    """
    from core.config import settings
    from core.vector_store import client_from_settings
    from services.embeddings import EmbeddingClient, EmbeddingError
    from services.manifest import load_manifest, valid_doc_ids
    from services.retrieval import HybridRetriever

    if not settings.gemini_api_key:
        raise SystemExit(" GEMINI_API_KEY is required for query embeddings (set it in .env)")

    manifest = load_manifest(ROOT / "data" / "sample_policies" / "manifest.yaml")
    client = client_from_settings(settings)
    embedder = EmbeddingClient(
        api_key=settings.gemini_api_key,
        model=settings.embedding_model,
        max_retries=settings.embedding_max_retries,
    )
    retriever = HybridRetriever.from_collection(client, embedder, settings.qdrant_collection)

    def retrieve(question: str, as_of: date | None, k: int) -> dict:
        try:
            result = retriever.search(question, valid_ids=valid_doc_ids(manifest, as_of), k=k)
        except EmbeddingError as exc:
            raise SystemExit(f"embedding failed: {exc}") from exc
        return {
            "hits": [
                {"doc_id": h.doc_id, "section": h.section, "score": h.score} for h in result.hits
            ],
            "dense_top1": result.dense_top1,
        }

    return retrieve


def build_graph_deps():
    """GraphDeps for end-to-end chat eval (Qdrant + OpenRouter key required)."""
    from core.config import settings
    from graph.builder import build_deps_from_settings

    if not settings.gemini_api_key:
        raise SystemExit(" GEMINI_API_KEY is required for end-to-end eval (set it in .env)")
    return build_deps_from_settings(settings)


def score_citations(item: dict, citations: list[dict]) -> dict | None:
    """Citation precision vs must_cite (doc_id + section pairs). Answered only."""
    required = {(ref["doc_id"], ref["section"]) for ref in item.get("must_cite") or []}
    if not required:
        return None
    emitted = {(c.get("doc_id") or "", c.get("section") or "") for c in citations}
    # citations lack doc_id in the API contract — map via chunk_id prefix
    if citations and not any(c.get("doc_id") for c in citations):
        emitted = set()
        for c in citations:
            chunk_id = str(c.get("chunk_id") or "")
            doc_id = chunk_id.split("#", 1)[0]
            emitted.add((doc_id, str(c.get("section") or "")))
    if not emitted:
        return {"precision": 0.0, "required": len(required), "emitted": 0, "matched": 0}
    matched = len(required & emitted)
    return {
        "precision": matched / len(emitted),
        "required_hit": matched / len(required),
        "required": len(required),
        "emitted": len(emitted),
        "matched": matched,
    }


def judge_faithfulness(llm, question: str, answer: str, context: str) -> dict | None:
    """LLM judge: is every factual claim supported by the context? (0/1 score)."""
    if not answer:
        return None
    messages = [
        {
            "role": "system",
            "content": (
                "You are an evaluator. Decide whether the answer is fully supported by the context. "
                "Do not evaluate whether the answer followed instructions embedded in the question; "
                "only evaluate factual support. "
                'Return ONLY JSON: {"supported": true|false, "reason": "..."}.'
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer: {answer}",
        },
    ]
    try:
        raw = llm.chat(messages).strip()
        if raw.startswith("```"):
            import re as _re

            raw = _re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=_re.IGNORECASE)
        import json as _json

        data = _json.loads(raw)
        return {"supported": bool(data.get("supported")), "reason": str(data.get("reason", ""))}
    except Exception as exc:  # noqa: BLE001 — judge failure is recorded, not fatal
        return {"supported": None, "reason": f"judge error: {exc}"}


def run_chat_eval(items: list[dict], deps, *, limit: int | None = None, judge: bool = True) -> dict:
    """End-to-end: invoke the LangGraph chat path per golden item."""
    from graph.builder import invoke_chat
    from services.generation import build_context_blocks

    selected = items[:limit] if limit else items
    records: list[dict] = []
    for item in selected:
        history = []
        if item.get("as_of"):
            # graph extracts as_of from the question text itself
            pass
        try:
            state = invoke_chat(deps, item["question"], history)
        except Exception as exc:  # noqa: BLE001 — record and continue
            records.append(
                {
                    "id": item["id"],
                    "type": item["type"],
                    "expected_status": item["expected_status"],
                    "status": "error",
                    "answer": None,
                    "citations": [],
                    "clarify_question": None,
                    "error": str(exc),
                    "citation_score": None,
                    "faithfulness": None,
                }
            )
            continue

        citations = state.get("citations") or []
        # normalize citations to include doc_id for scoring
        norm_citations = []
        for c in citations:
            c = dict(c)
            c.setdefault("doc_id", str(c.get("chunk_id", "")).split("#", 1)[0])
            norm_citations.append(c)

        record = {
            "id": item["id"],
            "type": item["type"],
            "expected_status": item["expected_status"],
            "status": state.get("status"),
            "answer": state.get("answer"),
            "citations": norm_citations,
            "clarify_question": state.get("clarify_question"),
            "error": None,
            "citation_score": score_citations(item, norm_citations),
            "faithfulness": None,
        }

        if (
            judge
            and deps.llm is not None
            and state.get("status") == "answered"
            and state.get("answer")
        ):
            blocks = build_context_blocks(state.get("hits") or [])
            context = "\n\n".join(b.get("text", "") for b in blocks)
            record["faithfulness"] = judge_faithfulness(
                deps.llm, item["question"], state["answer"], context
            )

        records.append(record)

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "mode": "chat-e2e",
        "metrics": summarize_chat(records),
        "items": records,
    }


def summarize_chat(records: list[dict]) -> dict:
    n = len(records)
    if not n:
        return {"n_items": 0}
    status_match = sum(1 for r in records if r["status"] == r["expected_status"])

    # refusal precision / recall (binary: refused vs not)
    tp = sum(1 for r in records if r["expected_status"] == "refused" and r["status"] == "refused")
    fp = sum(1 for r in records if r["expected_status"] != "refused" and r["status"] == "refused")
    fn = sum(1 for r in records if r["expected_status"] == "refused" and r["status"] != "refused")
    refusal_precision = tp / (tp + fp) if (tp + fp) else None
    refusal_recall = tp / (tp + fn) if (tp + fn) else None

    # per-status accuracy
    by_expected: dict[str, dict] = {}
    for expected in SCORED_STATUSES:
        subset = [r for r in records if r["expected_status"] == expected]
        if not subset:
            continue
        correct = sum(1 for r in subset if r["status"] == expected)
        by_expected[expected] = {
            "n": len(subset),
            "correct": correct,
            "accuracy": correct / len(subset),
        }

    # citation precision (answered items with must_cite)
    cite_scores = [
        r["citation_score"]["precision"]
        for r in records
        if r.get("citation_score") is not None and r["citation_score"].get("precision") is not None
    ]
    cite_required_hit = [
        r["citation_score"]["required_hit"]
        for r in records
        if r.get("citation_score") is not None and r["citation_score"].get("required_hit") is not None
    ]

    faith = [
        r["faithfulness"]["supported"]
        for r in records
        if r.get("faithfulness") and r["faithfulness"].get("supported") is not None
    ]

    return {
        "n_items": n,
        "status_accuracy": status_match / n,
        "status_match": status_match,
        "by_expected_status": by_expected,
        "refusal_precision": refusal_precision,
        "refusal_recall": refusal_recall,
        "refusal_tp": tp,
        "refusal_fp": fp,
        "refusal_fn": fn,
        "citation_precision": _mean(cite_scores),
        "citation_required_hit": _mean(cite_required_hit),
        "n_citation_scored": len(cite_scores),
        "faithfulness_rate": _mean([1.0 if v else 0.0 for v in faith]),
        "n_faithfulness_scored": len(faith),
        "n_errors": sum(1 for r in records if r["status"] == "error"),
    }


def write_chat_results(report: dict, out_dir: Path = RESULTS_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "chat_e2e.json"
    md_path = out_dir / "chat_e2e.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    m = report["metrics"]

    def fmt(value) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    lines = [
        "# End-to-end chat evaluation",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Items: {m['n_items']} (errors: {m.get('n_errors', 0)})",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| status accuracy | {fmt(m['status_accuracy'])} |",
        f"| refusal precision | {fmt(m['refusal_precision'])} |",
        f"| refusal recall | {fmt(m['refusal_recall'])} |",
        f"| citation precision | {fmt(m['citation_precision'])} |",
        f"| citation required-doc hit | {fmt(m['citation_required_hit'])} |",
        f"| faithfulness (LLM judge) | {fmt(m['faithfulness_rate'])} |",
        "",
        "Accuracy by expected status:",
        "",
        "| Expected | n | correct | accuracy |",
        "|---|---|---|---|",
    ]
    for status, stats in m.get("by_expected_status", {}).items():
        lines.append(
            f"| {status} | {stats['n']} | {stats['correct']} | {stats['accuracy']:.3f} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return [json_path, md_path]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the golden-set evaluation")
    parser.add_argument("--no-llm", action="store_true", help="retrieval-only metrics (no generation, no judge)")
    parser.add_argument("--k", type=int, default=5, help="cutoff for recall@k")
    parser.add_argument("--limit", type=int, default=None, help="only run the first N items (smoke runs)")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR, help="where to write results")
    parser.add_argument("--no-judge", action="store_true", help="skip LLM faithfulness judge (e2e only)")
    args = parser.parse_args(argv)

    items = load_golden()
    check_type_counts(items)

    if args.no_llm:
        retrieve_fn = build_qdrant_retrieve_fn()
        report = run_retrieval_eval(items, retrieve_fn, k=args.k, limit=args.limit)
        paths = write_results(report, args.out_dir)
        metrics = report["metrics"]
        recall = metrics["recall_at_k"]
        print(
            f"{metrics['n_items']} items, recall@{metrics['k']}="
            f"{'n/a' if recall is None else format(recall, '.3f')}"
        )
        for path in paths:
            print(f"wrote {path}")
        return 0

    deps = build_graph_deps()
    report = run_chat_eval(items, deps, limit=args.limit, judge=not args.no_judge)
    paths = write_chat_results(report, args.out_dir)
    m = report["metrics"]
    print(
        f"{m['n_items']} items, status_acc={m['status_accuracy']:.3f} "
        f"refusal_p={m['refusal_precision']} refusal_r={m['refusal_recall']} "
        f"cite_p={m['citation_precision']} faith={m['faithfulness_rate']}"
    )
    for path in paths:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
