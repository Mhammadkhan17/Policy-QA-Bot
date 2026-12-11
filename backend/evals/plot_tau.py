"""Calibration plot: dense top-1 cosine by expected_status with tau guide lines.

    python -m evals.plot_tau

Reads evals/results/retrieval_no_llm_scores.csv (from `python -m evals.run
--no-llm`) and writes evals/results/tau_separation.png (Agg backend, no display).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "api") not in sys.path:
    sys.path.insert(0, str(ROOT / "api"))
RESULTS_DIR = ROOT / "evals" / "results"
CSV_PATH = RESULTS_DIR / "retrieval_no_llm_scores.csv"
PNG_PATH = RESULTS_DIR / "tau_separation.png"

STATUS_ORDER = ("answered", "clarify", "refused")
COLORS = {"answered": "#2a9d8f", "clarify": "#e9c46a", "refused": "#e76f51"}


def load_scores(path: Path = CSV_PATH) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"missing {path} — run `python -m evals.run --no-llm` first")
    with path.open(newline="", encoding="utf-8") as fh:
        return [
            {"expected_status": row["expected_status"], "dense_top1_score": row["dense_top1_score"]}
            for row in csv.DictReader(fh)
            if row.get("dense_top1_score")
        ]


def plot(rows: list[dict], out_path: Path = PNG_PATH, tau_low: float | None = None, tau_high: float | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for status in STATUS_ORDER:
        scores = [float(r["dense_top1_score"]) for r in rows if r["expected_status"] == status]
        if not scores:
            continue
        x = [STATUS_ORDER.index(status)] * len(scores)
        ax.scatter(x, scores, s=40, alpha=0.75, label=f"{status} (n={len(scores)})", color=COLORS.get(status))

    if tau_low is not None:
        ax.axhline(tau_low, color="gray", linestyle="--", linewidth=1, label=f"TAU_LOW={tau_low}")
    if tau_high is not None:
        ax.axhline(tau_high, color="black", linestyle="-", linewidth=1, label=f"TAU_HIGH={tau_high}")

    ax.set_xticks(range(len(STATUS_ORDER)), STATUS_ORDER)
    ax.set_ylabel("top-1 dense cosine")
    ax.set_title("Golden-set dense scores by expected status")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    import argparse

    from core.config import Settings

    parser = argparse.ArgumentParser(description="Plot dense-score separation for tau calibration")
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--out", type=Path, default=PNG_PATH)
    args = parser.parse_args(argv)

    settings = Settings()
    rows = load_scores(args.csv)
    path = plot(rows, args.out, tau_low=settings.tau_low, tau_high=settings.tau_high)
    print(f"wrote {path} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
