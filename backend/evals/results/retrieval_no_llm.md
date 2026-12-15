# Retrieval-only evaluation (`--no-llm`)

- Generated: 2026-11-25T13:23:10+00:00
- Items: 50 (scored for recall: 35)
- k: 5

| Metric | Value |
|---|---|
| recall@5 (doc-level, answered items) | 0.990 |
| section hit@5 | 0.338 |
| strict all-required-docs@5 | 0.971 |

Top-1 dense cosine by expected status (fallback calibration input for TAU_LOW/TAU_HIGH):

| Status | n | mean | min | max |
|---|---|---|---|---|
| answered | 35 | 0.721 | 0.615 | 0.820 |
| refused | 9 | 0.620 | 0.544 | 0.716 |
| clarify | 5 | 0.665 | 0.616 | 0.714 |
