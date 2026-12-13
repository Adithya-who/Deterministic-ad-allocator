# Campaign Budget Allocation Agent

Deterministic-first single-agent solution for the HackerRank Orchestrate December 2026 challenge.

## Architecture

- [`tools.py`](tools.py): Loads all 8 SQLite databases and 30 campaign briefs (`campaign_briefs/*.md`), enforces `as_of` cutoffs on `delivery_date`, `reported_on`, and `effective_on`, computes primary (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`) and secondary metrics, resolves spend caps (`case_scopes`, `ad_limits`, `remaining_capacity`, and shared caps), and computes optimal whole-dollar allocations.
- [`agent.py`](agent.py): Synthesizes creative recommendations, A/B comparison findings/proposals, additional evidence references, and rationales using `google-genai` (`gemini-3.1-flash-lite` batched 5 text cases per call; `gemini-2.5-flash` for multimodal creative inspection), with rate-limit pacing, exponential backoff on 429/503, disk checkpointing (`traces/checkpoint_<run>.jsonl`), exact token logging (`traces/usage.jsonl`), and a hard post-validator.
- [`main.py`](main.py): CLI entry point to generate `output.csv`.
- [`evaluation/main.py`](evaluation/main.py): Evaluates every generated case for cutoff compliance, metric math, eligibility, caps, and budget conservation, writing `evaluation/evaluation.md` and `evaluation/usage_report.md`.

## Setup

```bash
pip install -r code/requirements.txt
```

Set `GEMINI_API_KEY` in `.env` at the repository root (or export it in your environment).

## Reproduce `output.csv`

From the repository root:

```bash
python -X utf8 code/main.py --input dataset/marketing_requests.csv --output output.csv --run-name scored --rpm 12
```

Run the evaluator:

```bash
python -X utf8 code/evaluation/main.py --input dataset/marketing_requests.csv --output output.csv --run-name scored
```
