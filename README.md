# Deterministic Ad Allocator

A single-agent, deterministic-first campaign budget allocation engine built to maximize primary conversion metrics while strictly enforcing client risk guardrails.

## Architecture Overview

Rather than relying on LLMs for arithmetic, relational joins, or threshold enforcement—where stochastic hallucinations can violate client budgets—this system decouples **deterministic execution** from **agentic orchestration**:

* **Deterministic Execution (`code/tools.py`):** Handles SQLite queries, temporal `as_of` cutoffs, primary metric ranking, and hard guardrail filtering in pure Python. Any candidate ad breaching the **8% secondary risk metric** is automatically rejected with an explicit audit rationale.
* **Single-Agent Control (`code/agent.py`):** Routes execution steps, interprets constraint states, and surfaces structured allocation outcomes and zero-spend hold rationales without introducing multi-agent coordination overhead.
* **Independent Verification (`code/evaluation/verify_output.py`):** Audits generated allocations (`output.csv`) against ground-truth constraints in an isolated verification pass.

## Key Engineering Trade-offs

* **Reliability over Multi-Agent Flexibility:** Sacrificed dynamic multi-agent debate in favor of a single-agent loop backed by deterministic Python tooling to guarantee token efficiency, zero arithmetic drift, and reproducible outputs.
* **Correctness over Naive Consistency:** Designed validation around boundary-pushing edge cases (ads with high primary returns that breach the 8% secondary cap) to prove the system actively rejects high-risk candidates rather than merely passing uniform rows.

## Validation & Benchmarks

* **Ground-Truth Accuracy:** `37/37` samples verified against expected allocation and rejection criteria.
* **Batch Stress Testing:** `500/500` total cases validated via the standalone evaluator script.

## Repository Structure

```text
├── code/
│   ├── agent.py                  # Single-agent orchestration logic
│   ├── tools.py                  # Deterministic SQLite, threshold, & allocation engine
│   ├── main.py                   # Pipeline entrypoint
│   ├── requirements.txt          # Python dependencies
│   ├── evaluation/
│   │   ├── main.py               # Batch evaluation runner
│   │   └── verify_output.py      # Independent constraint & output auditor
│   └── traces/                   # Dry/live execution checkpoints and usage logs
└── output.csv                    # Final verified allocation output
