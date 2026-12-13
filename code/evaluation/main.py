"""Whole-agent evaluator for campaign-allocation outputs.

Checks every generated row in ``output.csv`` against the deterministic ground
truth from ``tools.py`` (evidence cutoff, metric math, eligibility, secondary
limits, spend caps, shared caps, budget conservation, and JSON schema), and
optionally compares against ``sample_output.csv``. Writes:
  - ``code/evaluation/evaluation.md`` (one verdict per case_id)
  - ``code/evaluation/usage_report.md`` (token & cost breakdown from usage.jsonl)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(EVAL_DIR)
REPO_ROOT = os.path.dirname(CODE_DIR)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import agent
import tools

# Approximate public list pricing (USD per 1M tokens) for reporting
PRICING_PER_M = {
    "gemini-3.1-flash-lite": (0.075, 0.30),
    "gemini-2.5-flash": (0.30, 2.50),
}


def evaluate_case(case: tools.Case, row: dict) -> tuple[str, str]:
    errs = agent.validate_row(case, row)

    # Evidence check: brief & visible scope/report coverage
    ev = json.loads(row["evidence_refs_json"])
    ev_ids = {e.get("source_id") for e in ev}
    if case.case_id not in ev_ids:
        errs.append("missing case_id in evidence_refs_json")
    for a in json.loads(row["allocations_json"]):
        sid = a["scope"]["scope_id"]
        if sid not in ev_ids:
            errs.append(f"funded scope {sid} missing from evidence_refs_json")

    # Cutoff check: no post-cutoff delivery_id in evidence
    hidden_ids = {h["delivery_id"] for h in case.hidden_after_cutoff}
    leaked = ev_ids & hidden_ids
    if leaked:
        errs.append(f"post-cutoff delivery leaked: {sorted(leaked)}")

    # Metric math check against deterministic ground truth
    dm = json.loads(row["decision_metrics_json"])
    mby = {(m.ad_id, m.scope_id): m for m in case.metrics}
    for d in dm:
        m = mby.get((d.get("ad_variant_id"), (d.get("scope") or {}).get("scope_id")))
        if not m:
            errs.append(f"unknown metric pair {(d.get('ad_variant_id'), d.get('scope'))}")
            continue
        if d["primary"]["status"] != m.primary_status:
            errs.append(f"primary status mismatch for {m.ad_id}/{m.scope_id}")
        if d["secondary"]["status"] != m.sec_status or d["secondary"]["meets_limit"] != m.meets_limit:
            errs.append(f"secondary mismatch for {m.ad_id}/{m.scope_id}")

    # Optimal allocation check
    exp_al, exp_un, _ = tools.allocate(case)
    got_al = json.loads(row["allocations_json"])
    norm = lambda a: sorted((x["ad_variant_id"], x["scope"]["scope_id"], float(x["allocation_usd"])) for x in a)
    if norm(got_al) != norm(exp_al) or float(row["unallocated_budget_usd"]) != float(exp_un):
        errs.append(f"suboptimal allocation (got {norm(got_al)} unalloc={row['unallocated_budget_usd']}, expected {norm(exp_al)} unalloc={exp_un})")

    if errs:
        return "FAIL", "; ".join(errs)

    alloc_desc = ", ".join(f"{a['ad_variant_id']}@{a['scope']['scope_id']}=${a['allocation_usd']}" for a in got_al) or "none"
    return "PASS", f"Evidence cutoff {case.req['as_of']} respected; {len(dm)} metrics verified; allocations=[{alloc_desc}], unallocated=${row['unallocated_budget_usd']}."


def compare_sample(output_csv: str, sample_output_csv: str) -> dict:
    got = {r["case_id"]: r for r in tools.load_requests(output_csv)}
    exp = {r["case_id"]: r for r in tools.load_requests(sample_output_csv)}
    alloc_ok = unalloc_ok = limit_ok = metric_ok = 0
    total = len(exp)
    for cid, er in exp.items():
        gr = got.get(cid)
        if not gr:
            continue
        norm = lambda a: sorted((x["ad_variant_id"], x["scope"]["scope_id"], float(x["allocation_usd"])) for x in a)
        if norm(json.loads(gr["allocations_json"])) == norm(json.loads(er["allocations_json"])):
            alloc_ok += 1
        if float(gr["unallocated_budget_usd"]) == float(er["unallocated_budget_usd"]):
            unalloc_ok += 1
        gm = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in json.loads(gr["decision_metrics_json"])}
        em = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in json.loads(er["decision_metrics_json"])}
        if all(
            k in gm and gm[k]["secondary"]["meets_limit"] == v["secondary"]["meets_limit"]
            for k, v in em.items()
        ):
            limit_ok += 1
        if all(
            k in gm
            and gm[k]["primary"]["status"] == v["primary"]["status"]
            and gm[k]["secondary"]["status"] == v["secondary"]["status"]
            and gm[k]["secondary"]["value"] == v["secondary"]["value"]
            for k, v in em.items()
        ):
            metric_ok += 1
    return {
        "total": total,
        "alloc_exact": alloc_ok,
        "unalloc_exact": unalloc_ok,
        "limit_checks_exact": limit_ok,
        "metrics_exact": metric_ok,
    }


def write_usage_report(usage_jsonl: str, run_name: str, num_requests: int, out_path: str):
    by_model: dict[str, dict[str, int]] = {}
    if os.path.exists(usage_jsonl):
        with open(usage_jsonl, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if run_name and rec.get("run") != run_name:
                    continue
                m = rec["model"]
                s = by_model.setdefault(m, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
                s["calls"] += 1
                s["input_tokens"] += rec.get("input_tokens", 0)
                s["output_tokens"] += rec.get("output_tokens", 0)
                s["total_tokens"] += rec.get("total_tokens", 0)

    lines = [
        "# Token Usage and Cost Report",
        "",
        f"- **Run:** `{run_name}`",
        f"- **Requests in run:** {num_requests}",
        "- **Provider:** Google Gemini (`google-genai`)",
        "",
        "| Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    tot_calls = tot_in = tot_out = tot_all = 0
    tot_cost = 0.0
    for m, s in sorted(by_model.items()):
        in_p, out_p = PRICING_PER_M.get(m, (0.10, 0.40))
        cost = (s["input_tokens"] * in_p + s["output_tokens"] * out_p) / 1_000_000
        tot_calls += s["calls"]
        tot_in += s["input_tokens"]
        tot_out += s["output_tokens"]
        tot_all += s["total_tokens"]
        tot_cost += cost
        lines.append(f"| `{m}` | {s['calls']} | {s['input_tokens']:,} | {s['output_tokens']:,} | {s['total_tokens']:,} | ${cost:.6f} |")

    lines.append(f"| **Total** | **{tot_calls}** | **{tot_in:,}** | **{tot_out:,}** | **{tot_all:,}** | **${tot_cost:.6f}** |")
    lines += [
        "",
        f"- **Average tokens per request:** {tot_all / max(num_requests, 1):.1f}",
        f"- **Estimated cost per request (list rate; free-tier key billed $0):** ${tot_cost / max(num_requests, 1):.6f}",
        "",
    ]
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=os.path.join(tools.DATASET_DIR, "marketing_requests.csv"))
    p.add_argument("--output", default=os.path.join(REPO_ROOT, "output.csv"))
    p.add_argument("--sample-ref", default=None)
    p.add_argument("--run-name", default="scored")
    p.add_argument("--eval-md", default=os.path.join(EVAL_DIR, "evaluation.md"))
    p.add_argument("--usage-md", default=os.path.join(EVAL_DIR, "usage_report.md"))
    args = p.parse_args()

    reqs = tools.load_requests(args.input)
    out_rows = {r["case_id"]: r for r in tools.load_requests(args.output)}
    verdicts = []
    passed = 0
    for r in reqs:
        cid = r["case_id"]
        row = out_rows.get(cid)
        if not row:
            verdicts.append((cid, "FAIL", "missing row in output.csv"))
            continue
        v, reason = evaluate_case(tools.build_case(r), row)
        if v == "PASS":
            passed += 1
        verdicts.append((cid, v, reason))

    lines = [
        "# Evaluation Report",
        "",
        f"- **Input:** `{os.path.relpath(args.input, REPO_ROOT)}` ({len(reqs)} requests)",
        f"- **Output:** `{os.path.relpath(args.output, REPO_ROOT)}`",
        f"- **Passed:** {passed} / {len(reqs)}",
        "",
    ]
    if args.sample_ref:
        cmp_res = compare_sample(args.output, args.sample_ref)
        lines += [
            "## Sample Reference Comparison",
            f"- Allocations exact: {cmp_res['alloc_exact']} / {cmp_res['total']}",
            f"- Unallocated budget exact: {cmp_res['unalloc_exact']} / {cmp_res['total']}",
            f"- Limit checks exact: {cmp_res['limit_checks_exact']} / {cmp_res['total']}",
            f"- Metrics exact: {cmp_res['metrics_exact']} / {cmp_res['total']}",
            "",
        ]
        print("SAMPLE_CMP:", json.dumps(cmp_res))

    lines += ["## Per-Case Verdicts", "", "| case_id | Verdict | Reason |", "| --- | --- | --- |"]
    for cid, v, reason in verdicts:
        lines.append(f"| `{cid}` | **{v}** | {reason} |")

    with open(args.eval_md, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")

    write_usage_report(os.path.join(CODE_DIR, "traces", "usage.jsonl"), args.run_name, len(reqs), args.usage_md)
    print(f"EVAL: {passed}/{len(reqs)} PASS -> {args.eval_md}")


if __name__ == "__main__":
    main()
