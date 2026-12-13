"""Strict contract & secret-scan verification for output.csv and code/."""
import csv
import json
import os

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(EVAL_DIR)
REPO_ROOT = os.path.dirname(CODE_DIR)

req_path = os.path.join(REPO_ROOT, "dataset", "marketing_requests.csv")
exp_hdr_path = os.path.join(REPO_ROOT, "dataset", "output.csv")
out_path = os.path.join(REPO_ROOT, "output.csv")

req_rows = list(csv.DictReader(open(req_path, encoding="utf-8", newline="")))
raw = open(out_path, "rb").read()
assert b"\r" not in raw, "CR bytes found in output.csv"

hdr = next(csv.reader(open(out_path, encoding="utf-8", newline="")))
exp_hdr = next(csv.reader(open(exp_hdr_path, encoding="utf-8", newline="")))
assert hdr == exp_hdr, f"header mismatch: {hdr} != {exp_hdr}"

out_rows = list(csv.DictReader(open(out_path, encoding="utf-8", newline="")))
assert len(out_rows) == 500, f"expected 500 rows, got {len(out_rows)}"
assert len({r["case_id"] for r in out_rows}) == 500
assert {r["case_id"] for r in req_rows} == {r["case_id"] for r in out_rows}

budgets = {r["case_id"]: float(r["budget_usd"]) for r in req_rows}
for r in out_rows:
    for c in hdr:
        if c.endswith("_json"):
            arr = json.loads(r[c])
            assert isinstance(arr, list) and all(isinstance(x, dict) for x in arr), f"{r['case_id']} {c}"
    al = json.loads(r["allocations_json"])
    tot = sum(float(a["allocation_usd"]) for a in al) + float(r["unallocated_budget_usd"])
    assert abs(tot - budgets[r["case_id"]]) < 1e-6, f"{r['case_id']} budget {tot} != {budgets[r['case_id']]}"
    assert r["rationale"].strip(), f"empty rationale in {r['case_id']}"

for root, _, files in os.walk(CODE_DIR):
    for fn in files:
        if fn.endswith((".py", ".md", ".txt", ".jsonl", ".csv")):
            if fn == "verify_output.py":
                continue
            txt = open(os.path.join(root, fn), encoding="utf-8", errors="ignore").read()
            assert "AIza" not in txt and "GEMINI_API_KEY=" not in txt, f"secret leak in {fn}"

print("STRICT_VERIFY: ALL 500 ROWS & CODE/ SECRET SCAN PASSED")
