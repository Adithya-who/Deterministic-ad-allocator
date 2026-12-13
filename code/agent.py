"""Rate-limit-safe single-agent synthesizer + hard deterministic post-validator.

Uses ``tools.py`` for all data loading, cutoff enforcement, metric math,
spend caps, and budget allocation. Calls Gemini via ``google-genai`` in batches
of 5 text-only cases per request (``gemini-3.1-flash-lite``) or single-case
multimodal mode (``gemini-3.1-flash-lite``) when creative media inspection is
requested, with exponential backoff on 429/503, per-case disk checkpointing,
and exact token/call logging to ``code/traces/usage.jsonl``.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import ssl
import sys
import time
from datetime import datetime, timezone
from typing import Any

# pyrefly: ignore[missing-import]
from dotenv import load_dotenv
from google import genai
# pyrefly: ignore[missing-import]
from google.genai import types

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import tools  # noqa: E402

REPO_ROOT = os.path.dirname(CODE_DIR)
TRACES_DIR = os.path.join(CODE_DIR, "traces")

load_dotenv(os.path.join(REPO_ROOT, ".env"))

TEXT_MODEL = os.environ.get("GEMINI_TEXT_MODEL", "gemini-3.1-flash-lite")
MEDIA_MODEL = os.environ.get("GEMINI_MEDIA_MODEL", "gemini-3.1-flash-lite")

OUTPUT_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


# --------------------------------------------------------------------------
# Deterministic JSON builders (metrics, evidence seeds, baseline comparisons)
# --------------------------------------------------------------------------
def build_decision_metrics(case: tools.Case) -> list[dict]:
    req = case.req
    op, limit = req["secondary_operator"], float(req["secondary_limit_pct"])
    unit = "USD" if req["objective"] in ("cost_per_outcome", "net_value") else "count"
    out = []
    for m in case.metrics:
        sec: dict[str, Any] = {
            "name": req["secondary_metric"],
            "value": m.sec_value,
            "unit": "percent",
            "status": m.sec_status,
            "operator": op,
            "limit": tools.clean_num(limit),
            "meets_limit": m.meets_limit,
        }
        if m.sec_num is not None:
            sec["numerator"] = m.sec_num
            sec["denominator"] = m.sec_den
        item: dict[str, Any] = {
            "ad_variant_id": m.ad_id,
            "scope": {"scope_id": m.scope_id},
            "spend_usd": round(m.spend_usd, 2),
            "qualifying_outcomes": m.outcomes,
            "primary": {
                "name": req["objective"],
                "value": tools.clean_num(m.primary_value) if req["objective"] == "max_confirmed_outcomes" else m.primary_value,
                "unit": unit,
                "status": m.primary_status,
            },
            "secondary": sec,
        }
        out.append(item)
    return out


def build_seed_evidence(case: tools.Case, allocations: list[dict]) -> list[dict]:
    req = case.req
    refs: list[dict] = [{
        "source_id": case.case_id,
        "detail": f"Objective {req['objective']}, budget ${tools.clean_num(case.budget)}, cutoff {req['as_of']}, limit {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%.",
    }]
    seen = {case.case_id}
    for s in case.scopes:
        if s["scope_id"] not in seen:
            seen.add(s["scope_id"])
            cap_str = f"${tools.clean_num(s['max_spend_usd'])}" if s["max_spend_usd"] is not None else "no scope cap"
            refs.append({
                "source_id": s["scope_id"],
                "detail": f"{s['region'] or s['country']} ({s['audience']}), eligible={s['eligible']}, {cap_str}.",
            })
    for m in case.metrics:
        for oid in m.outcome_report_ids:
            if oid not in seen:
                seen.add(oid)
                refs.append({"source_id": oid, "detail": f"{m.ad_id} in {m.scope_id}: {m.outcomes} {req['success_event']} ({m.outcome_status})."})
        for sid in m.sec_report_ids:
            if sid not in seen:
                seen.add(sid)
                detail = (
                    f"{m.ad_id} in {m.scope_id}: {m.sec_num}/{m.sec_den} ({m.sec_value}%)."
                    if m.sec_status == "confirmed"
                    else f"{m.ad_id} in {m.scope_id}: {req['secondary_metric']} {m.sec_status}" + (f", settles {m.sec_settles_on}." if m.sec_settles_on else ".")
                )
                refs.append({"source_id": sid, "detail": detail})
    for s in case.scopes:
        for l in tools.index("ad_limits", "scope_id").get(s["scope_id"], []):
            if l["reported_on"] <= req["as_of"] and l["effective_on"] <= req["as_of"] and l["limit_id"] not in seen:
                seen.add(l["limit_id"])
                refs.append({"source_id": l["limit_id"], "detail": l["reason"]})
    for t in case.ab_tests:
        if t["visible"] and t["comparison_id"] not in seen:
            seen.add(t["comparison_id"])
            refs.append({"source_id": t["comparison_id"], "detail": f"Completed comparison across {[r['arm_id'] for r in t['rows']]}."})
    for v in case.video_segments[:4]:
        if v["segment_report_id"] not in seen:
            seen.add(v["segment_report_id"])
            refs.append({
                "source_id": v["segment_report_id"],
                "detail": f"Video {v['segment_start_ms']/1000:.1f}s-{v['segment_end_ms']/1000:.1f}s: {v['playbacks_at_start']}->{v['playbacks_at_end']} playbacks, {v['cta_clicks']} CTA clicks.",
            })
    return refs


def case_payload_for_llm(case: tools.Case, allocations: list[dict], unallocated: int | float, decisions: list[dict]) -> dict:
    """Compact, lossless dossier passed to Gemini so tokens stay low."""
    req = case.req
    brief_summary = ""
    if case.brief:
        brief_summary = "\n".join(case.brief["text"].splitlines()[:18])
    return {
        "case_id": case.case_id,
        "question": req["question"],
        "as_of": req["as_of"],
        "decision_deadline": req["decision_deadline"],
        "budget_usd": tools.clean_num(case.budget),
        "objective": req["objective"],
        "success_event": req["success_event"],
        "secondary_constraint": f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%",
        "brief_excerpt": brief_summary,
        "computed_allocations": allocations,
        "unallocated_budget_usd": unallocated,
        "scopes": [
            {k: s[k] for k in ("scope_id", "country", "region", "audience", "platform", "channel", "os", "language", "age_band", "eligible", "max_spend_usd") if s.get(k) is not None}
            for s in case.scopes
        ],
        "metrics_summary": [
            {
                "ad_id": m.ad_id, "scope_id": m.scope_id, "delivery_ids": m.delivery_ids,
                "spend_usd": round(m.spend_usd, 2), "outcomes": m.outcomes, "outcome_status": m.outcome_status,
                "primary": m.primary_value, "sec_num": m.sec_num, "sec_den": m.sec_den,
                "sec_pct": m.sec_value, "sec_status": m.sec_status, "sec_settles_on": m.sec_settles_on,
                "meets_limit": m.meets_limit,
                "skip_reason": next((d["skip_reason"] for d in decisions if d["ad_id"] == m.ad_id and d["scope_id"] == m.scope_id), None),
            }
            for m in case.metrics
        ],
        "ad_limits": [
            {k: l[k] for k in ("limit_id", "scope_id", "ad_id", "max_spend_usd", "remaining_capacity", "effective_on", "reason") if l.get(k) is not None}
            for s in case.scopes
            for l in tools.index("ad_limits", "scope_id").get(s["scope_id"], [])
            if l["reported_on"] <= req["as_of"] and l["effective_on"] <= req["as_of"]
        ],
        "ads": [
            {k: a[k] for k in ("ad_id", "ad_source", "brand", "ad_copy", "cta", "media_path") if a.get(k)}
            for a in case.ads.values()
        ],
        "ab_tests": [
            {
                "comparison_id": t["comparison_id"],
                "arms": [
                    {"arm_id": r["arm_id"], "delivery_id": r["delivery_id"], "changed_element": r["changed_element"], "held_fixed": r["held_fixed"]}
                    for r in t["rows"]
                ],
            }
            for t in case.ab_tests if t["visible"]
        ],
        "video_segments": [
            {
                "segment_report_id": v["segment_report_id"], "delivery_id": v["delivery_id"],
                "start_s": round(v["segment_start_ms"] / 1000, 2), "end_s": round(v["segment_end_ms"] / 1000, 2),
                "playbacks_start": v["playbacks_at_start"], "playbacks_end": v["playbacks_at_end"], "cta_clicks": v["cta_clicks"],
            }
            for v in case.video_segments
        ],
        "peer_benchmarks": [
            {
                "ad_id": p["ad"]["ad_id"], "brand": p["ad"]["brand"], "ad_copy": p["ad"]["ad_copy"],
                "deliveries": [
                    {
                        "delivery_id": d["delivery"]["delivery_id"],
                        "region": d["scope"]["region"] if d["scope"] else None,
                        "spend_usd": d["delivery"]["spend_usd"],
                        "outcomes": [{"event": o["event"], "stage": o["stage"], "count": o["count"], "def": o["measurement_definition"]} for o in d["outcomes"]],
                    }
                    for d in p["deliveries"][:2]
                ],
            }
            for p in case.peer
        ],
    }


def needs_media(case: tools.Case) -> bool:
    """True when the question asks about visual/video creative details and no segment table covers it."""
    q = case.req["question"].lower()
    visual_cue = any(w in q for w in ("image", "photo", "picture", "visual", "frame", "scene", "shot", "video", "timestamp", "opening"))
    return visual_cue and any(a["media_path"] for a in case.ads.values()) and not case.video_segments


# --------------------------------------------------------------------------
# Gemini caller with exponential backoff & usage logging
# --------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a senior marketing analytics strategist.
You receive deterministic, pre-verified case dossiers (already filtered by as_of cutoff, with exact metrics, caps, and allocations computed).
Do NOT alter computed_allocations or unallocated_budget_usd.

For EACH case in the input array, return a JSON object with:
- "case_id": string
- "creative_recommendations_json": array of objects (empty [] if the question does not ask for creative edits/recommendations/new creatives). Each object:
  {"ad_variant_id": "ad_XX" or null, "element": str, "proposed_change": str, "reference": str (optional: timestamp like "00:03-00:04", image detail, or copy quote), "reason": str, "source_id": str (optional)}
- "comparisons_json": array of objects (empty [] if no A/B test in dossier and no test is proposed/asked).
  - For analyzed tests in ab_tests: {"status": "analyzed", "comparison_id": str, "arms": [arm_ids], "varied": [str], "held_fixed": [str], "finding": str}
  - For proposed tests: {"status": "proposed", "comparison_id": null, "arms": [str, str], "varied": [str], "held_fixed": [str], "decision_rule": str, and if prices/deadlines are given include "estimated_cost_usd": number, "available_for_test_usd": number, "fits_budget": bool, and "fits_deadline": bool when a test deadline is stated}
- "additional_evidence_refs": array of {"source_id": str, "detail": str} for any extra creative/comparison/peer/delivery nuance not already obvious from report IDs.
- "rationale": concise 1-3 sentence explanation answering the client's specific question, citing exact numbers, caps, pending dates, and why unallocated budget remains or why a variant was skipped.

Return a JSON array of objects, one per input case, in the exact same order."""


def call_gemini(
    client: genai.Client,
    model: str,
    contents: Any,
    run_name: str,
    case_ids: list[str],
    min_interval_s: float = 4.5,
    last_call_ts: list[float] | None = None,
) -> list[dict]:
    if last_call_ts and last_call_ts[0] > 0:
        wait = min_interval_s - (time.monotonic() - last_call_ts[0])
        if wait > 0:
            time.sleep(wait)

    delay = 3.0
    for attempt in range(7):
        t0 = time.monotonic()
        try:
            resp = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            if last_call_ts is not None:
                last_call_ts[0] = time.monotonic()
            um = getattr(resp, "usage_metadata", None)
            in_tok = getattr(um, "prompt_token_count", 0) or 0
            out_tok = getattr(um, "candidates_token_count", 0) or 0
            tot_tok = getattr(um, "total_token_count", in_tok + out_tok) or (in_tok + out_tok)
            os.makedirs(TRACES_DIR, exist_ok=True)
            with open(os.path.join(TRACES_DIR, "usage.jsonl"), "a", encoding="utf-8") as uf:
                uf.write(json.dumps({
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "run": run_name,
                    "model": model,
                    "case_ids": case_ids,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "total_tokens": tot_tok,
                    "latency_ms": int((time.monotonic() - t0) * 1000),
                }) + "\n")
            data = json.loads(resp.text)
            if isinstance(data, dict):
                data = [data]
            return data if isinstance(data, list) else []
        except Exception as e:
            msg = str(e)
            if ("429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg or "UNAVAILABLE" in msg) and attempt < 6:
                time.sleep(delay)
                delay = min(delay * 2, 64.0)
                continue
            raise
    return []


# --------------------------------------------------------------------------
# Hard Post-Validator
# --------------------------------------------------------------------------
def validate_row(case: tools.Case, row: dict) -> list[str]:
    errs = []
    req = case.req
    budget = case.budget
    scopes = {s["scope_id"]: s for s in case.scopes}
    mby = {(m.ad_id, m.scope_id): m for m in case.metrics}
    audit = tools.parse_worst_case_audit(req)
    shared = tools.parse_shared_cap(req)

    for col in OUTPUT_HEADER:
        if col not in row:
            errs.append(f"missing column {col}")
    for col in [c for c in OUTPUT_HEADER if c.endswith("_json")]:
        try:
            val = json.loads(row[col])
            if not isinstance(val, list) or not all(isinstance(x, dict) for x in val):
                errs.append(f"{col} is not an array of objects")
        except Exception as e:
            errs.append(f"{col} invalid JSON: {e}")
            return errs

    allocs = json.loads(row["allocations_json"])
    unalloc = float(row["unallocated_budget_usd"])
    total_alloc = sum(float(a["allocation_usd"]) for a in allocs)
    if abs(total_alloc + unalloc - budget) > 1e-6:
        errs.append(f"budget mismatch: {total_alloc} + {unalloc} != {budget}")

    scope_spend: dict[str, float] = {}
    shared_spend = 0.0
    for a in allocs:
        ad_id = a.get("ad_variant_id")
        sid = (a.get("scope") or {}).get("scope_id")
        amt = float(a.get("allocation_usd", 0))
        if sid not in scopes or not scopes[sid]["eligible"]:
            errs.append(f"ineligible scope {sid}")
            continue
        m = mby.get((ad_id, sid))
        if not m or m.primary_status != "confirmed":
            errs.append(f"unconfirmed primary for ({ad_id}, {sid})")
        elif m.meets_limit is not True and not (audit and m.sec_status == "pending" and audit[0]):
            errs.append(f"secondary limit failed/pending for ({ad_id}, {sid})")
        cap, _ = case.caps.get((ad_id, sid), (None, []))
        if cap is not None and amt > cap + 1e-6:
            errs.append(f"pair cap exceeded for ({ad_id}, {sid}): {amt} > {cap}")
        scope_spend[sid] = scope_spend.get(sid, 0.0) + amt
        if shared and ad_id in shared[0]:
            shared_spend += amt

    for sid, sp in scope_spend.items():
        sc = scopes[sid]["max_spend_usd"]
        if sc is not None and sp > sc + 1e-6:
            errs.append(f"scope cap exceeded for {sid}: {sp} > {sc}")
    if shared and shared_spend > shared[1] + 1e-6:
        errs.append(f"shared cap exceeded: {shared_spend} > {shared[1]}")
    if not str(row.get("rationale", "")).strip():
        errs.append("empty rationale")
    return errs


def assemble_row(case: tools.Case, allocs: list[dict], unalloc: int | float, decisions: list[dict], llm_item: dict | None) -> dict:
    dm = build_decision_metrics(case)
    ev = build_seed_evidence(case, allocs)
    cre = []
    comp = []
    rationale = ""
    if llm_item:
        if isinstance(llm_item.get("creative_recommendations_json"), list):
            cre = [x for x in llm_item["creative_recommendations_json"] if isinstance(x, dict)]
        if isinstance(llm_item.get("comparisons_json"), list):
            comp = [x for x in llm_item["comparisons_json"] if isinstance(x, dict)]
        seen_ev = {e["source_id"] for e in ev}
        for e in llm_item.get("additional_evidence_refs") or []:
            if isinstance(e, dict) and e.get("source_id") and e.get("detail") and e["source_id"] not in seen_ev:
                seen_ev.add(e["source_id"])
                ev.append({"source_id": str(e["source_id"]), "detail": str(e["detail"])})
        rationale = str(llm_item.get("rationale") or "").strip()

    if not rationale:
        if allocs:
            parts = [f"Fund {a['ad_variant_id']} in {a['scope']['scope_id']} for ${a['allocation_usd']}" for a in allocs]
            rationale = "; ".join(parts) + f". Unallocated budget: ${unalloc}."
        else:
            rationale = f"Leave ${unalloc} unallocated because no eligible placement meets all constraints as of {case.req['as_of']}."

    row = {
        "case_id": case.case_id,
        "allocations_json": json.dumps(allocs, ensure_ascii=False, separators=(",", ":")),
        "unallocated_budget_usd": str(unalloc),
        "decision_metrics_json": json.dumps(dm, ensure_ascii=False, separators=(",", ":")),
        "creative_recommendations_json": json.dumps(cre, ensure_ascii=False, separators=(",", ":")),
        "comparisons_json": json.dumps(comp, ensure_ascii=False, separators=(",", ":")),
        "evidence_refs_json": json.dumps(ev, ensure_ascii=False, separators=(",", ":")),
        "rationale": rationale.replace("\r", " ").replace("\n", " ").strip(),
    }
    errs = validate_row(case, row)
    if errs:
        raise ValueError(f"Post-validation failed for {case.case_id}: {errs}")
    return row


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------
def run_pipeline(input_csv: str, output_csv: str, run_name: str, batch_size: int = 5, rpm: float = 12.0, limit: int | None = None, dry_run: bool = False):
    reqs = tools.load_requests(input_csv)
    if limit is not None:
        reqs = reqs[:limit]

    os.makedirs(TRACES_DIR, exist_ok=True)
    ckpt_path = os.path.join(TRACES_DIR, f"checkpoint_{run_name}.jsonl")
    done: dict[str, dict] = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    done[rec["case_id"]] = rec

    pending_cases: list[tuple[tools.Case, list[dict], Any, list[dict], dict]] = []
    for r in reqs:
        if r["case_id"] in done:
            continue
        c = tools.build_case(r)
        al, un, dec = tools.allocate(c)
        payload = case_payload_for_llm(c, al, un, dec)
        pending_cases.append((c, al, un, dec, payload))

    min_interval = 60.0 / max(rpm, 1.0)
    last_call = [0.0]

    def save_ckpt(row: dict):
        done[row["case_id"]] = row
        with open(ckpt_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    if dry_run:
        for c, al, un, dec, _ in pending_cases:
            save_ckpt(assemble_row(c, al, un, dec, None))
    else:
        client = genai.Client(http_options={"client_args": {"verify": ssl.create_default_context()}})
        media_queue = [item for item in pending_cases if needs_media(item[0])]
        text_queue = [item for item in pending_cases if not needs_media(item[0])]

        for i in range(0, len(text_queue), batch_size):
            batch = text_queue[i : i + batch_size]
            cids = [x[0].case_id for x in batch]
            prompt = json.dumps([x[4] for x in batch], ensure_ascii=False)
            try:
                res = call_gemini(client, TEXT_MODEL, prompt, run_name, cids, min_interval, last_call)
                by_id = {str(x.get("case_id")): x for x in res if isinstance(x, dict)}
            except Exception as e:
                print(f"[WARN] batch {cids} failed ({e}); falling back to deterministic narrative")
                by_id = {}
            for c, al, un, dec, _ in batch:
                save_ckpt(assemble_row(c, al, un, dec, by_id.get(c.case_id)))
            print(f"[text] {len(done)}/{len(reqs)} done", flush=True)

        for c, al, un, dec, payload in media_queue:
            parts: list[Any] = [json.dumps([payload], ensure_ascii=False)]
            for a in c.ads.values():
                mp = a.get("media_path") or ""
                full = os.path.join(tools.DATASET_DIR, mp)
                if mp.lower().endswith(".jpg") and os.path.exists(full) and os.path.getsize(full) < 4_000_000:
                    with open(full, "rb") as img_fh:
                        parts.append(types.Part.from_bytes(data=img_fh.read(), mime_type="image/jpeg"))
            try:
                res = call_gemini(client, MEDIA_MODEL, parts, run_name, [c.case_id], min_interval, last_call)
                item = res[0] if res else None
            except Exception as e:
                print(f"[WARN] media {c.case_id} failed ({e}); falling back to deterministic narrative")
                item = None
            save_ckpt(assemble_row(c, al, un, dec, item))
            print(f"[media] {len(done)}/{len(reqs)} done", flush=True)

    with open(output_csv, "w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=OUTPUT_HEADER, lineterminator="\n")
        w.writeheader()
        for r in reqs:
            w.writerow(done[r["case_id"]])
    print(f"Wrote {len(reqs)} rows to {output_csv}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=os.path.join(tools.DATASET_DIR, "marketing_requests.csv"))
    p.add_argument("--output", default=os.path.join(REPO_ROOT, "output.csv"))
    p.add_argument("--run-name", default="scored")
    p.add_argument("--batch-size", type=int, default=5)
    p.add_argument("--rpm", type=float, default=12.0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    run_pipeline(args.input, args.output, args.run_name, args.batch_size, args.rpm, args.limit, args.dry_run)
