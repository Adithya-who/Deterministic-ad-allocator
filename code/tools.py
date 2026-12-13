"""Deterministic data and math engine for the campaign-allocation agent.

Every number that reaches output.csv (metrics, caps, allocations, budget
balance) is computed here from the SQLite files under ``dataset/``. The LLM in
``agent.py`` only writes narrative fields on top of these facts.

Cutoff rule: a record is visible only if its date is on or before the
request's ``as_of`` (``delivery_date`` for deliveries, ``reported_on`` for
reports/tests/limits/segments, and ``effective_on`` for ad limits). For
repeated snapshots, the latest visible one wins. A visible snapshot with a
NULL count and a ``settles_on`` date is treated as ``pending``.
"""
from __future__ import annotations

import csv
import functools
import glob
import os
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.environ.get("DATASET_DIR", os.path.join(REPO_ROOT, "dataset"))

DBS = [
    "case_scopes", "ad_limits", "ads", "delivery_report", "outcome_reports",
    "secondary_reports", "ab_tests", "video_segment_metrics",
]


# --------------------------------------------------------------------------
# Raw loading (cached, whole tables are small)
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def table(name: str) -> tuple[dict, ...]:
    con = sqlite3.connect(os.path.join(DATASET_DIR, f"{name}.sqlite"))
    con.row_factory = sqlite3.Row
    rows = tuple(dict(r) for r in con.execute(f'SELECT * FROM "{name}"'))
    con.close()
    return rows


@functools.lru_cache(maxsize=None)
def index(name: str, key: str) -> dict[Any, list[dict]]:
    out: dict[Any, list[dict]] = {}
    for r in table(name):
        out.setdefault(r[key], []).append(r)
    return out


@functools.lru_cache(maxsize=None)
def briefs() -> dict[str, dict]:
    """campaign_id -> {path, brand_file, text}. Matched on the 'Campaign ID' line."""
    out = {}
    for path in glob.glob(os.path.join(DATASET_DIR, "campaign_briefs", "*.md")):
        text = open(path, encoding="utf-8").read()
        m = re.search(r"Campaign ID\*\*\s*`(campaign_\d+)`", text)
        if m:
            out[m.group(1)] = {"path": path, "file": os.path.basename(path), "text": text}
    return out


def load_requests(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _num(v: str | None) -> float | None:
    if v is None or str(v).strip() == "":
        return None
    return float(v)


def r2(x: float | None) -> float | None:
    return None if x is None else round(x + 0.0, 2)


def clean_num(x: float | None):
    """Render whole floats as ints (55.0 -> 55) like the worked samples."""
    if x is None:
        return None
    x = round(x, 2)
    return int(x) if float(x).is_integer() else x


# --------------------------------------------------------------------------
# Cutoff helpers
# --------------------------------------------------------------------------
def latest_visible(rows: list[dict], as_of: str, date_key: str = "reported_on") -> dict | None:
    vis = [r for r in rows if r[date_key] <= as_of]
    return max(vis, key=lambda r: r[date_key]) if vis else None


# --------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------
@dataclass
class Metric:
    ad_id: str
    scope_id: str
    delivery_ids: list[str]
    spend_usd: float
    outcomes: int | None
    outcome_status: str  # confirmed | pending | unavailable
    outcome_report_ids: list[str]
    outcome_settles_on: str | None
    primary_value: float | None
    primary_status: str
    sec_num: int | None
    sec_den: int | None
    sec_value: float | None
    sec_status: str
    sec_report_ids: list[str]
    sec_settles_on: str | None
    sec_window_days: int | None
    meets_limit: bool | None
    funnel: dict = field(default_factory=dict)
    impressions: int = 0
    clicks: int = 0
    measurement_definitions: list[str] = field(default_factory=list)


@dataclass
class Case:
    req: dict
    brief: dict | None
    scopes: list[dict]
    metrics: list[Metric]
    caps: dict  # (ad_id, scope_id) -> {"cap": float|None, "sources": [...]} ; scope-level under (None, scope)
    ads: dict
    ab_tests: list[dict]
    video_segments: list[dict]
    peer: list[dict]
    hidden_after_cutoff: list[dict]

    @property
    def case_id(self) -> str:
        return self.req["case_id"]

    @property
    def budget(self) -> float:
        return float(self.req["budget_usd"])


# --------------------------------------------------------------------------
# Request-text & ad-limit constraint parsers
# --------------------------------------------------------------------------
def parse_signed_contributions(req: dict, scopes: list[dict]) -> dict[str, float]:
    """Extract per-ad outcome_value_usd from question or visible ad_limits."""
    as_of = req["as_of"]
    q = req["question"]
    out: dict[str, float] = {}
    # 1) "signed contribution terms published and effective on YYYY-MM-DD are $22 ... for ad_09 and $25 for ad_11"
    for m in re.finditer(r"published and effective on (\d{4}-\d{2}-\d{2})\s+are\s+([^.]+)", q, re.I):
        if m.group(1) <= as_of:
            for val, ad_id in re.findall(r"\$([\d,.]+)\s+(?:per [^f]*?\s+)?for\s+(ad_\d+)", m.group(2)):
                out[ad_id] = float(val.replace(",", ""))
    if out:
        return out
    # 2) visible ad_limits.reason: "Contribution is $9.20 per qualifying order"
    for s in scopes:
        for l in index("ad_limits", "scope_id").get(s["scope_id"], []):
            if l["reported_on"] <= as_of and l["effective_on"] <= as_of:
                m = re.search(r"[Cc]ontribution(?:\s+is)?\s+\$([\d,.]+)", l["reason"] or "")
                if m:
                    out[l["ad_id"]] = float(m.group(1).replace(",", ""))
    return out


def parse_shared_cap(req: dict) -> tuple[set[str], float] | None:
    q = req["question"]
    m_ads = re.search(r"shared cap covers\s+(.+?)\s+together", q, re.I)
    if not m_ads:
        return None
    ads = set(re.findall(r"ad_\d+", m_ads.group(1)))
    caps = []
    for m in re.finditer(r"shared cap published and effective on (\d{4}-\d{2}-\d{2})\s+(?:was|is)\s+\$([\d,.]+)", q, re.I):
        if m.group(1) <= req["as_of"]:
            caps.append((m.group(1), float(m.group(2).replace(",", ""))))
    if ads and caps:
        caps.sort()
        return ads, caps[-1][1]
    return None


def parse_min_outcomes(req: dict) -> int | None:
    m = re.search(r"Require at least (\d+) confirmed outcomes", req["question"], re.I)
    return int(m.group(1)) if m else None


def parse_creative_requirement(req: dict) -> list[str]:
    m = re.search(r"Placement approval requires the shipped creative to use\s+([^.]+)", req["question"], re.I)
    if not m:
        return []
    stop = {"creative", "and", "copy", "visual", "the", "a", "an", "with", "for", "explainer", "wording"}
    tokens = [t for t in re.split(r"[^a-z0-9]+", m.group(1).lower()) if len(t) > 2 and t not in stop]
    return tokens


def ad_matches_requirement(ad: dict, tokens: list[str]) -> bool:
    if not tokens:
        return True
    hay = f"{ad.get('media_path','')} {ad.get('ad_copy','')} {ad.get('cta','')}".lower()
    return sum(1 for t in tokens if t in hay) >= max(1, (len(tokens) + 1) // 2)


def parse_worst_case_audit(req: dict) -> tuple[bool, float] | None:
    """Return (passes_worst_case, worst_case_pct) for unresolved-cohort audit questions."""
    q = req["question"]
    m = re.search(
        r"fixed (\d+)-checkout cohort:\s*(\d+) have been adjudicated and (\w+) are unresolved.*?"
        r"records (\d+) misroutes? among the \d+ adjudicated",
        q, re.I | re.S,
    )
    if not m:
        return None
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    denom = int(m.group(1))
    unres = int(m.group(3)) if m.group(3).isdigit() else words.get(m.group(3).lower(), 0)
    k = int(m.group(4))
    worst_pct = round(100.0 * (k + unres) / denom, 2)
    limit = float(req["secondary_limit_pct"])
    return (worst_pct <= limit + 1e-9), worst_pct


# --------------------------------------------------------------------------
# Metric computation
# --------------------------------------------------------------------------
def primary_from(
    objective: str, spend: float, outcomes: int | None, req: dict,
    ad_value: float | None = None,
) -> float | None:
    if outcomes is None:
        return None
    if objective == "cost_per_outcome":
        return r2(spend / outcomes) if outcomes > 0 else None
    if objective == "max_confirmed_outcomes":
        return outcomes
    if objective == "net_value":
        value = ad_value if ad_value is not None else (_num(req.get("outcome_value_usd")) or 0.0)
        incentive = _num(req.get("incentive_cost_usd")) or 0.0
        return r2(outcomes * (value - incentive) - spend)
    raise ValueError(objective)


def passes(value: float | None, op: str, limit: float) -> bool | None:
    if value is None:
        return None
    return value <= limit + 1e-9 if op == "<=" else value >= limit - 1e-9


def compute_metric(
    req: dict, ad_id: str, scope_id: str, deliveries: list[dict],
    ad_value: float | None = None,
) -> Metric:
    as_of = req["as_of"]
    event, sec_metric = req["success_event"], req["secondary_metric"]
    op, limit = req["secondary_operator"], float(req["secondary_limit_pct"])
    spend = sum(d["spend_usd"] for d in deliveries)
    outcomes, o_status, o_ids, o_settle, mdefs = 0, "confirmed", [], None, []
    num = den = 0
    s_status, s_ids, s_settle, s_window = "confirmed", [], None, None
    funnel: dict[str, int] = {}
    for d in deliveries:
        outs = index("outcome_reports", "delivery_id").get(d["delivery_id"], [])
        by_event: dict[str, list[dict]] = {}
        for o in outs:
            by_event.setdefault(o["event"], []).append(o)
        for ev, rows in by_event.items():
            if ev == event:
                continue
            lv = latest_visible(rows, as_of)
            if lv and lv["count"] is not None and lv["stage"] == "funnel":
                funnel[ev] = funnel.get(ev, 0) + lv["count"]
        lv = latest_visible(by_event.get(event, []), as_of)
        if lv is None:
            o_status = "unavailable" if o_status != "pending" else o_status
            outcomes = None if o_status == "unavailable" else outcomes
        else:
            o_ids.append(lv["report_id"])
            if lv["measurement_definition"]:
                mdefs.append(lv["measurement_definition"])
            if lv["count"] is None:
                o_status, o_settle = "pending", lv["settles_on"]
            elif outcomes is not None:
                outcomes += lv["count"]
        secs = [s for s in index("secondary_reports", "delivery_id").get(d["delivery_id"], []) if s["metric"] == sec_metric]
        ls = latest_visible(secs, as_of)
        if ls is None:
            if s_status != "pending":
                s_status = "unavailable"
        else:
            s_ids.append(ls["report_id"])
            s_window = ls["window_days"]
            if ls["numerator"] is None:
                s_status, s_settle = "pending", ls["settles_on"]
            elif s_status == "confirmed":
                num += ls["numerator"]
                den += ls["denominator"] or 0
    if o_status != "confirmed":
        outcomes_val = None
    else:
        outcomes_val = outcomes
    p_val = primary_from(req["objective"], spend, outcomes_val, req, ad_value=ad_value)
    p_status = o_status if p_val is not None or o_status != "confirmed" else "unavailable"
    if s_status == "confirmed" and den > 0:
        s_val = r2(100.0 * num / den)
    else:
        s_val = None
        if s_status == "confirmed":
            s_status = "unavailable"
    return Metric(
        ad_id=ad_id, scope_id=scope_id, delivery_ids=[d["delivery_id"] for d in deliveries],
        spend_usd=spend, outcomes=outcomes_val, outcome_status=o_status, outcome_report_ids=o_ids,
        outcome_settles_on=o_settle, primary_value=p_val, primary_status=p_status,
        sec_num=num if s_status == "confirmed" else None, sec_den=den if s_status == "confirmed" else None,
        sec_value=s_val, sec_status=s_status, sec_report_ids=s_ids, sec_settles_on=s_settle,
        sec_window_days=s_window, meets_limit=passes(s_val, op, limit) if s_status == "confirmed" else None,
        funnel=funnel, impressions=sum(d["impressions"] for d in deliveries),
        clicks=sum(d["clicks"] for d in deliveries), measurement_definitions=mdefs,
    )


# --------------------------------------------------------------------------
# Caps
# --------------------------------------------------------------------------
def ad_limit(req: dict, ad_id: str, scope_id: str) -> dict | None:
    as_of = req["as_of"]
    rows = [l for l in index("ad_limits", "scope_id").get(scope_id, []) if l["ad_id"] == ad_id]
    rows = [l for l in rows if l["reported_on"] <= as_of and l["effective_on"] <= as_of]
    if not rows:
        return None
    return max(rows, key=lambda l: (l["effective_on"], l["reported_on"], l["limit_id"]))


def spend_cap(req: dict, scope: dict, ad_id: str, metric: Metric | None) -> tuple[float | None, list[str]]:
    """Hard cap in USD = min(scope cap, ad-limit max_spend, remaining_capacity x cost/outcome)."""
    caps, src = [], []
    if scope.get("max_spend_usd") is not None:
        caps.append(scope["max_spend_usd"]); src.append(scope["scope_id"])
    lim = ad_limit(req, ad_id, scope["scope_id"])
    if lim:
        if lim["max_spend_usd"] is not None:
            caps.append(lim["max_spend_usd"]); src.append(lim["limit_id"])
        if lim["remaining_capacity"] is not None and metric and metric.outcomes:
            # remaining_capacity is a count of outcomes the operation can still absorb;
            # convert it to USD at the observed cost per outcome.
            caps.append(lim["remaining_capacity"] * metric.spend_usd / metric.outcomes); src.append(lim["limit_id"])
    return (min(caps) if caps else None), src


# --------------------------------------------------------------------------
# Case assembly
# --------------------------------------------------------------------------
def build_case(req: dict) -> Case:
    as_of = req["as_of"]
    scopes = sorted(index("case_scopes", "case_id").get(req["case_id"], []), key=lambda s: s["scope_id"])
    ad_values = parse_signed_contributions(req, scopes) if req["objective"] == "net_value" else {}
    ads = {a["ad_id"]: a for a in table("ads")}
    metrics, hidden, case_deliveries = [], [], []
    for s in scopes:
        dels = index("delivery_report", "scope_id").get(s["scope_id"], [])
        hidden += [{"delivery_id": d["delivery_id"], "delivery_date": d["delivery_date"]} for d in dels if d["delivery_date"] > as_of]
        vis = [d for d in dels if d["delivery_date"] <= as_of]
        case_deliveries += vis
        by_ad: dict[str, list[dict]] = {}
        for d in vis:
            by_ad.setdefault(d["ad_id"], []).append(d)
        for ad_id, ds in sorted(by_ad.items()):
            metrics.append(compute_metric(req, ad_id, s["scope_id"], ds, ad_value=ad_values.get(ad_id)))
    del_ids = {d["delivery_id"] for d in case_deliveries}
    # A/B tests touching this case's deliveries, visible by cutoff
    comp_ids = {t["comparison_id"] for t in table("ab_tests") if t["delivery_id"] in del_ids}
    tests = []
    for cid in sorted(comp_ids):
        rows = [t for t in table("ab_tests") if t["comparison_id"] == cid]
        tests.append({"comparison_id": cid, "visible": all(t["reported_on"] <= as_of for t in rows), "rows": rows})
    segs = [v for v in table("video_segment_metrics") if v["delivery_id"] in del_ids and v["reported_on"] <= as_of]
    # Peer benchmark ads for the same client campaign
    peer = []
    for a in table("ads"):
        if a["ad_source"] == "peer" and a["campaign_id"] == req["campaign_id"]:
            pdels = [d for d in index("delivery_report", "ad_id").get(a["ad_id"], []) if d["delivery_date"] <= as_of]
            entries = []
            for d in pdels:
                sc = next((x for x in table("case_scopes") if x["scope_id"] == d["scope_id"]), None)
                outs = []
                for o in index("outcome_reports", "delivery_id").get(d["delivery_id"], []):
                    if o["reported_on"] <= as_of:
                        outs.append({k: o[k] for k in ("report_id", "event", "stage", "count", "reported_on", "settles_on", "measurement_definition")})
                entries.append({"delivery": d, "scope": sc, "outcomes": outs})
            peer.append({"ad": a, "deliveries": entries})
    caps = {}
    mby = {(m.ad_id, m.scope_id): m for m in metrics}
    for s in scopes:
        for ad_id in {m.ad_id for m in metrics if m.scope_id == s["scope_id"]}:
            caps[(ad_id, s["scope_id"])] = spend_cap(req, s, ad_id, mby.get((ad_id, s["scope_id"])))
    rel_ads = {m.ad_id for m in metrics} | {p["ad"]["ad_id"] for p in peer}
    rel_ads |= {a["ad_id"] for a in table("ads") if a["campaign_id"] == req["campaign_id"]}
    return Case(
        req=req, brief=briefs().get(req["campaign_id"]), scopes=scopes, metrics=metrics, caps=caps,
        ads={k: ads[k] for k in sorted(rel_ads) if k in ads}, ab_tests=tests, video_segments=segs,
        peer=peer, hidden_after_cutoff=hidden,
    )


# --------------------------------------------------------------------------
# Allocation
# --------------------------------------------------------------------------
def efficiency(objective: str, m: Metric) -> float:
    """Return-per-dollar used to rank candidates (higher is better).

    cost_per_outcome -> outcomes per dollar (1 / CPO); net_value -> net
    contribution per dollar of observed spend; max_confirmed_outcomes ->
    outcomes per dollar (ties broken by raw count).
    """
    if objective == "cost_per_outcome":
        return 1.0 / m.primary_value if m.primary_value else 0.0
    if objective == "net_value":
        return m.primary_value / m.spend_usd if m.spend_usd else 0.0
    return (m.outcomes or 0) / m.spend_usd if m.spend_usd else float(m.outcomes or 0)


def allocate(case: Case) -> tuple[list[dict], float, list[dict]]:
    """Greedy fill: best eligible, limit-passing (ad, scope) pairs first.

    Enforces scope eligibility, secondary limits, per-ad/scope caps, shared
    caps, minimum confirmed outcome floors, placement creative requirements,
    worst-case audit rules, and full-budget reservation alternatives.
    """
    req, obj = case.req, case.req["objective"]
    scopes = {s["scope_id"]: s for s in case.scopes}
    min_out = parse_min_outcomes(req)
    creative_tokens = parse_creative_requirement(req)
    shared = parse_shared_cap(req)
    audit = parse_worst_case_audit(req)
    full_budget_alt = "reservations are full-budget alternatives" in req["question"].lower()
    ad_values = parse_signed_contributions(req, case.scopes) if obj == "net_value" else {}
    incentive = _num(req.get("incentive_cost_usd")) or 0.0

    decisions, candidates = [], []
    for m in case.metrics:
        s = scopes[m.scope_id]
        cap, cap_src = case.caps.get((m.ad_id, m.scope_id), (None, []))
        reason = None
        if not s["eligible"]:
            reason = "scope not eligible"
        elif m.primary_status != "confirmed" or m.primary_value is None:
            reason = f"primary metric {m.primary_status}"
        elif m.meets_limit is not True:
            # Check worst-case audit exception (e.g. case_642/643 where pending cohort has a bounded worst-case rate)
            if audit and m.sec_status == "pending" and audit[0]:
                pass
            else:
                reason = f"secondary {m.sec_status}" + ("" if m.meets_limit is None else " fails limit")
        elif cap is not None and cap <= 0:
            reason = "no spend capacity"
        elif min_out is not None and (m.outcomes or 0) < min_out:
            reason = f"fewer than {min_out} confirmed outcomes"
        elif creative_tokens and not ad_matches_requirement(case.ads.get(m.ad_id, {}), creative_tokens):
            reason = "creative does not match placement requirement"
        elif obj == "net_value":
            if full_budget_alt:
                res_price = cap if cap is not None else case.budget
                proj_out = int((res_price * (m.outcomes or 0) / m.spend_usd) + 1e-9) if m.spend_usd else 0
                val = ad_values.get(m.ad_id, _num(req.get("outcome_value_usd")) or 0.0)
                proj_net = proj_out * (val - incentive) - res_price
                if proj_net <= 0:
                    reason = "projected net value non-positive"
            elif m.primary_value <= 0:
                reason = "non-positive net value"
        decisions.append({"ad_id": m.ad_id, "scope_id": m.scope_id, "cap": cap, "cap_sources": cap_src, "skip_reason": reason})
        if reason is None:
            candidates.append((m, cap))

    remaining = case.budget
    scope_left = {sid: (s["max_spend_usd"] if s["max_spend_usd"] is not None else float("inf")) for sid, s in scopes.items()}
    shared_left = shared[1] if shared else float("inf")
    allocations = []

    if full_budget_alt and candidates:
        def proj_nv(mc):
            m, cap = mc
            res_price = cap if cap is not None else case.budget
            proj_out = int((res_price * (m.outcomes or 0) / m.spend_usd) + 1e-9) if m.spend_usd else 0
            val = ad_values.get(m.ad_id, _num(req.get("outcome_value_usd")) or 0.0)
            return proj_out * (val - incentive) - res_price
        candidates.sort(key=lambda mc: (-proj_nv(mc), mc[0].scope_id, mc[0].ad_id))
        candidates = candidates[:1]
    else:
        candidates.sort(key=lambda mc: (-efficiency(obj, mc[0]), mc[0].scope_id, mc[0].ad_id))

    for m, cap in candidates:
        pair_cap = float("inf") if cap is None else cap
        sh_cap = shared_left if (shared and m.ad_id in shared[0]) else float("inf")
        amt = min(pair_cap, scope_left[m.scope_id], sh_cap, remaining)
        amt = float(int(amt + 1e-9)) if amt != float("inf") else 0.0
        if amt <= 0:
            continue
        allocations.append({"ad_variant_id": m.ad_id, "scope": {"scope_id": m.scope_id}, "allocation_usd": clean_num(amt)})
        remaining -= amt
        scope_left[m.scope_id] -= amt
        if shared and m.ad_id in shared[0]:
            shared_left -= amt
        for d in decisions:
            if d["ad_id"] == m.ad_id and d["scope_id"] == m.scope_id:
                d["funded_usd"] = clean_num(amt)
    return allocations, clean_num(remaining), decisions
