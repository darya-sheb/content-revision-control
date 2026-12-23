"""Publish measured historical SLI as trace scores, not import-span durations."""
import argparse
import csv
import hashlib
import inspect
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read_csv(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def measurements(record, row):
    steps = record.get("steps", [])
    calls = [s for s in steps if "api_seconds" in s]
    status = record["technical_status"]
    answer = record.get("answer") or {}
    elapsed = record.get("elapsed_seconds")
    substantive = row["expected"] != "invalid_request"
    score = {
        "model_calls": len(calls),
        "technical_failure": int(status != "ok"),
        "escalation": int(answer.get("outcome") == "needs_human_decision"),
        "outcome_correct": int(row["correct_outcome"] == "True"),
    }
    if elapsed is not None:
        score["local_elapsed_s"] = elapsed
        if substantive:
            score["deadline_success"] = int(status == "ok" and elapsed <= 120)
            if status == "ok":
                score["local_success_s"] = elapsed
    cost = record.get("cost_rub")
    if cost is not None:
        score["cost_rub"] = cost
    elif not calls:
        score["cost_rub"] = 0
    if calls:
        score["llm_total_s"] = sum(s["api_seconds"] for s in calls)
    if record.get("first_schema_ok") is not None:
        score["first_schema_ok"] = int(record["first_schema_ok"])
    # Conditional denominators: actual patch attempts and actual followup searches.
    review = record.get("review_status")
    if review in ("verified_preview", "rejected"):
        score["patch_rejected"] = int(review == "rejected")
    followup = [s["followup"] for s in steps if s.get("followup")]
    # Current workflow permits at most one followup search.
    if len(followup) == 1:
        score["followup_error"] = int(followup[0].get("status") in ("error", "timeout"))
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    index = {(r["run"], r["mode"], r["case"]): r["trace_id"] for r in read_csv(a.traces)}
    scores = []
    groups = defaultdict(list)
    for run in a.runs:
        label = {"final-v4-run1": "r1", "final-v4-run2-holdout": "r2"}.get(run.name)
        if label is None:
            raise ValueError(f"Unknown frozen run: {run.name}")
        for row in read_csv(run / "summary.csv"):
            mode, case = row["mode"], row["case"]
            tid = index[(run.name, mode, case)]
            result = json.loads((run / mode / case / "result.json").read_text(encoding="utf-8"))
            if result["technical_status"] != row["status"]:
                raise ValueError(f"Status mismatch {run.name}/{mode}/{case}")
            for key, value in measurements(result, row).items():
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite measure: {key}")
                name = f"crc_v4_{label}_{mode}_{key}"
                groups[name].append(float(value))
                scores.append((tid, name, float(value)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, values in sorted(groups.items()):
        v = sorted(values)
        summary.append(dict(metric=name, n=len(v), mean=round(mean(v), 6),
                            p50=v[math.ceil(.5*len(v))-1], p95=v[math.ceil(.95*len(v))-1],
                            total=round(sum(v), 6)))
    with a.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print("Scores:", len(scores), "metrics:", len(summary))
    print("Summary:", a.out)
    if a.dry_run:
        return
    from langfuse import get_client
    lf = get_client()
    if not lf.auth_check():
        raise SystemExit("Langfuse auth_check failed")
    if "score_id" not in inspect.signature(lf.create_score).parameters:
        raise SystemExit("SDK does not expose score_id; no scores sent.")
    for i, (tid, name, value) in enumerate(scores, 1):
        sid = hashlib.sha256(f"{tid}:{name}".encode()).hexdigest()
        lf.create_score(trace_id=tid, name=name, value=value, data_type="NUMERIC",
                        score_id=sid, comment="Historical eval measurement; not import duration.")
        if i % 250 == 0:
            print(f"Scores queued: {i}/{len(scores)}", flush=True)
    lf.flush()
    print("Scores queued and flushed:", len(scores))


if __name__ == "__main__":
    main()
