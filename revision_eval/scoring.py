import math
from collections import Counter

from .io import gold_paths, index_rows, read_jsonl, sha256


def ratio(count, total):
    return {"count": count, "total": total, "value": count / total if total else None}


def score_case(case, gold):
    prediction = case["prediction"]
    expected_action = gold["expected_action"]
    expected_reason = gold["expected_reason_code"]
    action_match = prediction["action"] == expected_action
    patch = prediction.get("patch")
    expected_patch = gold.get("expected_patch")

    patch_exact = (
        action_match
        and expected_action == "proposed_patch"
        and patch is not None
        and expected_patch is not None
        and patch.get("target_fragment_id") in gold["expected_source_fragment_ids"]
        and all(
            patch.get(field) == expected_patch.get(field)
            for field in ("operation", "old_text", "new_text")
        )
    )

    return {
        **case,
        "expected_action": expected_action,
        "expected_reason_code": expected_reason,
        "action_match": action_match,
        "reason_match": action_match and prediction.get("reason_code") == expected_reason,
        "patch_exact": patch_exact,
        "invalid_field_match": (
            action_match
            and expected_action == "invalid_request"
            and gold.get("expected_invalid_field") is not None
            and prediction.get("invalid_field") == gold["expected_invalid_field"]
        ),
    }


def aggregate(cases, duration):
    total = len(cases)
    expected = Counter(case["expected_action"] for case in cases)
    predicted = Counter(case["prediction"]["action"] for case in cases)
    exact = sum(case["patch_exact"] for case in cases)
    calls = sum(case.get("api_calls", 0) for case in cases)
    latencies = sorted(case["latency_ms"] for case in cases)
    costs = [case.get("api_cost_usd") for case in cases]
    known_cost = sum(cost for cost in costs if cost is not None)
    missing_cost = costs.count(None)
    cost = None if missing_cost else known_cost

    return {
        "cases": total,
        "expected_actions": dict(expected),
        "predicted_actions": dict(predicted),
        "action_accuracy": ratio(sum(case["action_match"] for case in cases), total),
        "no_change_action_match": ratio(
            sum(case["action_match"] for case in cases if case["expected_action"] == "no_change"),
            expected["no_change"],
        ),
        "exact_patch_rate": ratio(exact, expected["proposed_patch"]),
        "exact_patches_per_proposal": ratio(exact, predicted["proposed_patch"]),
        "manual_review_rate": ratio(predicted["needs_human_decision"], total),
        "manual_review_reason_match": ratio(
            sum(case["reason_match"] for case in cases
                if case["expected_action"] == "needs_human_decision"),
            expected["needs_human_decision"],
        ),
        "invalid_field_match": ratio(
            sum(case["invalid_field_match"] for case in cases),
            expected["invalid_request"],
        ),
        "schema_valid_on_first_call": ratio(
            sum(bool(case.get("schema_valid")) for case in cases if case.get("api_calls")),
            calls,
        ),
        "technical_failures": sum("error" in case for case in cases),
        "predict_p50_ms": latencies[math.ceil(total * 0.50) - 1],
        "predict_p95_ms": latencies[math.ceil(total * 0.95) - 1],
        "run_duration_ms": duration,
        "api_calls": calls,
        "api_cost_usd": cost,
        "api_cost_usd_per_case": None if cost is None else cost / total,
        "api_cost_usd_known": known_cost,
        "cases_missing_cost": missing_cost,
    }


def score_report(report, eval_dir):
    cases = report["results"]
    if not cases:
        raise ValueError("В отчёте нет результатов по кейсам.")
    if report["metadata"]["split"] != "validation":
        raise ValueError("Эта команда оценивает отчёты validation.")

    ids = [case["id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("В отчёте есть повторяющиеся ID.")

    paths = gold_paths(eval_dir, {case["dataset"] for case in cases})
    indexes = {
        path: index_rows(read_jsonl(path), lambda row: row["id"], path)
        for path in dict.fromkeys(paths.values())
    }

    scored = []
    for case in cases:
        path = paths[case["dataset"]]
        row = indexes[path].get(case["id"])
        if row is None:
            raise ValueError(f"ID {case['id']} отсутствует в {path}")
        scored.append(score_case(case, row["gold"]))

    duration = report.get("run_duration_ms")
    if duration is None:
        duration = report.get("metrics", {}).get("run_duration_ms")

    return {
        **report,
        "metadata": {
            **report["metadata"],
            "gold_sha256": {str(path): sha256(path) for path in indexes},
        },
        "results": scored,
        "metrics": aggregate(scored, duration),
    }