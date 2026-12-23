"""Reconstruct historical Langfuse trees from recorded eval data (no LLM)."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def answer_summary(answer):
    answer = answer or {}
    return {
        "outcome": answer.get("outcome"),
        "reason": answer.get("reason_code"),
        "source_ids": [x["fragment_id"] for x in answer.get("sources", [])],
        "changed_ids": [x["fragment_id"]
                        for x in (answer.get("patch") or {}).get("blocks", [])],
        "query_count": len(answer.get("corpus_queries") or []),
    }


def request_summary(request):
    body = json.loads(request.get("input") or "{}")
    return {
        "document_id": body.get("document_id"),
        "document_version": body.get("document_version"),
        "target_ids": body.get("target_fragment_ids", []),
        "context_ids": [x["fragment_id"] for x in body.get("context", [])],
        "prompt_sha256": digest(request.get("instructions", "")),
        "max_output_tokens": request.get("max_output_tokens"),
    }


def validation_code(message):
    # Never export raw exceptions: they may include paths or document text.
    known = {
        "Изменилось отображение вне целевых слоёв": "outside_layer_changed",
        "Не воспроизводится привязка": "mapping_not_reproduced",
        "Не собран PDF или SyncTeX": "latex_build_failed",
        "Небезопасная или неподдерживаемая команда": "unsafe_command",
    }
    return next((v for k, v in known.items() if (message or "").startswith(k)),
                "other_validation_error" if message else None)


def observation_tree(record, row, run):
    steps = record.get("steps", [])
    root_input = {"run": run, "case": row["case"], "mode": row["mode"],
                  "split": row["split"], "dataset": row["dataset"]}
    if record.get("request"):
        root_input.update(request_summary(steps[0]["request"] if steps else record["request"]))
    root_output = {
        "technical_status": record.get("technical_status"),
        "review_status": record.get("review_status"),
        **answer_summary(record.get("answer")),
        "first_schema_ok": record.get("first_schema_ok"),
        "approval_available": record.get("approval_available"),
        "validation_code": validation_code(record.get("validation_error")),
    }
    meta = {
        **root_input,
        "historical_import": True,
        "measurement_source": "recorded_eval",
        "elapsed_seconds": record.get("elapsed_seconds"),
        "cost_rub": record.get("cost_rub"),
        "api_calls": sum("api_seconds" in x for x in steps),
        "input_tokens": record.get("input_tokens"),
        "output_tokens": record.get("output_tokens"),
        "expected": row["expected"],
        "correct_outcome": row["correct_outcome"] == "True",
        **root_output,
    }
    children = []
    if row["mode"] == "system" and steps:
        # These are IDs actually included in the first prompt, not the
        # entire retrieved set. Retrieval timing is not in the artifact.
        children.append(dict(name="context-in-first-prompt", input={
            "target_ids": root_input.get("target_ids", []),
        }, output={"context_ids": steps[0]["context_ids"],
                   "omitted_ids": steps[0]["omitted_context_ids"]}))
    orchestration = []
    for step in steps:
        req, resp = step["request"], step.get("response") or {}
        usage = resp.get("usage") or {}
        meta_step = {
            "attempt": step["attempt"],
            "api_seconds": step.get("api_seconds"),
            "estimated_input_tokens": step["estimated_input_tokens"],
            "input_cap": step["input_cap"],
            "cost_rub": usage.get("cost_rub"),
            "omitted_context_ids": step["omitted_context_ids"],
            "historical_import": True,
        }
        result = {
            "status": resp.get("status"),
            "incomplete_reason": (resp.get("incomplete_details") or {}).get("reason"),
            "error_type": step.get("error"),
            "format_error": bool(step.get("validation_error")),
            **answer_summary(step.get("answer")),
        }
        # A saved prepared request is not necessarily a completed API call.
        item = dict(name="llm-call" if "api_seconds" in step else "prepared-request",
                    input=request_summary(req), output=result, metadata=meta_step)
        if "api_seconds" in step:
            item.update(as_type="generation", model=resp.get("model") or req.get("model"),
                        usage_details={key: usage[field] for key, field in
                                       (("input", "input_tokens"), ("output", "output_tokens"))
                                       if type(usage.get(field)) is int})
        orchestration.append(item)
        followup = step.get("followup")
        if followup:
            orchestration.append(dict(name="followup-search",
                input={"query_count": len(followup.get("queries", []))},
                output={"status": followup.get("status"),
                        "query_truncated": followup.get("query_truncated")}))
    if orchestration or record.get("technical_status") == "input_budget":
        children.append(dict(name="orchestration", input={
            "target_ids": root_input.get("target_ids"),
            "mode": row["mode"]}, output={
            "technical_status": record.get("technical_status"),
            **answer_summary(record.get("model_answer") or record.get("answer")),
        }, children=orchestration))
    if record.get("preview") or record.get("validation_error"):
        preview = record.get("preview") or {}
        checks = record.get("block_validation") or {}
        details = {
            "review_status": record.get("review_status"),
            "validation_code": validation_code(record.get("validation_error")),
            "mapping_verified": checks.get("block_mapping_verified"),
            "mapping_algorithm": checks.get("mapping_algorithm"),
            "changed_pages": preview.get("changed_pages"),
            "block_text_growth": checks.get("block_text_growth"),
        }
        components = []
        if preview:
            components.append(dict(name="latex-build", output={
                "preview_status": preview.get("status"),
                "baseline_reused": preview.get("baseline_reused"),
                "baseline_build_seconds": preview.get("baseline_build_seconds"),
                "candidate_build_seconds": preview.get("candidate_build_seconds"),
            }))
        if checks or details["validation_code"] in ("outside_layer_changed", "mapping_not_reproduced"):
            components.append(dict(name="pdf-verification", output=details))
        children.append(dict(name="patch-validation",
            input={"target_ids": preview.get("target_fragment_ids"),
                   "changed_ids": preview.get("changed_fragment_ids")},
            output=details, metadata={"validation_seconds": record.get("validation_seconds")},
            children=components))
    return dict(name="historical-eval-case", input=root_input, output=root_output,
                metadata=meta, children=children)


def emit(lf, node):
    args = {k: v for k, v in node.items() if k != "children"}
    args.setdefault("as_type", "span")
    with lf.start_as_current_observation(**args):
        trace_id = lf.get_current_trace_id()
        for child in node.get("children", []):
            emit(lf, child)
    return trace_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    trees = []
    for run in a.runs:
        with (run / "summary.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                p = run / row["mode"] / row["case"] / "result.json"
                record = json.loads(p.read_text(encoding="utf-8"))
                if record["technical_status"] != row["status"]:
                    raise ValueError(f"Summary mismatch: {p}")
                trees.append((observation_tree(record, row, run.name), p))
    print("Records:", len(trees))
    for run in a.runs:
        print(run.name, dict(Counter(t["input"]["mode"] for t, _ in trees
                                    if t["input"]["run"] == run.name)))
    if a.dry_run:
        return
    if a.out.exists():
        raise SystemExit(f"Trace index already exists: {a.out}; refusing duplicate import.")
    from langfuse import get_client
    lf = get_client()
    if not lf.auth_check():
        raise SystemExit("Langfuse auth_check failed")
    rows = []
    for t, p in trees:
        trace_id = emit(lf, t)
        if not trace_id:
            raise RuntimeError(f"No trace ID for {p}")
        rows.append({**{k: t["input"][k] for k in ("run", "mode", "case", "split")},
                     "trace_id": trace_id, "artifact": str(p)})
        if len(rows) % 25 == 0:
            print(f"Imported {len(rows)}/{len(trees)}", flush=True)
    lf.flush()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Trace index:", a.out)


if __name__ == "__main__":
    main()
