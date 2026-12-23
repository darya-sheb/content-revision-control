"""Replay recorded LLM responses through the real revision orchestrator."""
import argparse
import csv
import json
import os
from contextlib import nullcontext
from pathlib import Path
from time import monotonic

# This replay must not publish duplicate live telemetry.
os.environ.pop("LANGFUSE_PUBLIC_KEY", None)
from revision_workflow import run_revision

CASES = ("R-004", "R-014", "R-018", "E-24")


class OfflineConnection:
    def transaction(self):
        return nullcontext()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def replay(saved, config):
    steps = saved["steps"]
    require(bool(steps), "No recorded LLM calls")
    require(all(not s["omitted_context_ids"] for s in steps),
            "This replay requires a complete recorded context")
    data = json.loads(steps[0]["request"]["input"])
    cursor = 0
    searches = 0
    record = {}

    def recorded_model(payload, key, timeout):
        nonlocal cursor
        require(cursor < len(steps), "Unexpected LLM call")
        old = steps[cursor]
        require(payload == old["request"], f"Request {cursor + 1} differs")
        cursor += 1
        return old["response"]

    def recorded_search(connection, scope, source_path, catalog,
                        queries, excluded, encoder, deadline):
        nonlocal searches
        searches += 1
        require(cursor < len(steps), "Unexpected follow-up")
        previous = steps[cursor - 1]["followup"]
        require(queries == previous["queries"], "Follow-up queries differ")
        require(previous["status"] == "ok", "Unsupported recorded search status")
        next_data = json.loads(steps[cursor]["request"]["input"])
        extra = [x for x in next_data["context"]
                 if x["fragment_id"] not in excluded]
        require(bool(extra), "No recorded follow-up context")
        return extra, previous["query_truncated"]

    answer = run_revision(
        config, OfflineConnection(),
        (data["document_id"], data["document_version"]),
        None, [], data["targets"], data["change_request"],
        data["context"], None, "", monotonic() + 120, record, lambda: None,
        model_call=recorded_model, followup_search=recorded_search,
        history=data.get("history"),
    )
    require(cursor == len(steps), "LLM call count differs")
    require(searches == sum("followup" in s for s in steps),
            "Follow-up count differs")
    expected_answer = saved.get("model_answer", saved["answer"])
    # The PDF validation stage is separate from run_revision.
    expected_status = ("ok" if saved["technical_status"] == "patch_validation_failed"
                       else saved["technical_status"])
    require(record["technical_status"] == expected_status, "Orchestration status differs")
    require(answer == expected_answer, "Final orchestration answer differs")
    for key in ("input_tokens", "output_tokens"):
        require(record.get(key) == saved.get(key), f"{key} differs")
    for new, old in zip(record["steps"], steps):
        for key in ("answer", "followup", "input_cap", "estimated_input_tokens",
                    "context_ids", "omitted_context_ids", "validation_error"):
            require(new.get(key) == old.get(key), f"Step {old['attempt']}: {key} differs")
    return dict(replay="passed", llm_calls=cursor, followup_calls=searches,
                orchestration_status=record["technical_status"],
                outcome=answer["outcome"], error="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path("prompts/revision_v2.json").read_text(encoding="utf-8"))
    rows = []
    for case in CASES:
        path = args.run / "system" / case / "result.json"
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            row = dict(case=case, **replay(saved, config))
        except Exception as exc:
            row = dict(case=case, replay="failed", llm_calls="", followup_calls="",
                       orchestration_status="", outcome="", error=str(exc))
        rows.append(row)
        print(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Results:", args.out)
    return int(not all(x["replay"] == "passed" for x in rows))


if __name__ == "__main__":
    raise SystemExit(main())
