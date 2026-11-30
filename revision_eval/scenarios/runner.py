import hashlib
import json
import time

from .revision_workflow import RevisionWorkflow


SCENARIOS = ("T-30", "T-32", "T-40", "T-41", "T-45", "T-46", "T-51")

DEFAULT_REPLIES = {
    "T-40": ("valid_proposal",),
    "T-41": ("valid_proposal", "valid_proposal"),
    "T-45": ("valid_proposal", "valid_proposal"),
    "T-46": ("unclear", "no_change"),
    "T-51": ("no_change",),
}


def model_reply(kind, target):
    if kind == "invalid_json":
        return "{"

    response = {
        "action": "no_change",
        "reason_code": "defect_not_found",
        "explanation": "Распределительный закон записан верно.",
        "sources": [target],
        "next_action": None,
        "patch": None,
    }
    if kind == "unclear":
        response.update(
            action="needs_human_decision",
            reason_code="unclear_request",
            next_action="Уточните, о какой формуле идёт речь.",
            sources=[],
        )
    elif kind == "valid_proposal":
        response.update(
            action="proposed_patch",
            reason_code="defect_confirmed",
            explanation="Добавлено пояснение к равенству.",
            patch={
                "operation": "insert_after",
                "old_text": None,
                "new_text": "Равенство следует из билинейности.",
            },
        )
    elif kind != "no_change":
        raise ValueError(f"Неизвестный тестовый ответ: {kind}")
    return json.dumps(response, ensure_ascii=False)


def run_case(case, fixtures):
    case_id = case["id"]
    inputs = case["input"]
    document = fixtures["versioned_document"]
    version = document["current_version"]
    fragments = next(
        item["fragments"] for item in document["versions"]
        if item["document_version"] == version
    )
    request = fixtures["valid_request"]
    target = request["target_fragment_id"]
    remark = request["change_request"]
    replies = iter(inputs.get("model_outputs", DEFAULT_REPLIES.get(case_id, ())))
    contexts = []
    elapsed = 0

    def model(context, *, timeout):
        nonlocal elapsed
        if timeout <= 0:
            raise AssertionError("Вызов модели после истечения срока.")
        contexts.append(context)
        elapsed = inputs.get("clock_elapsed_seconds", 0)
        return model_reply(next(replies), target)

    def timed_out_search(*args):
        raise TimeoutError("Тестовый сбой поиска.")

    search = None
    if case_id == "T-51":
        if inputs["fault"] != "related_search_timeout":
            raise ValueError("Неизвестный тестовый сбой поиска.")
        search = timed_out_search

    flow = RevisionWorkflow(fragments, version, model, search=search, clock=lambda: elapsed)
    flow.submit("first", target, remark)
    first = flow.process_next()
    state = flow.requests["first"]

    if case_id in ("T-30", "T-32"):
        responses = [event for event in flow.trace if event["event"] == "model_response"]
        actual = {
            "llm_calls": len(contexts),
            "first_response_schema_valid": responses[0]["schema_valid"],
            "action": first["action"],
            "patch": first["patch"],
            "trace_saved": any(event["event"] == "generation_stopped" for event in flow.trace),
            "document_changed": flow.fragments != fragments,
        }

    elif case_id == "T-40":
        approved = flow.approve("first", 1)
        repeated = flow.approve("first", 1)
        if approved != (200, flow.version) or repeated != approved:
            raise AssertionError("Повторное одобрение вернуло другой результат.")
        if not flow.fragments[target].endswith(first["patch"]["new_text"]):
            raise AssertionError("Патч отсутствует в новой версии.")
        actual = {
            "current_version": flow.version,
            "version_creations": len(flow.versions),
            "reindex_jobs": len(flow.reindex_jobs),
            "patch_applications": len(flow.applied),
        }

    elif case_id == "T-41":
        flow.submit("second", target, remark)
        flow.process_next()
        if flow.approve("second", 1)[0] != 200:
            raise AssertionError("Второй запрос не создал новую версию.")
        status, _ = flow.approve("first", 1)
        actual = {
            "http_status": status,
            "current_version": flow.version,
            "patch_applied": ("first", 1) in flow.applied,
        }

    elif case_id == "T-45":
        flow.request_changes("first", inputs["comment"])
        flow.process_next()
        context = contexts[-1]
        expected_context = {
            "previous_proposal": first,
            "last_review": {"decision": "Request changes", "comment": inputs["comment"]},
        }
        actual = {
            "next_revision_created": len(state["revisions"]) == 2,
            "model_context_includes": [
                key for key, value in expected_context.items() if context.get(key) == value
            ],
            "document_changed": flow.fragments != fragments,
            "history_preserved": state["revisions"][0] == first and bool(state["reviews"]),
        }

    elif case_id == "T-46":
        old_base, old_target = state["base_version"], state["target"]
        flow.clarify("first", inputs["clarification"])
        new_job = list(flow.jobs) == ["first"]
        flow.process_next()
        if contexts[-1].get("clarifications") != [inputs["clarification"]]:
            raise AssertionError("Уточнение не дошло до модели.")
        actual = {
            "same_request": list(flow.requests) == ["first"],
            "same_base_version": state["base_version"] == old_base,
            "same_target": state["target"] == old_target,
            "history_preserved": len(state["revisions"]) == 2 and state["revisions"][0] == first,
            "new_job": new_job,
            "document_changed": flow.fragments != fragments,
        }

    else:
        failures = [event for event in flow.trace if event["event"] == "tool_error"]
        actual = {
            "tool_error_traced": any(event["tool"] == "related_search" for event in failures),
            "count_as_tool_failure": len(failures) == 1,
            "generation_continued": (
                len(contexts) == 1
                and "related_fragments" not in contexts[0]
                and first["action"] == "no_change"
            ),
        }

    return actual, flow.trace


def run_scenarios(path):
    started = time.perf_counter()
    source = path.read_bytes()
    data = json.loads(source)
    cases = {case["id"]: case for case in data["cases"]}
    if len(cases) != len(data["cases"]):
        raise ValueError("В файле сценариев есть повторяющиеся ID.")
    missing = set(SCENARIOS) - cases.keys()
    if missing:
        raise ValueError(f"В файле отсутствуют сценарии: {', '.join(sorted(missing))}")

    results = []
    for case_id in SCENARIOS:
        case = cases[case_id]
        expected = dict(case["gold"])
        if case_id == "T-51":
            expected.setdefault("generation_continued", True)

        actual, trace = {}, []
        try:
            actual, trace = run_case(case, data["fixtures"])
            errors = {
                key: {"expected": value, "actual": actual.get(key), "present": key in actual}
                for key, value in expected.items()
                if key not in actual or actual[key] != value
            }
        except (AssertionError, KeyError, ValueError, StopIteration) as error:
            errors = {"execution": f"{type(error).__name__}: {error}"}

        results.append({
            "id": case_id,
            "name": case["name"],
            "passed": not errors,
            "expected": expected,
            "actual": actual,
            "errors": errors,
            "trace": trace,
        })
        print(f"{case_id} {'FAIL' if errors else 'PASS'} — {case['name']}")

    return {
        "scenario_file": str(path),
        "scenarios_sha256": hashlib.sha256(source).hexdigest(),
        "runtime": "in_memory_with_model_and_search_fixtures",
        "api_cost_usd": 0,
        "duration_ms": (time.perf_counter() - started) * 1000,
        "passed": sum(row["passed"] for row in results),
        "total": len(results),
        "results": results,
    }