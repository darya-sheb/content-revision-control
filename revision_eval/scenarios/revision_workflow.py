import json
from collections import deque
from copy import deepcopy
from time import monotonic

from ..validation import VALIDATOR, apply_patch, manual_review, validate_prediction


class RevisionWorkflow:
    def __init__(self, fragments, version, model, *, search=None, clock=monotonic, timeout=120):
        self.fragments = dict(fragments)
        self.version = version
        self.model = model
        self.search = search
        self.clock = clock
        self.timeout = timeout
        self.requests = {}
        self.jobs = deque()
        self.versions = {}
        self.reindex_jobs = []
        self.applied = {}
        self.trace = []

    def submit(self, request_id, target, remark):
        if request_id in self.requests:
            raise ValueError("Запрос уже существует.")
        self.requests[request_id] = {
            "target": target,
            "base_version": self.version,
            "base_text": self.fragments[target],
            "remark": remark,
            "clarifications": [],
            "revisions": [],
            "reviews": [],
            "status": "open",
        }
        self.jobs.append(request_id)

    def clarify(self, request_id, clarification):
        state = self.requests[request_id]
        if (
            state["status"] != "open"
            or request_id in self.jobs
            or not state["revisions"]
            or state["revisions"][-1]["reason_code"] != "unclear_request"
        ):
            raise ValueError("Запрос не ожидает уточнения.")
        if not 1 <= len(clarification.strip()) <= 1000:
            raise ValueError("Уточнение должно содержать от 1 до 1 000 символов.")
        state["clarifications"].append(clarification)
        self.jobs.append(request_id)

    def request_changes(self, request_id, comment):
        state = self.requests[request_id]
        if (
            state["status"] != "open"
            or request_id in self.jobs
            or not state["revisions"]
            or state["revisions"][-1]["action"] != "proposed_patch"
        ):
            raise ValueError("Нет открытого предложения для доработки.")
        if not comment.strip():
            raise ValueError("Добавьте комментарий к правке.")
        state["reviews"].append({"decision": "Request changes", "comment": comment})
        self.jobs.append(request_id)

    def process_next(self):
        request_id = self.jobs.popleft()
        state = self.requests[request_id]
        deadline = self.clock() + self.timeout
        target, latex = state["target"], state["base_text"]
        context = {
            "target_fragment_id": target,
            "latex": latex,
            "change_request": state["remark"],
            "clarifications": list(state["clarifications"]),
        }
        if state["reviews"]:
            context["previous_proposal"] = deepcopy(state["revisions"][-1])
            context["last_review"] = dict(state["reviews"][-1])

        if self.search is not None:
            try:
                context["related_fragments"] = self.search(
                    target, state["base_version"], state["remark"],
                )
            except TimeoutError:
                self.trace.append({
                    "request_id": request_id,
                    "event": "tool_error",
                    "tool": "related_search",
                    "error": "timeout",
                })

        failure = "step_budget"
        for attempt in (1, 2):
            remaining = deadline - self.clock()
            if remaining <= 0:
                failure = "deadline_exceeded"
                break

            self.trace.append({"request_id": request_id, "event": "model_call", "attempt": attempt})
            try:
                raw = self.model(deepcopy(context), timeout=remaining)
            except TimeoutError:
                failure = "model_timeout"
                break

            try:
                candidate = json.loads(raw)
            except json.JSONDecodeError:
                candidate = None

            schema_valid = VALIDATOR.is_valid(candidate)
            self.trace.append({
                "request_id": request_id, "event": "model_response",
                "attempt": attempt, "schema_valid": schema_valid,
            })
            if self.clock() >= deadline:
                failure = "deadline_exceeded"
                break

            failure = "invalid_schema"
            if schema_valid:
                failure = validate_prediction(candidate, target, latex)
                if failure is None:
                    state["revisions"].append(candidate)
                    return candidate

            context["previous_output"] = raw
            context["validation_error"] = failure

        self.trace.append({
            "request_id": request_id, "event": "generation_stopped", "reason": failure,
        })
        result = manual_review(
            failure,
            "Не удалось получить проверенный результат.",
            "Проверить замечание и целевой фрагмент вручную.",
        )
        state["revisions"].append(result)
        return result

    def approve(self, request_id, revision_number):
        state = self.requests[request_id]
        approval = (request_id, revision_number)
        if approval in self.applied:
            return 200, self.applied[approval]

        if (
            state["status"] != "open"
            or request_id in self.jobs
            or revision_number < 1
            or revision_number != len(state["revisions"])
            or state["base_version"] != self.version
        ):
            return 409, None

        patch = state["revisions"][-1]["patch"]
        if patch is None:
            return 409, None

        target = state["target"]
        revised = apply_patch(self.fragments[target], patch)
        self.fragments[target] = revised
        self.version += 1
        self.versions[self.version] = dict(self.fragments)
        self.reindex_jobs.append(self.version)
        self.applied[approval] = self.version
        state["reviews"].append({"decision": "Approve", "revision_number": revision_number})
        state["status"] = "approved"
        return 200, self.version