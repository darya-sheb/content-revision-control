import difflib

from jsonschema import Draft202012Validator


REASONS = {
    "proposed_patch": ("defect_confirmed",),
    "no_change": ("defect_not_found",),
    "needs_human_decision": (
        "unclear_request",
        "insufficient_context",
        "potential_contradiction",
        "outside_edit_scope",
        "out_of_domain",
        "needs_new_theory",
    ),
}

PATCH_FIELDS = {
    "operation": {"enum": ["replace", "insert_before", "insert_after"]},
    "old_text": {"type": ["string", "null"]},
    "new_text": {"type": "string"},
}

FIELDS = {
    "action": {"enum": list(REASONS)},
    "reason_code": {"enum": [code for codes in REASONS.values() for code in codes]},
    "explanation": {"type": "string"},
    "sources": {"type": "array", "items": {"type": "string"}},
    "next_action": {"type": ["string", "null"]},
    "patch": {"anyOf": [
        {
            "type": "object",
            "properties": PATCH_FIELDS,
            "required": list(PATCH_FIELDS),
            "additionalProperties": False,
        },
        {"type": "null"},
    ]},
}

SCHEMA = {
    "type": "object",
    "properties": FIELDS,
    "required": list(FIELDS),
    "additionalProperties": False,
}
VALIDATOR = Draft202012Validator(SCHEMA)


def invalid(field, explanation):
    return {
        "action": "invalid_request",
        "reason_code": "invalid_input",
        "invalid_field": field,
        "explanation": explanation,
        "patch": None,
        "sources": [],
    }


def manual_review(reason, explanation, next_action):
    return {
        "action": "needs_human_decision",
        "reason_code": reason,
        "explanation": explanation,
        "next_action": next_action,
        "patch": None,
        "sources": [],
    }


def validate_request(request, fragments):
    for field in ("document_id", "target_fragment_id", "signal_type"):
        value = request.get(field)
        if not isinstance(value, str) or not value.strip():
            return None, invalid(field, "Укажите непустое строковое значение.")

    version = request.get("document_version")
    if type(version) is not int or version < 1:
        return None, invalid("document_version", "Ожидается положительный номер версии.")
    if request["signal_type"] not in ("student", "author", "methodist"):
        return None, invalid("signal_type", "Допустимы student, author и methodist.")

    remark = request.get("change_request")
    if not isinstance(remark, str) or not 1 <= len(remark.strip()) <= 1000:
        return None, invalid("change_request", "Введите замечание длиной от 1 до 1 000 символов.")

    key = (request["document_id"], version, request["target_fragment_id"])
    if key in fragments:
        return key, None
    if not any(document == key[0] for document, _, _ in fragments):
        return None, invalid("document_id", "Документ не найден.")
    if not any((document, ver) == key[:2] for document, ver, _ in fragments):
        return None, invalid("document_version", "Версия документа не найдена.")
    return None, invalid("target_fragment_id", "Фрагмент в указанной версии не найден.")


def make_diff(before, after):
    return "\n".join(difflib.unified_diff(
        before.splitlines(), after.splitlines(),
        fromfile="before", tofile="after", lineterm="", n=0,
    ))


def apply_patch(latex, patch):
    old_text = patch["old_text"]
    new_text = patch["new_text"]
    if not new_text.strip():
        raise ValueError("missing_patch")

    operation = patch["operation"]
    if operation == "replace":
        if not old_text or old_text == new_text or latex.count(old_text) != 1:
            raise ValueError("invalid_replacement")
        return latex.replace(old_text, new_text, 1)

    if old_text is not None:
        raise ValueError("invalid_insertion_anchor")
    if operation == "insert_before":
        return new_text + "\n\n" + latex
    if operation == "insert_after":
        return latex + "\n\n" + new_text
    raise ValueError("unknown_operation")


def validate_prediction(prediction, fragment_id, latex):
    """Check a schema-valid response and add the target and diff to its patch."""
    action = prediction["action"]
    patch = prediction["patch"]
    sources = prediction["sources"]

    if prediction["reason_code"] not in REASONS[action]:
        return "action_reason_mismatch"
    if not prediction["explanation"].strip():
        return "missing_explanation"
    if sources not in ([], [fragment_id]):
        return "invalid_source"

    if action == "needs_human_decision":
        if patch is not None or not (prediction["next_action"] or "").strip():
            return "invalid_manual_review"
        return None

    if prediction["next_action"] is not None:
        return "unexpected_next_action"
    if sources != [fragment_id]:
        return "missing_source"
    if action == "no_change":
        return "unexpected_patch" if patch is not None else None
    if patch is None:
        return "missing_patch"

    try:
        revised = apply_patch(latex, patch)
    except ValueError as error:
        return str(error)

    patch["target_fragment_id"] = fragment_id
    patch["diff"] = make_diff(latex, revised)
    prediction["checks"] = {"target_exists": True, "patch_scope_valid": True}
    return None