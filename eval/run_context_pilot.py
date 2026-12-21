"""Парный первый вызов Mistral для ADR-002. Каждый режим делает один запрос."""

import argparse
import csv
import difflib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ENDPOINT = "https://business.glasna.ru/v1/responses"
MODEL = "mistral-5-flash"


def object_text(response):
    return "".join(
        content["text"]
        for item in response.get("output", [])
        if item.get("type") == "message"
        for content in item.get("content", [])
        if content.get("type") == "output_text"
    )


def norm_id(model):
    return re.sub(r"[^a-z0-9]", "", model.lower().rsplit("/", 1)[-1])


def validate(answer, case):
    targets = {target["fragment_id"]: target["latex"] for target in case["targets"]}
    allowed_ids = {**targets, **{item["fragment_id"]: item["context_latex"] for item in case["context"]}}
    target_cited = any(s["fragment_id"] in targets for s in answer["sources"])
    if any(s["fragment_id"] not in allowed_ids or s["document_version"] != case["document_version"]
           for s in answer["sources"]):
        raise ValueError("Ссылка на отсутствующий фрагмент или другую версию.")
    outcome = answer["outcome"]
    patch = answer["patch"]
    queries = answer["corpus_queries"]
    if not answer["explanation"].strip():
        raise ValueError("Пустое объяснение.")
    if queries:
        raise ValueError("В итоговом ответе corpus_queries должен быть пуст.")
    if outcome in {"proposed_patch", "no_change"} and not target_cited:
        raise ValueError("Нет ссылки на подтверждённый фрагмент.")
    expected_reason = {"proposed_patch": "defect_confirmed", "no_change": "defect_not_found"}
    if outcome in expected_reason and answer["reason_code"] != expected_reason[outcome]:
        raise ValueError("Исход и причина не согласованы.")
    if outcome == "needs_human_decision" and (
        answer["reason_code"] is None or answer["reason_code"] in expected_reason.values()
        or not (answer["next_action"] or "").strip()
    ):
        raise ValueError("Для ручного разбора нужны причина и следующее действие.")
    if outcome != "proposed_patch":
        if patch is not None:
            raise ValueError("Патч допустим только для proposed_patch.")
        return ""
    if patch is None or not patch["blocks"]:
        raise ValueError("Патч должен содержать хотя бы один изменённый блок.")

    changes = []
    seen = set()
    for block in patch["blocks"]:
        fragment_id = block["fragment_id"]
        if fragment_id not in targets:
            raise ValueError(f"{fragment_id}: блок вне подтверждённой области.")
        if fragment_id in seen:
            raise ValueError(f"{fragment_id}: блок указан в патче дважды.")
        seen.add(fragment_id)

        before = targets[fragment_id]
        after = block["new_text"]
        if not after.strip():
            raise ValueError(f"{fragment_id}: new_text должен содержать полный LaTeX блока.")
        if before.strip() == after.strip():
            raise ValueError(f"{fragment_id}: содержимое блока не изменилось.")
        changes.extend(difflib.unified_diff(
            before.splitlines(), after.splitlines(),
            fromfile=f"{fragment_id}/before", tofile=f"{fragment_id}/after", lineterm=""
        ))
    return "\n".join(changes)


def run_case(case, payload, key, validator, out_dir, alias):
    from jsonschema import ValidationError

    folder = out_dir / alias
    folder.mkdir(exist_ok=True, parents=True)
    stem = folder / case["id"]
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    stem.with_suffix(".input.json").write_bytes(body)
    row = {"case": case["id"], "model": payload["model"], "returned_model": "", "status": "",
           "schema_ok": "", "checks_ok": "", "outcome": "", "reason": "", "duration_s": "",
           "input_tokens": "", "output_tokens": "", "reasoning_tokens": "", "cost_rub": "",
           "manual_verdict": "", "review_note": ""}
    row["mode"] = alias
    request = Request(ENDPOINT, data=body, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
    })
    start = time.monotonic()
    try:
        with urlopen(request, timeout=45) as result:
            response = json.load(result)
    except HTTPError as error:
        row["status"] = f"http_{error.code}"
        stem.with_suffix(".error.txt").write_bytes(error.read(8192))
    except (URLError, TimeoutError, ValueError) as error:
        row["status"] = type(error).__name__
        stem.with_suffix(".error.txt").write_text(str(error), encoding="utf-8")
    else:
        stem.with_suffix(".raw.json").write_text(json.dumps(response, ensure_ascii=False, indent=2), encoding="utf-8")
        row["returned_model"] = response.get("model") or ""
        usage = response.get("usage") or {}
        row.update({k: usage.get(k, "") for k in ("input_tokens", "output_tokens", "cost_rub")})
        row["reasoning_tokens"] = (usage.get("output_tokens_details") or {}).get("reasoning_tokens", "")
        if not norm_id(row["returned_model"]).startswith(norm_id(payload["model"])):
            row["status"] = "check_model_id"
        elif response.get("status") != "completed":
            row["status"] = response.get("status") or "unknown_response_status"
        else:
            try:
                answer = json.loads(object_text(response))
                validator.validate(answer)
                row.update(schema_ok=True, outcome=answer["outcome"], reason=answer["reason_code"])
                diff = validate(answer, case)
                row.update(checks_ok=True, status="ok")
                if diff:
                    stem.with_suffix(".diff").write_text(diff + "\n", encoding="utf-8")
            except (ValueError, ValidationError) as error:
                row["status"] = "invalid_answer"
                row["checks_ok"] = False
                stem.with_suffix(".error.txt").write_text(str(error), encoding="utf-8")
    row["duration_s"] = round(time.monotonic() - start, 3)
    if isinstance(row["input_tokens"], int) and row["input_tokens"] > 4500:
        row["input_budget_ok"] = False
    elif isinstance(row["input_tokens"], int):
        row["input_budget_ok"] = True
    else:
        row["input_budget_ok"] = ""
    if row["status"] == "ok" and row["duration_s"] > 45:
        row["status"] = "over_45s"
    return row


def make_case(bundle, source, with_context):
    scope = bundle["scope"]
    targets = source["targets"]
    context = source["context"] if with_context else []
    payload = {
        "change_request": source["change_request"],
        **scope,
        "target_fragment_ids": [item["fragment_id"] for item in targets],
        "targets": [{key: item[key] for key in ("fragment_id", "latex")} for item in targets],
        "context": context,
    }
    return {
        "id": source["id"],
        "document_version": scope["document_version"],
        "targets": targets,
        "context": context,
        "user_input": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("eval/inputs/context-pilot-cases.json"))
    parser.add_argument("--out", type=Path, default=Path("results/context-pilot"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    bundle = json.loads(args.data.read_text(encoding="utf-8"))
    plan = [
        (mode, make_case(bundle, source, mode == "with_context"))
        for source in bundle["cases"]
        for mode in ("target_only", "with_context")
    ]
    if args.dry_run:
        for mode, case in plan:
            print(case["id"], mode, "целей", len(case["targets"]), "блоков контекста", len(case["context"]))
        print(f"Запланировано {len(plan)} вызовов. Запросы к API не отправлены.")
        return

    key = os.environ.get("GLASNA_API_KEY")
    if not key:
        parser.error("Задайте GLASNA_API_KEY или запустите --dry-run.")

    from jsonschema import Draft202012Validator

    schema = bundle["schema"]
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    output = args.out / stamp
    output.mkdir(parents=True)
    combined = output / "summary.csv"
    with combined.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = None
        for mode, case in plan:
            payload = {
                "model": MODEL,
                "instructions": bundle["instructions"],
                "input": case["user_input"],
                "max_output_tokens": 5000,
                "reasoning": {"effort": "low"},
                "text": {"format": {
                    "type": "json_schema", "name": "revision", "strict": True, "schema": schema,
                }},
            }
            row = run_case(case, payload, key, validator, output, mode)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row), delimiter=";")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(case["id"], mode, row["status"], row["outcome"], row["cost_rub"],
                  "входных токенов", row["input_tokens"], flush=True)
    print(output)


if __name__ == "__main__":
    main()
