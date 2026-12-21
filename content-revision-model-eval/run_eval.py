"""Первый вызов моделей на одинаковых зафиксированных входах."""

import argparse
import csv
import difflib
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
MODELS = {
    "deepseek": "deepseek-v4.1-flash-1214",
    "mistral": "mistral-5-flash",
    "haiku": "claude-haiku-5.5",
    "muse": "muse-ember-1.1",
    "glm": "glm-5.3-flash",
    "glimmer": "muse-glimmer-1.5",
    "deepseek_pro": "deepseek-v4-pro",
    "minimax": "minimax-m4",
    "sol": "gpt-6.2-sol"
}
ENDPOINT = "https://business.glasna.ru/v1/responses"


def load_inputs():
    cases = [json.loads(line) for line in (ROOT / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    schema = json.loads((ROOT / "schema.json").read_text(encoding="utf-8"))
    return cases, schema, (ROOT / "system.txt").read_text(encoding="utf-8").strip()


def make_payload(case, schema, instructions, model, effort):
    return {
        "model": model,
        "instructions": instructions,
        "input": case["user_input"],
        "max_output_tokens": 4000,
        "reasoning": {"effort": effort},
        "text": {"format": {"type": "json_schema", "name": "revision", "strict": True, "schema": schema}},
    }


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
    if any(s["fragment_id"] not in allowed_ids or s["document_version"] != case["document_version"]
           for s in answer["sources"]):
        raise ValueError("Ссылка на отсутствующий фрагмент или другую версию.")
    outcome = answer["outcome"]
    patch = answer["patch"]
    queries = answer["corpus_queries"]
    if not answer["explanation"].strip():
        raise ValueError("Пустое объяснение.")
    if outcome == "request_context":
        if patch is not None or not 1 <= len(queries) <= 2 or not all(q.strip() for q in queries):
            raise ValueError("Для допоиска нужны 1–2 строки и patch=null.")
        return ""
    if queries:
        raise ValueError("В итоговом ответе corpus_queries должен быть пуст.")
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
        row["returned_model"] = response.get("model", "")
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
    if row["status"] == "ok" and row["duration_s"] > 45:
        row["status"] = "over_45s"
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", metavar="ID")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--effort", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--dry-run", action="store_true", help="Показать пары и хеши промптов без запросов.")
    args = parser.parse_args()
    cases, schema, instructions = load_inputs()
    ids = {case["id"] for case in cases}
    if args.cases:
        if set(args.cases) - ids:
            parser.error("Неизвестные кейсы: " + ", ".join(sorted(set(args.cases) - ids)))
        cases = [case for case in cases if case["id"] in args.cases]
    if args.dry_run:
        for case in cases:
            common = make_payload(case, schema, instructions, "", args.effort)
            digest = hashlib.sha256(json.dumps(common, ensure_ascii=False).encode()).hexdigest()
            print(case["id"], digest[:12], " ".join(args.models))
        print(f"{len(cases) * len(args.models)} вызовов в плане; сетевых запросов нет.")
        return

    from jsonschema import Draft202012Validator

    key = os.environ.get("GLASNA_API_KEY")
    if not key:
        parser.error("Задайте GLASNA_API_KEY или запустите --dry-run.")
    validator = Draft202012Validator(schema)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    out_dir = ROOT / "results" / stamp
    out_dir.mkdir(parents=True)
    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = None
        for case in cases:
            for alias in args.models:
                payload = make_payload(case, schema, instructions, MODELS[alias], args.effort)
                row = run_case(case, payload, key, validator, out_dir, alias)
                if writer is None:
                    writer = csv.DictWriter(csv_file, fieldnames=list(row), delimiter=";")
                    writer.writeheader()
                writer.writerow(row)
                csv_file.flush()
                print(case["id"], alias, row["status"], row["outcome"], row["cost_rub"], flush=True)
    print(csv_path)


if __name__ == "__main__":
    main()