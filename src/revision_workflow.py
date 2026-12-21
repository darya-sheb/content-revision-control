"""Ограниченный оркестратор: первый вызов и максимум один повтор."""

import copy
import json
from time import monotonic
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

import psycopg
import tiktoken
from jsonschema import Draft202012Validator, ValidationError

from context_retrieval import search_more

ENDPOINT = "https://business.glasna.ru/v1/responses"
MODEL = "mistral-5-flash"
INPUT_LIMIT = 4500
INPUT_TOTAL_LIMIT = 9000
OUTPUT_LIMIT = 5000
TOKEN_RESERVE = 400
BUILD_RESERVE = 20


def validate_response(answer, targets, context, first, targets_version):
    allowed = {item["fragment_id"]: item["latex"] for item in targets}
    source_ids = set(allowed) | {item["fragment_id"] for item in context}
    for item in answer["sources"]:
        if item["fragment_id"] not in source_ids or item["document_version"] != targets_version:
            raise ValueError("Источник не был передан модели или относится к другой версии.")
    outcome = answer["outcome"]
    patch = answer["patch"]
    if not answer["explanation"].strip():
        raise ValueError("Нужно непустое объяснение.")
    if outcome == "request_context":
        queries = answer["corpus_queries"]
        if (not first or patch is not None or answer["reason_code"] is not None
            or answer["next_action"] is not None or not 1 <= len(queries) <= 2
            or any(not q.strip() for q in queries) or len(set(q.strip() for q in queries)) != len(queries)):
            raise ValueError("request_context требует 1–2 разных запросов, без патча, причины и next_action.")
        return
    if answer["corpus_queries"]:
        raise ValueError("Для итогового исхода corpus_queries должен быть пустым.")
    expected = {"proposed_patch": "defect_confirmed", "no_change": "defect_not_found"}
    if outcome in expected and not any(item["fragment_id"] in allowed for item in answer["sources"]):
        raise ValueError("Нет ссылки на подтверждённый блок.")
    if outcome in expected and answer["reason_code"] != expected[outcome]:
        raise ValueError("Исход и причина не согласованы.")
    if outcome == "needs_human_decision" and (
        not answer["reason_code"] or answer["reason_code"] in expected.values()
        or not (answer["next_action"] or "").strip()
    ):
        raise ValueError("Для ручного разбора нужны причина и следующее действие.")
    if outcome != "proposed_patch":
        if patch is not None:
            raise ValueError("Патч допустим только для proposed_patch.")
        return
    if not patch or not patch["blocks"]:
        raise ValueError("Патч не содержит изменённых блоков.")
    seen = set()
    for item in patch["blocks"]:
        fid = item["fragment_id"]
        if fid not in allowed or fid in seen:
            raise ValueError("Патч содержит недопустимый или повторный ID.")
        seen.add(fid)
        if not item["new_text"].strip() or item["new_text"].strip() == allowed[fid].strip():
            raise ValueError("Текст изменённого блока пуст или совпадает с исходным.")


def make_payload(config, scope, comment, targets, context, first, output_limit, retry=None, history=None):
    schema = copy.deepcopy(config["schema"])
    if first:
        schema["properties"]["outcome"]["enum"].append("request_context")
    data = {
        "document_id": scope[0], "document_version": scope[1],
        "change_request": comment,
        "target_fragment_ids": [x["fragment_id"] for x in targets],
        "targets": [{"fragment_id": x["fragment_id"], "latex": x["latex"]} for x in targets],
        "context": context,
    }
    if history:
        data["history"] = history
    if retry is not None:
        data["retry"] = retry
    instructions = config["instructions"] + "\n\n" + (config["first_step"] if first else config["final_step"])
    if history:
        instructions += ("\nИстория содержит уточнения и комментарий методиста, а предыдущий патч — "
                         "не утверждённое предложение. Учитывай замечания, но проверяй математические факты "
                         "по конспекту. Все изменения рассчитывай от точного исходного LaTeX цели, "
                         "не от предыдущего патча.")
    return {
        "model": MODEL,
        "instructions": instructions,
        "input": json.dumps(data, ensure_ascii=False, separators=(",", ":")),
        "max_output_tokens": output_limit,
        "reasoning": {"effort": "low"},
        "text": {"format": {"type": "json_schema", "name": "revision",
                            "strict": True, "schema": schema}},
    }


def estimated_tokens(payload, tokenizer):
    return sum(len(tokenizer.encode_ordinary(text)) for text in (
        payload["instructions"], payload["input"],
        json.dumps(payload["text"], ensure_ascii=False, separators=(",", ":")),
    )) + TOKEN_RESERVE


def fit_context(config, scope, comment, targets, context, tokenizer, first=True,
                output_limit=OUTPUT_LIMIT, retry=None, history=None,
                remaining_input=INPUT_TOTAL_LIMIT):
    context = list(context)
    omitted = []
    retry = copy.deepcopy(retry)
    limit = min(INPUT_LIMIT, remaining_input)

    mandatory = make_payload(
        config, scope, comment, targets, [], first,
        output_limit, retry, history
    )

    if estimated_tokens(mandatory, tokenizer) > limit:
        first = False
        limit = remaining_input
    # Сначала удаляем старую выдачу, затем соседей, ссылки, допоиск.
    priority = {"retrieved": 0, "neighbor": 1, "reference": 2, "followup": 3}
    while True:
        payload = make_payload(config, scope, comment, targets, context, first, output_limit, retry, history)
        estimate = estimated_tokens(payload, tokenizer)
        if estimate <= limit:
            return payload, context, estimate, omitted
        if not context:
            raise ValueError("Обязательный вход не помещается в оценочный бюджет. Сузьте область.")
        index = min(range(len(context)), key=lambda i: (priority[context[i]["kind"]], -i))
        removed = context.pop(index)
        omitted.append(removed["fragment_id"])
        if removed["kind"] == "followup" and retry:
            retry.setdefault("omitted_followup_ids", []).append(removed["fragment_id"])


def technical_result(message):
    # Системный отказ, не семантическая классификация моделью.
    return {"outcome": "needs_human_decision", "reason_code": None,
            "explanation": message, "patch": None, "sources": [],
            "next_action": "Проверьте замечание вручную или повторите обработку позже.",
            "corpus_queries": []}


def read_answer(response, payload, targets, context, first, version):
    output = "".join(
        part["text"] for item in response.get("output", []) if item.get("type") == "message"
        for part in item.get("content", []) if part.get("type") == "output_text"
    )
    answer = json.loads(output)
    Draft202012Validator(payload["text"]["format"]["schema"]).validate(answer)
    validate_response(answer, targets, context, first, version)
    return answer


from telemetry import traced, generation, report_record, flush

@generation
def call_model(payload, key, timeout):
    request = Request(ENDPOINT, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


@traced("orchestration")
def run_revision(config, connection, scope, source_path, catalog, targets, comment,
                 context, encoder, key, deadline, record, save, target_only=False,
                 model_call=call_model, followup_search=search_more, tokenizer=None, history=None):
    """Возвращает результат; trace сохраняется до и после каждого вызова."""
    if tokenizer is None:
        tokenizer = tiktoken.get_encoding("cl100k_base")
    output_left = OUTPUT_LIMIT
    input_total = 0
    retry = None
    record["steps"] = []
    record["technical_status"] = "ok"

    def fail(status, message):
        record["technical_status"] = status
        return technical_result(message)

    for attempt in range(2):
        first = attempt == 0 and not target_only
        try:
            payload, context, estimate, omitted = fit_context(
                config, scope, comment, targets, context, tokenizer, first, output_left, retry, history,
                remaining_input=INPUT_TOTAL_LIMIT - input_total,
            )
        except ValueError as error:
            return fail("input_budget", str(error))
        first = "request_context" in payload["text"]["format"]["schema"]["properties"]["outcome"]["enum"]
        input_cap = min(
            INPUT_TOTAL_LIMIT - input_total,
            INPUT_LIMIT if estimate <= INPUT_LIMIT else INPUT_TOTAL_LIMIT
        )
        step = {"attempt": attempt + 1, "request": payload, "input_cap": input_cap,
                "estimated_input_tokens": estimate, "omitted_context_ids": omitted,
                "context_ids": [item["fragment_id"] for item in context]}
        record["steps"].append(step)
        # Сохраняем также последний вход для следующего этапа проверки патча.
        record["request"] = payload
        record["context_ids"] = step["context_ids"]
        save()
        timeout = min(45, deadline - monotonic() - BUILD_RESERVE)
        if timeout <= 0:
            return fail("deadline", "Не осталось времени для вызова модели.")
        if output_left <= 0:
            return fail("output_budget", "Исчерпан выходной бюджет модели.")
        print(f"Вызов {attempt + 1}: контекст {len(context)}, оценка входа {estimate}, "
              f"лимит выхода {output_left}", flush=True)
        started = monotonic()
        try:
            response = model_call(payload, key, timeout)
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
            step["error"] = type(error).__name__
            step["api_seconds"] = round(monotonic() - started, 3)
            save()
            return fail("api_error", "Вызов модели не завершился корректно.")
        step["api_seconds"] = round(monotonic() - started, 3)
        step["response"] = response
        record["response"] = response
        save()
        if monotonic() > deadline - BUILD_RESERVE or step["api_seconds"] > timeout:
            return fail("deadline", "Истёк бюджет времени вызова модели.")
        if not str(response.get("model", "")).lower().startswith(MODEL):
            return fail("model_mismatch", "Провайдер вернул неожиданную модель.")
        usage = response.get("usage") or {}
        inp, out = usage.get("input_tokens"), usage.get("output_tokens")
        if (type(inp) is not int or type(out) is not int
                or inp < 0 or out < 0 or inp > input_cap or out > output_left):
            return fail("token_budget", "Расход токенов неизвестен или превышает бюджет.")
        input_total += inp
        output_left -= out
        record["input_tokens"] = input_total
        record["output_tokens"] = OUTPUT_LIMIT - output_left
        if input_total > INPUT_TOTAL_LIMIT:
            return fail("token_budget", "Исчерпан суммарный входной бюджет.")
        if response.get("status") != "completed":
            return fail("incomplete_response", "Модель не вернула завершённый ответ.")
        try:
            answer = read_answer(response, payload, targets, context, first, scope[1])
        except (ValueError, ValidationError, KeyError, TypeError) as error:
            # Не передаём полный невалидный JSON: только короткое описание нарушения.
            message = error.message if isinstance(error, ValidationError) else str(error)
            step["validation_error"] = message[:500]
            save()
            if attempt == 1 or target_only or not first:
                return fail("invalid_response", "Не удалось получить корректный структурированный ответ.")
            retry = {"kind": "format_error", "error": message[:500]}
            continue
        step["answer"] = answer
        save()
        if answer["outcome"] != "request_context":
            return answer
        if output_left <= 0:
            return fail("output_budget", "Не осталось токенов для итогового ответа.")
        # Схема и проверка выше разрешают request_context только на первом шаге.
        queries = [x.strip() for x in answer["corpus_queries"]]
        excluded = [x["fragment_id"] for x in targets + context]
        retry = {"kind": "followup_search", "queries": queries, "status": "empty"}
        try:
            # Savepoint: сбой SQL не оставит соединение в aborted transaction.
            with connection.transaction():
                extra, truncated = followup_search(
                    connection, scope, source_path, catalog, queries, excluded, encoder,
                    min(monotonic() + 5, deadline - BUILD_RESERVE),
                )
            retry["status"] = "ok" if extra else "empty"
            retry["query_truncated"] = truncated
            context.extend(extra)
        except (TimeoutError, psycopg.errors.QueryCanceled):
            retry["status"] = "timeout"
        except (OSError, ValueError, KeyError, RuntimeError, psycopg.Error):
            retry["status"] = "error"
        step["followup"] = retry
        save()
        print("Допоиск:", retry["status"], flush=True)
    return fail("invalid_response", "Повторный вызов не дал итогового решения.")
