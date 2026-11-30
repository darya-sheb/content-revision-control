import json
import sys
import time
from pathlib import Path

from openai import APIConnectionError, APIStatusError, OpenAI

from ..validation import SCHEMA, VALIDATOR, manual_review, validate_prediction, validate_request


MAX_OUTPUT_TOKENS = 2500
TIMEOUT_SECONDS = 120


def technical_failure(error, usage):
    prediction = manual_review(
        "technical_error",
        "Не удалось получить проверенный результат.",
        "Проверить замечание и фрагмент вручную.",
    )
    return prediction, {**usage, "error": error}


class LLMBaseline:
    def __init__(self, args):
        self.model = args.model
        self.effort = args.reasoning_effort
        self.prices = {"input": args.input_price, "output": args.output_price}
        self.prompt_path = Path(__file__).resolve().parents[2] / "prompts" / "baseline_llm.md"
        self.prompt = self.prompt_path.read_text(encoding="utf-8")
        self.client = OpenAI(timeout=TIMEOUT_SECONDS, max_retries=0)
        self.request_number = 0

    def metadata(self):
        return {
            "model": self.model,
            "reasoning_effort": self.effort,
            "temperature": None,
            "seed": None,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "timeout_seconds": TIMEOUT_SECONDS,
            "prompts": [{"file": str(self.prompt_path), "text": self.prompt}],
            "schema": SCHEMA,
            "list_prices_usd_per_million_tokens": self.prices,
            "cost_method": "API usage at uncached list prices",
        }

    def __call__(self, request, fragments, *, case_id):
        key, error = validate_request(request, fragments)
        if error:
            return error, {"api_calls": 0, "api_cost_usd": 0}

        fragment_id = key[2]
        latex = fragments[key]
        payload = json.dumps({
            "target_fragment_id": fragment_id,
            "signal_type": request["signal_type"],
            "change_request": request["change_request"],
            "latex": latex,
        }, ensure_ascii=False)
        usage = {"api_calls": 1, "api_cost_usd": None, "schema_valid": False}

        self.request_number += 1
        print(f"запрос номер {self.request_number} ({case_id})...", file=sys.stderr, flush=True)
        started = time.monotonic()

        try:
            response = self.client.responses.create(
                model=self.model,
                reasoning={"effort": self.effort},
                instructions=self.prompt,
                input=payload,
                text={"format": {
                    "type": "json_schema",
                    "name": "revision_decision",
                    "strict": True,
                    "schema": SCHEMA,
                }},
                max_output_tokens=MAX_OUTPUT_TOKENS,
                store=False,
            )
        except APIConnectionError as error:
            return technical_failure(type(error).__name__, usage)
        except APIStatusError as error:
            if error.status_code in (400, 401, 403, 404, 422):
                raise ValueError(
                    f"Проверьте настройки API или доступ к модели (HTTP {error.status_code})."
                ) from error
            return technical_failure(f"http_{error.status_code}", usage)
        finally:
            elapsed = time.monotonic() - started
            print(f"запрос завершился elapsed_time: {elapsed:.2f} с", file=sys.stderr, flush=True)

        usage["model"] = response.model
        if response.usage is not None:
            tokens = response.usage
            usage["input_tokens"] = tokens.input_tokens
            usage["output_tokens"] = tokens.output_tokens
            usage["api_cost_usd"] = (
                tokens.input_tokens * self.prices["input"]
                + tokens.output_tokens * self.prices["output"]
            ) / 1_000_000

        if response.status != "completed":
            return technical_failure(f"response_{response.status}", usage)

        try:
            prediction = json.loads(response.output_text)
        except json.JSONDecodeError:
            return technical_failure("missing_or_invalid_json", usage)

        usage["schema_valid"] = VALIDATOR.is_valid(prediction)
        if not usage["schema_valid"]:
            return technical_failure("invalid_schema", usage)

        error = validate_prediction(prediction, fragment_id, latex)
        if error:
            return technical_failure(error, usage)
        return prediction, usage