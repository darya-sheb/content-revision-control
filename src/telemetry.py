import os
import hashlib
from contextlib import contextmanager, ExitStack
from functools import wraps, lru_cache


@lru_cache(maxsize=1)
def client():
    if not os.getenv("LANGFUSE_PUBLIC_KEY"):
        return None

    try:
        from langfuse import get_client
        return get_client()
    except Exception:
        return None


def update(obs, **kwargs):
    if obs is not None:
        try:
            obs.update(**kwargs)
        except Exception:
            pass


@contextmanager
def span(name, **kwargs):
    stack = ExitStack()
    obs = None
    lf = client()

    if lf is not None:
        try:
            obs = stack.enter_context(
                lf.start_as_current_observation(name=name, **kwargs)
            )
        except Exception:
            pass

    try:
        yield obs
    except Exception as exc:
        update(obs, level="ERROR",
               status_message=type(exc).__name__)
        raise
    finally:
        try:
            stack.close()
        except Exception:
            pass


def traced(name):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            with span(name):
                return fn(*args, **kwargs)
        return wrapped
    return decorate


@lru_cache(maxsize=1)
def get_prompt():
    lf = client()
    version = os.getenv("LANGFUSE_PROMPT_VERSION")

    if lf is not None and version:
        try:
            return lf.get_prompt(
                "crc-revision", version=int(version)
            )
        except Exception:
            pass
    return None


def generation(fn):
    @wraps(fn)
    def wrapped(payload, *args, **kwargs):
        instructions = payload.get("instructions", "")
        prompt = get_prompt()

        if prompt and not instructions.startswith(prompt.prompt):
            prompt = None

        meta = {
            "prompt_sha256": hashlib.sha256(
                instructions.encode()
            ).hexdigest(),
            "max_output_tokens": payload.get("max_output_tokens"),
            "reasoning": payload.get("reasoning"),
        }

        with span(
            "llm-call",
            as_type="generation",
            model=payload.get("model"),
            prompt=prompt,
            metadata=meta,
        ) as obs:
            response = fn(payload, *args, **kwargs)
            usage = response.get("usage") or {}

            update(
                obs,
                output={"status": response.get("status")},
                usage_details={
                    k: usage[v]
                    for k, v in [
                        ("input", "input_tokens"),
                        ("output", "output_tokens"),
                    ]
                    if isinstance(usage.get(v), int)
                },
                metadata={
                    **meta,
                    "cost_rub": usage.get("cost_rub"),
                },
            )
            return response
    return wrapped


def report_record(record, **extra):
    lf = client()
    if lf is None:
        return

    try:
        record["langfuse_trace_id"] = lf.get_current_trace_id()
        lf.update_current_span(metadata={
            **extra,
            "status": record.get("technical_status"),
            "outcome": (record.get("answer") or {}).get("outcome"),
            "context_ids": record.get("context_ids"),
            "cost_rub": record.get("cost_rub"),
            "elapsed_seconds": record.get("elapsed_seconds"),
            "api_calls": len(record.get("steps", [])),
        })
    except Exception:
        pass


def flush():
    lf = client()
    if lf:
        try:
            lf.flush()
        except Exception:
            pass