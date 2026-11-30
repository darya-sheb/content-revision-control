import time
from pathlib import Path

from .. import io, validation
from . import rules


def run_baseline(args):
    started = time.perf_counter()
    case_ids, requests, fragments, files = io.load_validation(
        args.eval_dir, args.dataset, args.student_fragments,
    )
    files.extend(Path(module.__file__) for module in (io, validation, rules))
    files.append(Path(__file__))

    metadata = {
        "mode": "baseline_llm" if args.llm else "baseline_rules",
        "split": "validation",
        "dataset": args.dataset,
        "model": None,
        "prompts": [],
        "temperature": None,
        "seed": None,
    }

    if args.llm:
        from . import llm_baseline

        llm = llm_baseline.LLMBaseline(args)
        metadata.update(llm.metadata())
        files.extend((Path(llm_baseline.__file__), llm.prompt_path))

    metadata["sha256"] = {str(path): io.sha256(path) for path in files}

    results = []
    for case_id in case_ids:
        dataset, request = requests[case_id]
        case_started = time.perf_counter()
        if args.llm:
            prediction, usage = llm(request, fragments[dataset], case_id=case_id)
        else:
            prediction = rules.predict(request, fragments[dataset])
            usage = {"api_calls": 0, "api_cost_usd": 0}

        results.append({
            "id": case_id,
            "dataset": dataset,
            "prediction": prediction,
            "latency_ms": (time.perf_counter() - case_started) * 1000,
            **usage,
        })

    return {
        "metadata": metadata,
        "results": results,
        "run_duration_ms": (time.perf_counter() - started) * 1000,
    }