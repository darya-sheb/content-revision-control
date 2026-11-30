"""Rule-based patch proposals and a reproducible validation run."""

import argparse
import difflib
import hashlib
import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Rule:
    name: str
    request_pattern: str
    fragment_pattern: str
    old_text: str
    new_text: str
    explanation: str


RULES = (
    Rule(
        "p_norm_domain",
        r"(?<!\w)p\s*=\s*(?:0[.,]0*[1-9]\d*|1/2)\b",
        r"положим \$\\\|x\\\|_p=\(\\sum_i \|x_i\|\^p\)\^\{1/p\}\$",
        "положим", r"при $p\ge 1$ положим",
        "Формула задаёт норму при p ≥ 1. При 0 < p < 1 "
        "неравенство треугольника нарушается, например на двух координатных векторах.",
    ),
    Rule(
        "unitary_adjoint",
        r"комплексн|сопряж[её]н|эрмитов",
        r"\\mathbb C[^$]*\$[^.]*унитарна, если \$U\^\{-1\}=U\^\\top\$",
        r"U^\top", "U^*",
        "Для унитарной матрицы над комплексными числами обратная матрица "
        "равна сопряжённо транспонированной.",
    ),
    Rule(
        "positive_definite_domain",
        r"нулев.{0,4}\s+вектор|0\s*>\s*0",
        r"положительно определена, если \$x\^\*Ax>0\$ для всех \$x\\in\\mathbb C\^n\$",
        r"для всех $x\in\mathbb C^n$", r"для всех ненулевых $x\in\mathbb C^n$",
        "Строгое неравенство в определении положительной определённости "
        "требуется только для ненулевых векторов.",
    ),
    Rule(
        "semidefinite_inequality",
        r"нулев.{0,4}\s+матриц|полуопредел[её]н",
        r"положительно полуопределена, если \$x\^\*Ax>0\$",
        "x^*Ax>0", r"x^*Ax\geq 0",
        "Положительная полуопределённость допускает нулевое значение "
        "квадратичной формы, в частности для нулевой матрицы.",
    ),
)


def invalid(field, explanation):
    return {
        "action": "invalid_request",
        "reason_code": "invalid_input",
        "invalid_field": field,
        "explanation": explanation,
        "patch": None,
        "sources": [],
    }


def predict(request, fragments):
    """Accept a request and a mapping (document, version, fragment) -> LaTeX."""
    for field in ("document_id", "target_fragment_id", "signal_type"):
        value = request.get(field)
        if not isinstance(value, str) or not value.strip():
            return invalid(field, "Укажите непустое строковое значение.")
    version = request.get("document_version")
    if type(version) is not int or version < 1:
        return invalid("document_version", "Ожидается положительный номер версии.")
    if request["signal_type"] not in ("student", "author", "methodist"):
        return invalid("signal_type", "Допустимы student, author и methodist.")
    remark = request.get("change_request")
    if not isinstance(remark, str) or not 1 <= len(remark.strip()) <= 1000:
        return invalid("change_request", "Введите замечание длиной от 1 до 1 000 символов.")

    key = (request["document_id"], version, request["target_fragment_id"])
    if key not in fragments:
        documents = {doc for doc, _, _ in fragments}
        versions = {(doc, ver) for doc, ver, _ in fragments}
        if key[0] not in documents:
            return invalid("document_id", "Документ не найден.")
        if key[:2] not in versions:
            return invalid("document_version", "Версия документа не найдена.")
        return invalid("target_fragment_id", "Фрагмент в указанной версии не найден.")

    latex = fragments[key]
    matches = [
        rule for rule in RULES
        if re.search(rule.request_pattern, remark, re.IGNORECASE)
        and re.search(rule.fragment_pattern, latex)
        and latex.count(rule.old_text) == 1
    ]
    if len(matches) != 1:
        return {
            "action": "needs_human_decision",
            "reason_code": "insufficient_context",
            "explanation": "Правила не подтверждают одну однозначную локальную правку.",
            "next_action": "Проверить замечание и формулу вручную.",
            "patch": None,
            "sources": [],
        }

    rule = matches[0]
    revised = latex.replace(rule.old_text, rule.new_text, 1)
    diff = "\n".join(difflib.unified_diff(
        latex.splitlines(), revised.splitlines(),
        fromfile="before", tofile="after", lineterm="", n=0,
    ))
    return {
        "action": "proposed_patch",
        "reason_code": "defect_confirmed",
        "explanation": rule.explanation,
        "sources": [key[2]],
        "patch": {
            "operation": "replace",
            "target_fragment_id": key[2],
            "old_text": rule.old_text,
            "new_text": rule.new_text,
            "diff": diff,
        },
        "checks": {"target_exists": True, "old_text_unique": True},
        "rule": rule.name,
    }


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def unique_index(rows, key, path):
    result = {}
    for row in rows:
        item_key = key(row)
        if item_key in result:
            raise ValueError(f"Duplicate key {item_key!r} in {path}")
        result[item_key] = row
    return result


def ratio(count, total):
    return {"count": count, "total": total, "value": count / total if total else None}


def score(cases):
    total = len(cases)
    expected_actions = Counter(case["expected_action"] for case in cases)
    actions = Counter(case["prediction"]["action"] for case in cases)
    return {
        "cases": total,
        "action_accuracy": ratio(sum(c["action_match"] for c in cases), total),
        "expected_actions": expected_actions,
        "predicted_actions": actions,
        "manual_review_rate": ratio(actions["needs_human_decision"], total),
        "exact_patch_rate": ratio(sum(c["patch_exact"] for c in cases), expected_actions["proposed_patch"]),
        "exact_patches_per_proposal": ratio(sum(c["patch_exact"] for c in cases), actions["proposed_patch"]),
        "manual_review_reason_match": ratio(
            sum(c["reason_match"] for c in cases if c["expected_action"] == "needs_human_decision"),
            expected_actions["needs_human_decision"],
        ),
        "invalid_field_match": ratio(
            sum(c["invalid_field_match"] for c in cases), expected_actions["invalid_request"],
        ),
    }


def run(args):
    started = time.perf_counter()
    eval_dir = args.eval_dir
    manifest = eval_dir / "manifest.json"
    case_ids = json.loads(manifest.read_text(encoding="utf-8"))["validation"]["case_ids"]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("Duplicate case IDs in validation manifest")
    datasets = ("student", "synthetic") if args.dataset == "all" else (args.dataset,)
    used_files = [manifest, Path(__file__).resolve()]
    gold_files = {}
    cases = {}

    for dataset in datasets:
        input_path = eval_dir / "inputs" / f"{dataset}_inputs.jsonl"
        fragment_path = eval_dir / "fragments" / f"{dataset}_fragments.jsonl"
        if dataset == "student" and args.student_fragments is not None:
            fragment_path = args.student_fragments
        inputs = unique_index(read_jsonl(input_path), lambda row: row["id"], input_path)
        index = unique_index(
            read_jsonl(fragment_path),
            lambda row: (row["document_id"], row["document_version"], row["fragment_id"]),
            fragment_path,
        )
        fragments = {key: row["latex"] for key, row in index.items()}
        for case_id in case_ids:
            if case_id not in inputs:
                continue
            if case_id in cases:
                raise ValueError(f"Duplicate case ID across input datasets: {case_id}")
            start = time.perf_counter()
            prediction = predict(inputs[case_id]["input"], fragments)
            cases[case_id] = {
                "id": case_id,
                "dataset": dataset,
                "prediction": prediction,
                "latency_ms": (time.perf_counter() - start) * 1000,
                "api_cost_usd": 0,
            }
        gold_files[dataset] = eval_dir / "golden" / f"{dataset}_gold.jsonl"
        used_files.extend((input_path, fragment_path, gold_files[dataset]))

    if not cases or (args.dataset == "all" and set(cases) != set(case_ids)):
        raise ValueError("Validation cases are missing from the selected input files")

    gold = {
        dataset: unique_index(read_jsonl(path), lambda row: row["id"], path)
        for dataset, path in gold_files.items()
    }
    results = []
    for case_id in case_ids:
        if case_id not in cases:
            continue
        case = cases[case_id]
        expected = gold[case["dataset"]][case_id]["gold"]
        prediction = case["prediction"]
        patch = prediction["patch"]
        action_match = prediction["action"] == expected["expected_action"]
        case.update(
            expected_action=expected["expected_action"],
            expected_reason_code=expected["expected_reason_code"],
            action_match=action_match,
            reason_match=action_match and prediction["reason_code"] == expected["expected_reason_code"],
            patch_exact=(
                expected["expected_action"] == "proposed_patch"
                and patch is not None
                and expected["expected_patch"] is not None
                and patch["target_fragment_id"] in expected["expected_source_fragment_ids"]
                and all(patch.get(key) == expected["expected_patch"].get(key)
                        for key in ("operation", "old_text", "new_text"))
            ),
            invalid_field_match=(
                expected["expected_action"] == "invalid_request"
                and action_match
                and prediction["invalid_field"] == expected.get("expected_invalid_field")
            ),
        )
        results.append(case)

    latencies = sorted(case["latency_ms"] for case in results)
    return {
        "metadata": {
            "mode": "baseline_rules",
            "split": "validation",
            "dataset": args.dataset,
            "model": None,
            "prompts": [],
            "temperature": None,
            "seed": None,
            "sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in used_files},
        },
        "metrics": {
            **score(results),
            "predict_p50_ms": latencies[math.ceil(len(latencies) * 0.50) - 1],
            "predict_p95_ms": latencies[math.ceil(len(latencies) * 0.95) - 1],
            "api_cost_usd": 0,
            "run_duration_ms": (time.perf_counter() - started) * 1000,
        },
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=Path("eval"))
    parser.add_argument("--dataset", choices=("all", "student", "synthetic"), default="all")
    parser.add_argument("--student-fragments", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Baseline run failed: {error}\n")
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
