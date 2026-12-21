"""Готовит слепое ревью и считает качество патчей и объяснений раздельно."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import subprocess


MODES = ("target_only", "with_context")
TECHNICAL_FIELDS = ("input_tokens", "output_tokens", "cost_rub", "duration_s")
GRADE_FIELDS = ("patch_ok", "explanation_ok", "note")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=";"))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def extract_answer(path):
    response = json.loads(path.read_text(encoding="utf-8"))
    return json.loads("".join(
        part["text"]
        for item in response.get("output", []) if item.get("type") == "message"
        for part in item.get("content", []) if part.get("type") == "output_text"
    ))


def apply_patch(source, targets, blocks):
    ranges = {target["fragment_id"]: target for target in targets}
    used = set()
    edits = []
    for block in blocks:
        fid = block["fragment_id"]
        if fid not in ranges or fid in used:
            raise ValueError(f"Патч содержит недопустимый или повторный ID: {fid}.")
        used.add(fid)
        target = ranges[fid]
        start, end = target["start_offset"], target["end_offset"]
        if source[start:end] != target["latex"]:
            raise ValueError(f"Исходный LaTeX не совпал с фрагментом {fid}.")
        replacement = block["new_text"]
        newline = re.search(r"(?:\r?\n)+$", target["latex"])
        if newline:
            replacement = replacement.rstrip("\r\n") + newline[0]
        edits.append((start, end, replacement))
    previous_start = len(source)
    for start, end, replacement in sorted(edits, reverse=True):
        if end > previous_start:
            raise ValueError("Диапазоны фрагментов пересекаются.")
        source = source[:start] + replacement + source[end:]
        previous_start = start
    return source


def build_variant(source, destination):
    destination.mkdir(parents=True)
    tex = destination / "document.tex"
    tex.write_bytes(source.encode("utf-8"))
    command = ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode",
               "-halt-on-error", tex.name]
    with (destination / "build.log").open("wb") as log:
        for _ in range(2):
            run = subprocess.run(command, cwd=destination, stdout=log,
                                 stderr=subprocess.STDOUT, timeout=120)
            if run.returncode:
                return "failed"
    return "ok" if (destination / "document.pdf").is_file() else "failed"


def blinded_order(case_id):
    bit = hashlib.sha256(case_id.encode()).digest()[0] % 2
    return MODES[::-1] if bit else MODES


def code_block(text):
    ticks = max((len(m[0]) for m in re.finditer(r"`+", text)), default=0)
    fence = "`" * max(3, ticks + 1)
    return f"{fence}\n{text}\n{fence}\n"


def prepare(args):
    bundle = json.loads(args.data.read_text(encoding="utf-8"))
    cases = bundle["cases"]
    technical = {(r["case"], r["mode"]): r for r in read_csv(args.run / "summary.csv")}
    pairs = {(case["id"], mode) for case in cases for mode in MODES}
    if set(technical) != pairs:
        raise ValueError("Отчёт прогона должен содержать оба режима для каждого кейса validation.")
    if args.out.exists():
        raise ValueError(f"Папка {args.out} уже существует. Укажите новый каталог для ревью.")
    if not args.source.is_file():
        raise ValueError(f"Исходник не найден: {args.source}.")
    source = args.source.read_bytes().decode("utf-8")
    args.out.mkdir(parents=True)
    if args.build:
        baseline_status = build_variant(source, args.out / "pdf" / "baseline")
        if baseline_status != "ok":
            raise ValueError("Исходный PDF не собрался. Проверьте pdf/baseline/build.log.")
    keys = {}
    grades = []
    report = [
        "# Ревью правок и объяснений",
        "",
        "Для патча поставьте 1, если исправлен нужный дефект, сохранены корректный материал "
        "и вёрстка, а автоматические проверки пройдены. Сравните PDF с исходником и "
        "проверьте допустимый прирост читаемого текста. Для смысла объяснения поставьте 1, "
        "если оно отвечает на замечание, математически верно, а вывод или причина эскалации "
        "обоснованы. Оценки независимы.",
        "",
        "В review-scores.csv укажите 0 или 1 для каждого применимого критерия. "
        "Патч оцениваем только на кейсах с эталонной правкой. "
        "Автоматические нули оставьте без изменений. Имя режима раскрывается только при подсчёте.",
        "",
    ]
    for case in cases:
        cid = case["id"]
        gold = case["review_reference"]
        want_patch = gold["expected_action"] == "proposed_patch"
        eligible = all(technical[cid, mode]["input_budget_ok"] != "False" for mode in MODES)
        report.extend([
            f"## {cid}",
            "",
            case["change_request"],
            "",
            f"Ожидаемый исход — `{gold['expected_action']}`, причина — `{gold['expected_reason_code']}`.",
            "",
            gold["expected_rationale"],
            "",
        ])
        if not eligible:
            report.extend(["Один из вызовов вышел за 4 500 входных токенов. Пара исключена из основных метрик качества.", ""])
        for letter, mode in zip("AB", blinded_order(cid), strict=True):
            review_id = f"{cid}-{letter}"
            row = technical[cid, mode]
            stem = args.run / mode / cid
            fmt_ok = row["schema_ok"] == "True" and row["checks_ok"] == "True"
            valid = fmt_ok and row["status"] == "ok"
            action_match = valid and row["outcome"] == gold["expected_action"] and row["reason"] == gold["expected_reason_code"]
            answer = extract_answer(stem.with_suffix(".raw.json")) if fmt_ok else None
            build = "not_needed"
            if valid and answer["outcome"] == "proposed_patch":
                patched = apply_patch(source, case["targets"], answer["patch"]["blocks"])
                build = build_variant(patched, args.out / "pdf" / review_id) if args.build else "not_run"
            autofail_patch = want_patch and (not action_match or build == "failed")
            keys[review_id] = {
                "case": cid, "mode": mode, "eligible": eligible, "want_patch": want_patch,
                "action_match": action_match, "autofail_patch": autofail_patch,
                "autofail_explanation": not valid,
                **{name: row[name] for name in TECHNICAL_FIELDS},
            }
            grades.append({
                "sample": review_id, "patch_ok": "0" if eligible and autofail_patch else "",
                "explanation_ok": "0" if eligible and not valid else "", "note": "",
            })
            report += [f"### Ответ {letter}", "", f"Статус — `{row['status']}`. Сборка — `{build}`.", ""]
            if build == "ok":
                report += [f"[PDF с патчем](pdf/{review_id}/document.pdf) · [Исходный PDF](pdf/baseline/document.pdf)", ""]
            if answer is not None:
                report += [
                    f"Исход — `{answer['outcome']}`, причина — `{answer['reason_code']}`.", "",
                    answer["explanation"], "",
                ]
                if answer.get("next_action"):
                    report += [f"Следующее действие — {answer['next_action']}", ""]
            diff = stem.with_suffix(".diff")
            if diff.is_file():
                report += [code_block(diff.read_text(encoding="utf-8")), ""]
    write_csv(args.out / "review-scores.csv", grades, ("sample", *GRADE_FIELDS))
    (args.out / "review.md").write_text("\n".join(report), encoding="utf-8")
    (args.out / "review-key.json").write_text(json.dumps(keys, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Подготовлено {len(grades)} ответов: {args.out / 'review.md'}")


def grade(row, field, automatic_zero):
    if automatic_zero:
        if row[field].strip() not in {"", "0"}:
            raise ValueError(f"{row['sample']}: технический отказ не засчитывается.")
        return 0
    value = row[field].strip()
    if value not in {"0", "1"}:
        raise ValueError(f"{row['sample']}: заполни {field} значением 0 или 1.")
    return int(value)


def summarize(args):
    key = json.loads((args.review / "review-key.json").read_text(encoding="utf-8"))
    grades = {row["sample"]: row for row in read_csv(args.review / "review-scores.csv")}
    if grades.keys() != key.keys():
        raise ValueError("ID в таблице оценок не совпадают с ключом ревью.")
    by_case = {}
    summary = {}
    for mode in MODES:
        records = [(sample, row) for sample, row in key.items() if row["mode"] == mode]
        eligible = [(sample, row) for sample, row in records if row["eligible"]]
        patches = []
        explanations = []
        for sample, row in eligible:
            review = grades[sample]
            patch = grade(review, "patch_ok", row["autofail_patch"]) if row["want_patch"] else None
            explanation = grade(review, "explanation_ok", row["autofail_explanation"])
            if patch is not None:
                patches.append(patch)
            explanations.append(explanation)
            by_case.setdefault(row["case"], {})[mode] = {"patch_ok": patch, "explanation_ok": explanation}
        numeric = {
            name: [float(row[name]) for _, row in records if row[name] != ""]
            for name in TECHNICAL_FIELDS
        }
        summary[mode] = {
            "eligible_cases": len(eligible),
            "excluded_cases": len(records) - len(eligible),
            "actions_correct": sum(row["action_match"] for _, row in eligible),
            "patches_correct": sum(patches), "patch_cases": len(patches),
            "explanations_correct": sum(explanations), "explanation_cases": len(explanations),
            "sum_input_tokens": sum(numeric["input_tokens"]),
            "sum_output_tokens": sum(numeric["output_tokens"]),
            "sum_cost_rub": round(sum(numeric["cost_rub"]), 6) if numeric["cost_rub"] else None,
            "cost_observed_calls": len(numeric["cost_rub"]),
            "median_duration_s": median(numeric["duration_s"]) if numeric["duration_s"] else None,
        }
        print(f"{mode}: правки {sum(patches)}/{len(patches)}, объяснения {sum(explanations)}/{len(explanations)}")
    out = args.review / "comparison.json"
    out.write_text(json.dumps({"summary": summary, "by_case": by_case}, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--run", required=True, type=Path)
    prep.add_argument("--data", type=Path, default=Path("eval/inputs/context-validation-cases.json"))
    prep.add_argument("--source", type=Path, default=Path("data/matcompbook_corpus.tex"))
    prep.add_argument("--out", required=True, type=Path)
    prep.add_argument("--build", action="store_true", help="Собрать PDF исходника и каждого патча через pdflatex.")
    score = commands.add_parser("summarize")
    score.add_argument("--review", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args)
        else:
            summarize(args)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
