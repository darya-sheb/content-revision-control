import argparse
import math
import os
from pathlib import Path

from revision_eval.io import read_json, write_json, write_text


def save_scored_report(source, eval_dir, output):
    from revision_eval.report import render
    from revision_eval.scoring import score_report

    markdown = eval_dir / "results" / "reports" / f"{output.stem}.md"

    if source.resolve() in (output.resolve(), markdown.resolve()):
        raise ValueError("Путь к отчёту совпадает с путём к исходному JSON.")

    scored = score_report(read_json(source), eval_dir)
    markdown_text = render(scored)

    write_json(output, scored)
    write_text(markdown, markdown_text)
    print(f"Метрики: {output}")
    print(f"Отчёт: {markdown}")


def main():
    parser = argparse.ArgumentParser(
        description="Запуск eval для Content Revision Control.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline", action="store_true", help="Сохранить ответы по кейсам.")
    mode.add_argument("--pipeline", action="store_true", help="Прогнать baseline и собрать отчёт.")
    mode.add_argument("--scenarios", action="store_true", help="Запустить многошаговые проверки.")
    mode.add_argument("--score", type=Path, metavar="JSON", help="Оценить сохранённые ответы.")

    parser.add_argument("--llm", action="store_true", help="Использовать LLM-бейзлайн.")
    parser.add_argument("--eval-dir", type=Path, default=Path("eval"))
    parser.add_argument("--dataset", choices=("all", "student", "synthetic"), default="all")
    parser.add_argument("--student-fragments", type=Path)
    parser.add_argument("--out", type=Path, help="Путь к выходному JSON.")
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--input-price", type=float, default=2.0)
    parser.add_argument("--output-price", type=float, default=10.0)
    args = parser.parse_args()

    if args.llm and not (args.baseline or args.pipeline):
        parser.error("--llm используется вместе с --baseline или --pipeline.")
    if args.llm and not os.environ.get("OPENAI_API_KEY"):
        parser.error("Укажи OPENAI_API_KEY в окружении.")
    if args.llm and not all(
        math.isfinite(price) and price >= 0
        for price in (args.input_price, args.output_price)
    ):
        parser.error("Укажи конечные неотрицательные тарифы.")
    if args.out is not None and args.out.suffix.lower() != ".json":
        parser.error("--out должен указывать на файл .json.")

    results_dir = args.eval_dir / "results"
    try:
        if args.baseline or args.pipeline:
            from revision_eval.baseline.runner import run_baseline

            config = "llm" if args.llm else "rules"
            subset = "" if args.dataset == "all" else f"_{args.dataset}"
            stem = f"baseline_{config}_validation{subset}"

            raw_path = results_dir / "raw" / f"{stem}_raw.json"
            scores_path = results_dir / "scores" / f"{stem}_scored.json"

            if args.pipeline:
                scores_path = args.out or scores_path
                if raw_path.resolve() == scores_path.resolve():
                    parser.error("--out должен отличаться от пути к сырым результатам.")
            else:
                raw_path = args.out or raw_path

            result = run_baseline(args)
            write_json(raw_path, result)
            print(f"Сохранено кейсов: {len(result['results'])}. Файл: {raw_path}")

            if args.pipeline:
                save_scored_report(raw_path, args.eval_dir, scores_path)
            return 0

        if args.scenarios:
            from revision_eval.scenarios.runner import run_scenarios

            source = args.eval_dir / "system_scenarios.json"
            output = args.out or results_dir / "scenarios" / "kt3_system_scenarios.json"
            if output.resolve() == source.resolve():
                parser.error("Выходной файл должен отличаться от файла сценариев.")

            result = run_scenarios(source)
            write_json(output, result)
            print(f"Прошло {result['passed']}/{result['total']}. Отчёт: {output}")
            return 0 if result["passed"] == result["total"] else 1

        stem = args.score.stem.removesuffix("_raw").removesuffix("_scored")
        output = args.out or results_dir / "scores" / f"{stem}_scored.json"
        save_scored_report(args.score, args.eval_dir, output)
        return 0

    except (ImportError, OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"Ошибка запуска: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())