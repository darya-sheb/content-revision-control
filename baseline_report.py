"""Render a baseline JSON report as Markdown."""

import argparse
import json
from pathlib import Path


RATIOS = (
    ("Совпадение вердикта с gold", "action_accuracy"),
    ("Точное совпадение патча среди кейсов с эталонной правкой", "exact_patch_rate"),
    ("Точное совпадение среди предложенных патчей", "exact_patches_per_proposal"),
    ("Запросы, переданные на ручной разбор", "manual_review_rate"),
    ("Совпадение вердикта и причины среди эталонных эскалаций", "manual_review_reason_match"),
    ("Совпадение поля ошибки среди невалидных входов", "invalid_field_match"),
)


def format_ratio(metric):
    count, total, value = metric["count"], metric["total"], metric["value"]
    if value is None:
        return f"{count}/{total} (не рассчитано)"
    return f"{count}/{total} ({value * 100:.1f}%)".replace(".", ",")


def format_ms(value):
    return f"{value:.3f}".replace(".", ",") + " мс"


def render(report):
    metadata, metrics = report["metadata"], report["metrics"]
    lines = [
        "# Результаты baseline",
        "",
        f"Выборка `{metadata['split']}`, набор `{metadata['dataset']}`, "
        f"кейсов — {metrics['cases']}.",
        "",
        "| Метрика | Результат |",
        "|---|---:|",
    ]
    lines.extend(f"| {label} | {format_ratio(metrics[key])} |" for label, key in RATIOS)
    lines.extend([
        f"| Обработка одного кейса, P50 | {format_ms(metrics['predict_p50_ms'])} |",
        f"| Обработка одного кейса, P95 | {format_ms(metrics['predict_p95_ms'])} |",
        f"| Длительность прогона | {format_ms(metrics['run_duration_ms'])} |",
        f"| Стоимость вызовов API | ${metrics['api_cost_usd']:g} |",
        "",
        "## Распределение вердиктов",
        "",
        "| Вердикт | Gold | Baseline |",
        "|---|---:|---:|",
    ])
    expected = metrics["expected_actions"]
    predicted = metrics["predicted_actions"]
    for action in sorted(expected.keys() | predicted.keys()):
        lines.append(f"| `{action}` | {expected.get(action, 0)} | {predicted.get(action, 0)} |")
    lines.extend([
        "",
        "Точное совпадение патча считается автоматически. "
        "Приемлемость правок по §7.2 оценивается отдельно.",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.report.resolve() == args.out.resolve():
        parser.error("Укажите отдельный файл для Markdown-отчёта.")
    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        markdown = render(report)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown, encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Не удалось собрать отчёт: {error}\n")


if __name__ == "__main__":
    main()
