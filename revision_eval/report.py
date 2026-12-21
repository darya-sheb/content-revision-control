RATIOS = (
    ("Совпадение вердикта с gold", "action_accuracy"),
    ("Совпадение вердикта среди эталонных no_change", "no_change_action_match"),
    ("Точный патч среди кейсов с эталонной правкой", "exact_patch_rate"),
    ("Точный патч среди предложенных правок", "exact_patches_per_proposal"),
    ("Доля запросов на ручной разбор", "manual_review_rate"),
    ("Совпадение вердикта и причины эскалации", "manual_review_reason_match"),
    ("Совпадение поля ошибки среди невалидных входов", "invalid_field_match"),
)


def format_ratio(metric):
    count, total, value = metric["count"], metric["total"], metric["value"]
    if value is None:
        return f"{count}/{total} (не рассчитано)"
    percent = f"{value * 100:.1f}".replace(".", ",")
    return f"{count}/{total} ({percent}%)"


def format_ms(value):
    if value is None:
        return "не рассчитано"
    return f"{value:.3f}".replace(".", ",") + " мс"


def format_cost(value):
    if value is None:
        return "не рассчитано"
    return f"${value:.6f}".rstrip("0").rstrip(".")


def render(report):
    metadata, metrics = report["metadata"], report["metrics"]
    label = "Один вызов LLM" if metadata.get("mode") == "baseline_llm" else "Правила"
    lines = [
        f"# Результаты baseline — {label}",
        "",
        f"Выборка `{metadata['split']}`, набор `{metadata['dataset']}`, кейсов — {metrics['cases']}.",
    ]
    if metadata.get("model"):
        lines.extend(["", f"Модель `{metadata['model']}`."])

    lines.extend(["", "| Метрика | Результат |", "|---|---:|"])
    lines.extend(f"| {name} | {format_ratio(metrics[key])} |" for name, key in RATIOS)
    if metrics["api_calls"]:
        schema = format_ratio(metrics["schema_valid_on_first_call"])
        lines.extend([
            f"| Валидность JSON Schema с первого вызова | {schema} |",
            f"| Вызовы API | {metrics['api_calls']} |",
            f"| Технические сбои | {metrics['technical_failures']} |",
        ])
    lines.extend([
        f"| Обработка кейса, P50 | {format_ms(metrics['predict_p50_ms'])} |",
        f"| Обработка кейса, P95 | {format_ms(metrics['predict_p95_ms'])} |",
        f"| Длительность прогона | {format_ms(metrics['run_duration_ms'])} |",
        f"| Стоимость вызовов API | {format_cost(metrics['api_cost_usd'])} |",
        f"| Стоимость на кейс | {format_cost(metrics['api_cost_usd_per_case'])} |",
    ])
    if metrics["cases_missing_cost"]:
        known = format_cost(metrics["api_cost_usd_known"])
        lines.extend([
            "",
            f"Кейсов без данных о стоимости — {metrics['cases_missing_cost']}. "
            f"Известная по usage часть — {known}.",
        ])

    lines.extend([
        "",
        "## Распределение вердиктов",
        "",
        "| Вердикт | Gold | Baseline |",
        "|---|---:|---:|",
    ])
    expected, predicted = metrics["expected_actions"], metrics["predicted_actions"]
    for action in sorted(expected.keys() | predicted.keys()):
        lines.append(f"| `{action}` | {expected.get(action, 0)} | {predicted.get(action, 0)} |")

    lines.extend([
        "",
        "Приемлемость правок и математическая корректность обоснований по §7.2 "
        "оцениваются отдельно.",
    ])
    return "\n".join(lines) + "\n"