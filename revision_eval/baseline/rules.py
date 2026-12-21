import re
from dataclasses import dataclass

from ..validation import apply_patch, make_diff, manual_review, validate_request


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


def predict(request, fragments):
    key, error = validate_request(request, fragments)
    if error:
        return error

    latex = fragments[key]
    remark = request["change_request"]
    matches = [
        rule for rule in RULES
        if re.search(rule.request_pattern, remark, re.IGNORECASE)
        and re.search(rule.fragment_pattern, latex)
        and latex.count(rule.old_text) == 1
    ]
    if len(matches) != 1:
        return manual_review(
            "insufficient_context",
            "Правила не подтверждают одну однозначную локальную правку.",
            "Проверить замечание и формулу вручную.",
        )

    rule = matches[0]
    patch = {
        "operation": "replace",
        "target_fragment_id": key[2],
        "old_text": rule.old_text,
        "new_text": rule.new_text,
    }
    patch["diff"] = make_diff(latex, apply_patch(latex, patch))
    return {
        "action": "proposed_patch",
        "reason_code": "defect_confirmed",
        "explanation": rule.explanation,
        "sources": [key[2]],
        "patch": patch,
        "checks": {"target_exists": True, "old_text_unique": True},
        "rule": rule.name,
    }