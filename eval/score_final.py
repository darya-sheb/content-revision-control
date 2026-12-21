import csv
import sys
from pathlib import Path

root = Path(sys.argv[1])

accepted = {
    "system": {
        "R-001", "R-018", "R-024", "R-025",
        "E-02", "E-07", "E-08", "E-11",
        "E-12", "E-14", "E-15", "E-34",
    },
    "target_only": {
        "R-001", "R-018", "R-023", "E-02",
        "E-08", "E-14", "E-15", "E-34",
    },
    "rules": {"E-02", "E-14", "E-34"},
}

damaged = {
    "system": {"E-04", "E-19", "E-33"},
    "target_only": {"E-07", "E-11", "E-12", "E-33"},
    "rules": set(),
}

explanation_failed = {
    "system": {
        "R-009", "E-04", "E-06",
        "E-22", "E-29", "E-36",
    },
    "target_only": {
        "R-002", "R-006", "R-009", "R-019",
        "R-023", "E-06", "E-13", "E-22",
        "E-29", "E-30",
    },
    "rules": set(),
}

with (root / "summary.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    mode, case = row["mode"], row["case"]
    shown = row["review_status"] == "verified_preview"

    verdict = "not_shown"
    if shown:
        if case in accepted[mode]:
            verdict = (
                "exact" if row["exact_patch"] == "True"
                else "equivalent"
            )
        elif case in damaged[mode]:
            verdict = "damaged_content"
        else:
            verdict = "not_equivalent"

    row["manual_verdict"] = verdict
    row["explanation_verified"] = ""

    if row["status"] == "ok" and row["outcome"] in (
        "proposed_patch", "no_change"
    ):
        row["explanation_verified"] = str(
            case not in explanation_failed[mode]
        )

with (root / "judged.csv").open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


def report(label, n, d):
    value = f"{100*n/d:.1f}%" if d else "N/A"
    print(f"{label}: {n}/{d} ({value})")


for mode in accepted:
    items = [r for r in rows if r["mode"] == mode]
    patches = [r for r in items if r["expected"] == "proposed_patch"]
    shown = [r for r in items if r["review_status"] == "verified_preview"]
    no_change = [r for r in items if r["expected"] == "no_change"]
    explanations = [r for r in items if r["explanation_verified"]]
    escalations = [
        r for r in items if r["expected"] == "needs_human_decision"
    ]

    print(f"\n{mode}")

    report("Outcome accuracy",
           sum(r["correct_outcome"] == "True" for r in items),
           len(items))

    report("Accepted patches",
           sum(r["manual_verdict"] in ("exact", "equivalent")
               for r in patches), len(patches))

    report("Damaged content",
           sum(r["manual_verdict"] == "damaged_content"
               for r in shown), len(shown))

    report("Correct no_change",
           sum(r["correct_outcome"] == "True"
               and r["explanation_verified"] == "True"
               for r in no_change), len(no_change))

    report("Verified explanations",
           sum(r["explanation_verified"] == "True"
               for r in explanations), len(explanations))

    report("Correct escalation",
           sum(r["correct_outcome"] == "True"
               and r["reason"] == r["expected_reason"]
               for r in escalations), len(escalations))