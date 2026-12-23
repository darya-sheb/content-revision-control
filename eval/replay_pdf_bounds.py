"""Check the new page-boundary guard on previously accepted PDF previews."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import pymupdf

from patch_preview import PatchError
from verify_mapping import check_page_bounds


def replay(run, row):
    folder = run / row["mode"] / row["case"]
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    validation = result["block_validation"]
    pages = {x["page"] for x in validation["changed_fragments"]}
    if not pages:
        raise ValueError("No changed pages in validation record")
    pdfs = [folder / "preview" / side / "document.pdf"
            for side in ("before", "after")]
    for side, path in zip(("before", "after"), pdfs):
        if sha256(path.read_bytes()).hexdigest() != validation["pdf_sha256"][side]:
            raise ValueError(f"PDF hash mismatch: {path}")
    with pymupdf.open(pdfs[0]) as a, pymupdf.open(pdfs[1]) as b:
        if len(a) != len(b) or not all(1 <= p <= len(a) for p in pages):
            raise ValueError("Invalid page count or changed page")
        for page in sorted(pages):
            check_page_bounds(a[page - 1], b[page - 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    for run in args.runs:
        with (run / "summary.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["review_status"] != "verified_preview":
                    continue
                started = monotonic()
                status, error = "passed", ""
                try:
                    replay(run, row)
                except PatchError as exc:
                    status, error = "rejected", str(exc)
                except Exception as exc:
                    status, error = "error", str(exc)
                result = {
                    "run": run.name, "case": row["case"], "mode": row["mode"],
                    "split": row["split"], "expected": row["expected"],
                    "bounds_status": status, "error": error,
                    "seconds": round(monotonic() - started, 4),
                }
                rows.append(result)
                print(run.name, row["mode"], row["case"], status, error, flush=True)
    if not rows:
        raise SystemExit("No previously accepted previews")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for run in args.runs:
        for mode in ("system", "target_only", "rules"):
            print(run.name, mode, dict(Counter(
                r["bounds_status"] for r in rows
                if r["run"] == run.name and r["mode"] == mode
            )))
    print("Results:", args.out)
    if any(r["bounds_status"] == "error" for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
