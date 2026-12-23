"""Охват единого алгоритма на зафиксированных eval-кейсах; без LLM и записи в БД."""
from collections import Counter
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from eval.run_full_eval import REAL, SYNTH, fixture, load_document, jl, match_targets


def main():
    fixture()
    for dataset, folder in [("student", REAL), ("synthetic", SYNTH)]:
        cat, scope, source, mapping = load_document(folder)
        originals = {x["fragment_id"]: x for x in jl(ROOT / f"eval/fragments/{dataset}_fragments.jsonl")}
        cases = jl(ROOT / f"eval/inputs/{dataset}_inputs.jsonl")
        counts = Counter()
        report = {}
        print("\nDataset:", dataset, flush=True)
        print("Mapping:", Counter(x["status"] for x in mapping.values()), flush=True)
        print("Pages without verified fragments:", sorted(
            {x["page"] for x in mapping.values() if x["page"] is not None}
            - {x["page"] for x in mapping.values() if x["status"] == "verified"}), flush=True)
        for case in cases:
            target = originals.get(case["input"]["target_fragment_id"])
            if target is None:
                counts["no_target"] += 1
                continue
            ids = match_targets(target, cat, dataset == "synthetic")
            bad = [fid for fid in ids if mapping[fid]["status"] != "verified"]
            status = "unmatched" if not ids else "unverified" if bad else "verified"
            counts[status] += 1
            report[case["id"]] = {"status": status, "target_ids": ids, "unverified": bad}
            if status != "verified":
                print(case["id"], status.upper(), bad, flush=True)
        print("Cases:", dict(counts), flush=True)
        out = ROOT / "results/diagnostics"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"unified-{dataset}.json").write_text(
            json.dumps({"mapping": mapping, "cases": report}, ensure_ascii=False, indent=2),
            encoding="utf-8")


if __name__ == "__main__":
    main()
