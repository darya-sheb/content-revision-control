"""Frozen eval: actual workflow on v1 + separate synthetic PDF; no publication."""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
os.chdir(ROOT)

from fragmentation import segment_document
from patch_preview import build_pdf, digest
from pdf_mapping import build_mapping
from revision_service import load_base, verify_selection, finish_revision
from revision_workflow import run_revision, make_payload, technical_result
from context_retrieval import E5Encoder, collect_context
from fragment_store import load_targets
from load_retrieval_corpus import load_tokenizer, split_fragment, import_corpus
from eval_pgvector import MODELS, SCHEMA, index_model
from revision_eval.baseline.rules import predict
from jsonschema import Draft202012Validator
import psycopg
import tiktoken

REAL = Path("storage/documents/matcompbook_corpus/v1")
SYNTH = Path("results/eval-fixtures/synthetic-positioned-v1")


def jl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def connect():
    if os.environ.get("DATABASE_URL"):
        return psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=10)
    return psycopg.connect(host="127.0.0.1", port=5433, dbname="content_revision",
                           user="crc", password=os.environ["CRC_POSTGRES_PASSWORD"], connect_timeout=10)


def fixture():
    """Same PdfAt format as real corpus, one original synthetic fragment per block."""
    if (SYNTH / "fragment-map.json").exists():
        return
    if SYNTH.exists():
        raise RuntimeError(f"Incomplete fixture: inspect {SYNTH}, then remove this directory and retry.")
    originals = jl("eval/fragments/synthetic_fragments.jsonl")
    originals.sort(key=lambda a: a["order"])
    preamble = (REAL / "document.tex").read_text(encoding="utf-8").split(r"\begin{document}", 1)[0]
    parts = [preamble, "\\begin{document}\n"]
    for k in range(0, len(originals), 6):
        parts.append(f"% Страница {k // 6 + 1} полного PDF.\n\\PdfPage{{%\n")
        for j, item in enumerate(originals[k:k + 6]):
            text = item["latex"].strip()
            parts.append(r"\PdfAt{56.693}{" + str(70 + 90*j) + r"}{\fontsize{8}{10}\selectfont " + text + "}%\n")
        parts.append("}\n")
    parts.append("\\end{document}\n")
    source = "".join(parts)
    scope = ("crc_eval_synthetic_positioned", 1)
    cat = [asdict(x) for x in segment_document(source, document_id=scope[0], document_version=scope[1])]
    if len(cat) != len(originals):
        raise ValueError(f"Synthetic segmentation: {len(cat)} != {len(originals)}")
    for x, old in zip(cat, originals):
        if old["latex"].strip() not in x["latex"]:
            raise ValueError("Synthetic fragments differ from original eval.")
        x["fragment_id"] = old["fragment_id"]
        x["section_id"] = old.get("section_id")
    print("Building synthetic evaluation PDF...", flush=True)
    build_pdf(source, SYNTH, 60)
    mapping = build_mapping(SYNTH / "document.pdf", cat)
    bad = [fid for fid, x in mapping.items() if x["status"] != "verified"]
    print("Synthetic fragments with unverified mapping:", bad, flush=True)
    (SYNTH / "fragments.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in cat), encoding="utf-8")
    save(SYNTH / "fragment-map.json", {
        "document_id": scope[0], "document_version": scope[1],
        "source_sha256": digest(source),
        "pdf_sha256": hashlib.sha256((SYNTH / "document.pdf").read_bytes()).hexdigest(),
        "fragments": mapping,
    })


class PassageEncoder:
    def __init__(self, query_encoder):
        self.e = query_encoder

    def encode(self, texts, *, query):
        e = self.e
        prefix = "query: " if query else "passage: "
        texts = [prefix + t for t in texts]
        inputs = e.tokenizer(texts, max_length=512, truncation=True, padding=True, return_tensors="pt")
        with e.torch.inference_mode():
            h = e.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)
            v = (h * mask).sum(1) / mask.sum(1).clamp_min(1)
            return e.torch.nn.functional.normalize(v, p=2, dim=1).tolist(), 0


def index_synthetic(cat, scope, encoder):
    tokenizer = load_tokenizer(None)
    chunks = [(r["fragment_id"], i, t, n)
              for r in cat for i, (t, n) in enumerate(split_fragment(r, tokenizer))]
    fingerprint = hashlib.sha256(json.dumps([cat, chunks], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    with connect() as conn:
        import_corpus(conn, scope, cat, chunks, fingerprint)
        conn.execute(SCHEMA)
        index_model(conn, scope, [(a, b, c) for a, b, c, _ in chunks],
                    "e5", MODELS["e5"], PassageEncoder(encoder), 16)


def load_document(folder):
    cat = jl(folder / "fragments.jsonl")
    scope = (cat[0]["document_id"], cat[0]["document_version"])
    source = (folder / "document.tex").read_bytes().decode("utf-8")

    load_base(
        source, cat, scope, folder,
        folder / "fragment-map.json", allow_legacy=True
    )

    mapping = build_mapping(
        folder / "document.pdf", cat
    )

    verified = sum(
        x["status"] == "verified"
        for x in mapping.values()
    )

    print(f"{scope}: verified {verified}/{len(cat)}", flush=True)

    return cat, scope, source, mapping


def match_targets(old, cat, synthetic):
    if synthetic:
        return [x["fragment_id"] for x in cat if x["fragment_id"] == old["fragment_id"]]
    latex = old["latex"].strip()
    return [x["fragment_id"] for x in cat if latex in x["latex"] or
            (len(x["latex"].strip()) > 40 and x["latex"].strip() in latex)]


def rule_answer(inp, targets, scope):
    found = []
    for t in targets:
        fid, latex = t["fragment_id"], t["latex"]
        req = dict(inp, document_id=scope[0], document_version=scope[1], target_fragment_id=fid)
        r = predict(req, {(*scope, fid): latex})
        if r["action"] == "proposed_patch":
            p = r["patch"]
            found.append((r, fid, latex.replace(p["old_text"], p["new_text"], 1)))
    if len(found) == 1:
        r, fid, new = found[0]
        return dict(outcome="proposed_patch", reason_code=r["reason_code"], explanation=r["explanation"],
                    sources=[dict(fragment_id=fid, document_version=scope[1])],
                    patch={"blocks":[{"fragment_id":fid,"new_text":new}]}, next_action=None, corpus_queries=[])
    return dict(outcome="needs_human_decision", reason_code="insufficient_context",
                explanation="Правила не подтвердили локальную правку.", sources=[], patch=None,
                next_action="Проверить замечание вручную.", corpus_queries=[])


def first_schema(record):
    steps = record.get("steps", [])
    if not steps or "response" not in steps[0]:
        return None
    s = steps[0]
    try:
        raw = "".join(p["text"] for x in s["response"].get("output", []) if x["type"] == "message"
                      for p in x.get("content", []) if p["type"] == "output_text")
        Draft202012Validator(s["request"]["text"]["format"]["schema"]).validate(json.loads(raw))
        return True
    except Exception:
        return False


from telemetry import traced, generation, report_record, flush

@traced("eval-case")
def run_case(mode, inp, ids, doc, folder, config, encoder, token, key, dest):
    cat, scope, source, mapping = doc
    dest.mkdir(parents=True, exist_ok=False)
    rec = {"steps": [], "technical_status": "ok", "review_status": "not_required", "cost_rub": 0 if mode=="rules" else None}
    def checkpoint():
        save(dest / "result.json", rec)
    start = monotonic()
    deadline = start + 120
    try:
        if not isinstance(inp.get("change_request"), str) or not 1 <= len(inp["change_request"].strip()) <= 1000 or not ids:
            rec["answer"] = {"outcome":"invalid_request","reason_code":"invalid_input","patch":None,"sources":[]}
        else:
            verify_selection(ids, mapping)
            with connect() as conn:
                targets = load_targets(conn, folder / "document.tex", *scope, ids, cat)
                if mode == "rules":
                    rec["answer"] = rule_answer(inp, targets, scope)
                    rec["request"] = make_payload(config, scope, inp["change_request"], targets, [], False, 5000)
                else:
                    context = []
                    if mode == "system":
                        with conn.transaction():
                            context, trunc = collect_context(conn, scope, folder/"document.tex", cat, targets,
                                inp["change_request"], encoder, min(start+5,deadline))
                        rec["e5_query_truncated"] = trunc
                    rec["answer"] = run_revision(config, conn, scope, folder/"document.tex",cat,targets,
                        inp["change_request"], context, encoder,key,deadline,rec,checkpoint,
                        target_only=(mode=="target_only"),tokenizer=token)
                    costs=[(x.get("response",{}).get("usage") or {}).get("cost_rub") for x in rec.get("steps",[])]
                    rec["cost_rub"]=sum(costs) if costs and all(type(x) in (int,float) for x in costs) else None
            finish_revision(rec,source,cat,targets,scope,mapping,folder,dest,deadline)
    except Exception as exc:
        rec["technical_status"]="preparation_error"
        rec["error"]=str(exc)
        rec["answer"]=technical_result("Не удалось обработать запрос.")
    rec["elapsed_seconds"]=round(monotonic()-start,3)
    rec["first_schema_ok"]=first_schema(rec)
    report_record(rec, case=dest.name, mode=mode)
    checkpoint()
    return rec


def exact_patch(gold, rec, ids, cat, synthetic):
    if gold["expected_action"] != "proposed_patch":
        return None
    a = rec.get("answer") or {}
    if rec.get("technical_status") != "ok" or a.get("outcome") != "proposed_patch":
        return False
    p = gold.get("expected_patch")
    if not p:
        return None
    target = [x for x in cat if x["fragment_id"] in ids]
    replacements = {x["fragment_id"]: x["new_text"] for x in a["patch"]["blocks"]}
    before = "".join(x["latex"] for x in target)
    after = "".join(replacements.get(x["fragment_id"], x["latex"]) for x in target)
    if synthetic:
        # Compare the content inside positioned wrappers, not presentation commands.
        def content(t):
            lines=[]
            for line in t.strip().splitlines():
                m=re.match(r"^\\PdfAt\{[^}]+\}\{[^}]+\}\{\\fontsize\{[^}]+\}\{[^}]+\}\\selectfont (.*)\}%?$",line.strip())
                lines.append(m[1] if m else line)
            return " ".join(lines)
        before,after=content(before),content(after)
    if p["operation"]=="replace":
        if before.count(p["old_text"]) != 1:
            return None
        expected=before.replace(p["old_text"],p["new_text"],1)
    elif p["operation"]=="insert_before":
        expected=p["new_text"]+" "+before
    else:
        expected=before+" "+p["new_text"]
    norm=lambda t:" ".join(t.split())
    return norm(expected)==norm(after)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["real","synthetic","all"],default="all")
    p.add_argument("--split",choices=["validation","holdout","all"], default="all")
    p.add_argument("--modes",nargs="+",choices=["system","target_only","rules"],default=["system","target_only","rules"])
    p.add_argument("--cases",nargs="+")
    p.add_argument("--out",type=Path,default=Path("results/full-eval")/datetime.now().strftime("%Y%m%d-%H%M%S"))
    a=p.parse_args()
    key=os.environ.get("GLASNA_API_KEY")
    if any(m!="rules" for m in a.modes) and not key:
        p.error("Set GLASNA_API_KEY")
    manifest=json.loads(Path("eval/manifest.json").read_text(encoding="utf-8"))
    split={cid:s for s in ["validation","holdout"] for cid in manifest[s]["case_ids"]}
    config=json.loads(Path("prompts/revision_v2.json").read_text(encoding="utf-8"))
    a.out.mkdir(parents=True,exist_ok=True)
    encoder=E5Encoder() if "system" in a.modes else None
    token=tiktoken.get_encoding("cl100k_base") if key else None
    if encoder:
        encoder.encode("Линейная алгебра")
    jobs=[]
    for dataset, label, folder in [("student","real",REAL),("synthetic","synthetic",SYNTH)]:
        if a.dataset not in (label,"all"): continue
        if label=="synthetic":
            fixture()
        doc=load_document(folder)
        if encoder and label=="synthetic":
            index_synthetic(doc[0],doc[1],encoder)
        old={x["fragment_id"]:x for x in jl(f"eval/fragments/{dataset}_fragments.jsonl")}
        gold={x["id"]:x["gold"] for x in jl(f"eval/golden/{dataset}_gold.jsonl")}
        for case in jl(f"eval/inputs/{dataset}_inputs.jsonl"):
            cid=case["id"]
            if a.split!="all" and split[cid]!=a.split or a.cases and cid not in a.cases: continue
            inp=case["input"]
            target=old.get(inp["target_fragment_id"])
            ids=match_targets(target,doc[0],label=="synthetic") if target else []
            if target and not ids:
                raise ValueError(f"{cid}: could not map old target to new catalog")
            jobs.append((cid,label,folder,doc,inp,ids,gold[cid]))
    path=a.out/"summary.csv"
    fields=["case","split","dataset","mode","expected","outcome","expected_reason","reason","status","review_status",
            "first_schema_ok","api_calls","input_tokens","output_tokens","cost_rub","seconds","correct_outcome","exact_patch","manual_verdict"]
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for cid,label,folder,doc,inp,ids,g in jobs:
            for mode in a.modes:
                dest=a.out/mode/cid
                print(f"{cid} {mode} {ids}",flush=True)
                if (dest/"result.json").exists():
                    rec=json.loads((dest/"result.json").read_text(encoding="utf-8"))
                else:
                    rec=run_case(mode,inp,ids,doc,folder,config,encoder,token,key,dest)
                ans=rec.get("answer") or {}
                row=dict(case=cid,split=split[cid],dataset=label,mode=mode,expected=g["expected_action"],
                    outcome=ans.get("outcome"),expected_reason=g.get("expected_reason_code"),reason=ans.get("reason_code"),
                    status=rec.get("technical_status"),review_status=rec.get("review_status"),
                    first_schema_ok=rec.get("first_schema_ok"),api_calls=len(rec.get("steps",[])),
                    input_tokens=rec.get("input_tokens"),output_tokens=rec.get("output_tokens"),
                    cost_rub=rec.get("cost_rub"),seconds=rec.get("elapsed_seconds"),
                    correct_outcome=rec.get("technical_status")=="ok" and ans.get("outcome")==g["expected_action"],
                    exact_patch=exact_patch(g,rec,ids,doc[0],label=="synthetic"),manual_verdict="")
                w.writerow(row); f.flush()
                print(row,flush=True)
    print("Results:",path,flush=True)


if __name__ == "__main__":
    main()
    flush()