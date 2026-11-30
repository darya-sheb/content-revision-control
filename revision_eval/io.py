import hashlib
import json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path, data):
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index_rows(rows, key, path):
    indexed = {}
    for row in rows:
        identifier = key(row)
        if identifier in indexed:
            raise ValueError(f"Повторяющийся ключ {identifier!r} в {path}")
        indexed[identifier] = row
    return indexed


def gold_paths(eval_dir, datasets):
    if (eval_dir / "manifest.json").is_file():
        return {
            name: eval_dir / "golden" / f"{name}_gold.jsonl"
            for name in datasets
        }
    path = eval_dir / "splits" / "validation" / "gold.jsonl"
    return dict.fromkeys(datasets, path)


def load_validation(eval_dir, dataset, student_fragments=None):
    """Load validation inputs and fragments in repository or export layout."""
    datasets = ("student", "synthetic") if dataset == "all" else (dataset,)
    manifest = eval_dir / "manifest.json"
    repository_layout = manifest.is_file()

    if repository_layout:
        case_ids = read_json(manifest)["validation"]["case_ids"]
        files = [manifest]
    else:
        export_path = eval_dir / "splits" / "validation" / "inputs.jsonl"
        exported = read_jsonl(export_path)
        case_ids = [row["id"] for row in exported]
        files = [export_path]

    if len(case_ids) != len(set(case_ids)):
        raise ValueError("В validation есть повторяющиеся ID.")

    requests = {}
    fragments = {}
    for name in datasets:
        if repository_layout:
            input_path = eval_dir / "inputs" / f"{name}_inputs.jsonl"
            rows = read_jsonl(input_path)
            files.append(input_path)
        else:
            input_path = export_path
            prefix = "R-" if name == "student" else "E-"
            rows = [row for row in exported if row["id"].startswith(prefix)]

        for case_id, row in index_rows(rows, lambda row: row["id"], input_path).items():
            if case_id in requests:
                raise ValueError(f"Кейс {case_id} есть в двух наборах.")
            requests[case_id] = (name, row["input"])

        fragment_path = eval_dir / "fragments" / f"{name}_fragments.jsonl"
        if name == "student" and student_fragments is not None:
            fragment_path = student_fragments
        elif not fragment_path.is_file():
            fragment_path = eval_dir / f"{name}_fragments.jsonl"

        indexed = index_rows(
            read_jsonl(fragment_path),
            lambda row: (row["document_id"], row["document_version"], row["fragment_id"]),
            fragment_path,
        )
        fragments[name] = {key: row["latex"] for key, row in indexed.items()}
        files.append(fragment_path)

    selected = [case_id for case_id in case_ids if case_id in requests]
    if not selected or (dataset == "all" and len(selected) != len(case_ids)):
        raise ValueError("Часть кейсов validation отсутствует во входных файлах.")

    return selected, requests, fragments, files