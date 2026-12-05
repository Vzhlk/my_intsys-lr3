"""Проверка архива SciFact, метки, разбиение dev/holdout -> data/manifest.json и data/split.json.

    curl -L -o data/raw/data.tar.gz https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz
    python prepare_data.py
"""
import json
from collections import Counter
from pathlib import Path

from lr3.data import ARCHIVE, ARCHIVE_SHA256, LABELS, URL, claim_label, load_all, sha256_bytes, split_dev


def main():
    arch = ARCHIVE.read_bytes()
    sha = sha256_bytes(arch)
    if sha != ARCHIVE_SHA256:
        raise SystemExit(f"SHA-256 архива {sha} не совпадает с методичкой {ARCHIVE_SHA256}")
    data, raw = load_all()
    dev_claims = data["claims_dev.jsonl"]
    excluded = [{"id": c["id"], "reason": "обе метки SUPPORT и CONTRADICT"} for c in dev_claims if claim_label(c) is None]
    usable = [c for c in dev_claims if claim_label(c) is not None]
    dev, holdout = split_dev(usable)
    label = {c["id"]: claim_label(c) for c in usable}
    split = {"rule": "в каждом классе сортировка по sha256('scifact:<id>'), первые 30 — dev, остальные — holdout",
             "dev": dev, "holdout": holdout}
    Path("data/split.json").write_text(json.dumps(split, indent=1), encoding="utf-8", newline="\n")
    manifest = {
        "source": {"url": URL, "archive_sha256": sha, "archive_bytes": len(arch),
                   "files_sha256": {k: sha256_bytes(v) for k, v in sorted(raw.items())}},
        "counts": {
            "corpus_docs": len(data["corpus.jsonl"]),
            "claims_dev": len(dev_claims),
            "claims_dev_by_label": dict(Counter(claim_label(c) for c in dev_claims)),
            "claims_train": len(data["claims_train.jsonl"]),
            "excluded": excluded,
            "dev": len(dev), "dev_by_label": dict(Counter(label[i] for i in dev)),
            "holdout": len(holdout), "holdout_by_label": dict(Counter(label[i] for i in holdout)),
        },
        "split_file": "data/split.json",
        "split_sha256": sha256_bytes(Path("data/split.json").read_bytes()),
        "labels": list(LABELS),
        "note": "holdout в ЛР2 не используется (итоговая проверка — в ЛР3); claims_train.jsonl — только для отладки форматов и прогрева",
    }
    Path("data/manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
