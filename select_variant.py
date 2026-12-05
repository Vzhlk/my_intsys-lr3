"""Правило выбора (п. 2.4 методички) по метрикам поиска на dev -> selection.json (до запуска на holdout).

Из BM25, RRF и RRF + CE выбирается вариант с наибольшим MRR@3; при равенстве — с наибольшим Recall@3,
затем более простой (BM25 проще RRF, RRF проще RRF + CE).
"""
import json
from pathlib import Path

from lr3.data import sha256_bytes
from lr3.evaluate import gold_map, search_metrics
from lr3.pipeline import config_hash, read_lists
from lr3.tracking import now_iso, require_clean_tree

SIMPLICITY = ("bm25", "rrf", "rrf_ce")  # от простого к сложному


def choose(metrics):
    return min(SIMPLICITY, key=lambda v: (-round(metrics[v]["mrr@3"], 12), -round(metrics[v]["recall@3"], 12),
                                          SIMPLICITY.index(v)))


def main():
    out = Path("selection.json")
    if out.exists():
        raise SystemExit("selection.json уже есть: выбор делается один раз")
    commit = require_clean_tree()
    golds = gold_map()
    lists = read_lists("search/lists_dev.jsonl")
    metrics = {v: search_metrics(lists, golds, v) for v in ("dense", *SIMPLICITY)}
    sel = {"chosen": choose(metrics),
           "rule": "max MRR@3 on dev among bm25, rrf, rrf_ce; tie: max Recall@3, then the simpler variant",
           "dev_metrics": metrics, "commit": commit, "config_sha256": config_hash(),
           "dev_lists_sha256": sha256_bytes(Path("search/lists_dev.jsonl").read_bytes()),
           "saved_at": now_iso()}
    out.write_text(json.dumps(sel, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(sel, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
