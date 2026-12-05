"""Выдача всех четырёх вариантов поиска для набора утверждений.

    python search.py --split train20 --debug     # отладка на claims_train -> runs_debug/search/
    python search.py --split dev                 # только из чистого дерева
    python search.py --split holdout             # только после закоммиченного selection.json

Результат: lists_<split>.jsonl (списки с оценками, рангами, вкладами RRF и временем этапов)
и meta_<split>.json (паспорта индексов, коммит, хеш конфигурации).
"""
import argparse
import json
import time
from pathlib import Path

from lr3.data import doc_text, load_all, sha256_bytes
from lr3.pipeline import Searcher, config_hash, read_lists
from lr3.tracking import _git, git_commit, git_dirty, library_versions, now_iso, require_clean_tree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train20", "dev", "holdout"])
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    out = Path("runs_debug/search" if args.debug else "search")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"lists_{args.split}.jsonl"
    if path.exists() and not args.debug:
        raise SystemExit(f"{path} уже есть: итоговая выдача строится один раз")
    commit = git_commit() if args.debug else require_clean_tree()
    selection = None
    if args.split == "holdout":
        _git("ls-files", "--error-unmatch", "selection.json")  # выбор должен быть закоммичен до holdout
        selection = json.load(open("selection.json", encoding="utf-8"))
        assert selection["config_sha256"] == config_hash(), "конфигурация изменилась после выбора"

    data, _ = load_all()
    claims = {c["id"]: c["claim"] for c in data["claims_dev.jsonl"] + data["claims_train.jsonl"]}
    if args.split == "train20":
        ids = [c["id"] for c in data["claims_train.jsonl"][:20]]
    else:
        ids = json.load(open("data/split.json"))[args.split]
    started = now_iso()
    s = Searcher()
    for c in data["claims_train.jsonl"][:3]:  # прогрев: в статистику времени не входит
        s.search(c["claim"])
    t0 = time.perf_counter()
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for cid in ids:
            rec = {"claim_id": cid, "claim": claims[cid], **s.search(claims[cid])}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    wall = time.perf_counter() - t0
    lists = read_lists(path)
    pairs = sum(len(r["rrf"]) for r in lists.values())
    n_trunc = sum(s.reranker.n_truncated(r["claim"], [doc_text(s.corpus[x["doc_id"]]) for x in r["rrf"]])
                  for r in lists.values())
    import torch
    meta = {"split": args.split, "n_claims": len(ids), "started": started, "finished": now_iso(), "commit": commit,
            "dirty": git_dirty() if args.debug else "", "config_sha256": config_hash(), "config": s.cfg,
            "selection": selection["chosen"] if selection else None,
            "split_sha256": sha256_bytes(Path("data/split.json").read_bytes()),
            "dense_passport": json.load(open("index/passport.json", encoding="utf-8")),
            "bm25_passport": {**s.bm25.passport(), "build_time_s": s.bm25_build_s},
            "reranker_pairs": pairs, "reranker_pairs_truncated": n_trunc, "search_wall_time_s": wall,
            "torch_threads": torch.get_num_threads(), "versions": library_versions(),
            "lists_sha256": sha256_bytes(path.read_bytes())}
    (out / f"meta_{args.split}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                 encoding="utf-8", newline="\n")
    print(f"{args.split}: {len(ids)} утверждений за {wall:.1f} с, пар cross-encoder {pairs}, обрезано {n_trunc}")


if __name__ == "__main__":
    main()
