"""Ответы Dense k=3 на dev берутся из ЛР2 (п. 4.2). Перед этим проверяется, что условия не менялись:
модель и параметры генерации, шаблоны промптов, бюджет, первые три документа новой выдачи Dense и сам промпт.

    python scripts/import_lr2_dense.py "../../Лаба 2/intsys-lr2/runs/20261129-174016-exp1_modes-c776d5"
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(sys.argv[1]).resolve()
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from lr3.data import load_all, sha256_bytes  # noqa: E402
from lr3.pipeline import read_lists  # noqa: E402
from lr3.prompts import messages  # noqa: E402
from lr3.tracking import read_results  # noqa: E402

meta = json.load(open(SRC / "metadata.json", encoding="utf-8"))
ep = yaml.safe_load(open("endpoint.yaml", encoding="utf-8"))
cfg = yaml.safe_load(open("configs/exp2.yaml", encoding="utf-8"))
assert meta["model"] == ep["model"] and meta["generation"] == ep["generation"]
assert meta["budget_tokens"] == cfg["budget_tokens"]
for p in Path("prompts").glob("*.txt"):
    assert meta["prompts_sha256"][p.name] == sha256_bytes(p.read_bytes()), p.name
data, _ = load_all()
corpus = {str(d["doc_id"]): d for d in data["corpus.jsonl"]}
lists = read_lists("search/lists_dev.jsonl")
recs = {r["claim_id"]: r for r in read_results(SRC) if r["mode"] == "rag" and r["k"] == 3}
assert set(recs) == set(lists) and len(recs) == 90
out = Path("results")
out.mkdir(exist_ok=True)
with open(out / "dense_dev_from_lr2.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for cid, new in lists.items():
        r = recs[cid]
        assert [d["doc_id"] for d in r["retrieved"]] == [d["doc_id"] for d in new["dense"][:3]], cid
        blocks = [(d["doc_id"], corpus[d["doc_id"]]["title"],
                   [(i, corpus[d["doc_id"]]["abstract"][i]) for i in r["passed"][d["doc_id"]]])
                  for d in r["retrieved"] if d["doc_id"] in r["passed"]]
        assert messages("rag", r["claim"], blocks) == r["prompt"], cid
        f.write(json.dumps({"variant": "dense", "source_run": meta["run_id"], "source_commit": meta["commit"], **r},
                           ensure_ascii=False) + "\n")
print("перенесено 90 ответов Dense k=3 из", meta["run_id"], "— модель, промпты, бюджет и первые три документа совпадают")
