"""Четыре варианта поиска для одного утверждения. Эталон сюда не передаётся."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import yaml

from .bm25 import BM25
from .data import doc_text, load_all, sha256_bytes
from .fusion import rrf_detailed
from .rerank import CrossEncoder, reorder
from .retrieval import DenseIndex, Encoder

VARIANTS = ("dense", "bm25", "rrf", "rrf_ce")
CONFIGS = ("configs/retrieval.yaml", "configs/index.yaml")


def config_hash():
    h = hashlib.sha256()
    for p in CONFIGS:
        h.update(Path(p).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def ranked(pairs):
    return [{"doc_id": d, "rank": r, "score": s} for r, (d, s) in enumerate(pairs, 1)]


class Searcher:
    def __init__(self):
        self.cfg = yaml.safe_load(open("configs/retrieval.yaml", encoding="utf-8"))
        icfg = yaml.safe_load(open("configs/index.yaml", encoding="utf-8"))
        data, _ = load_all()
        self.corpus = {str(d["doc_id"]): d for d in data["corpus.jsonl"]}
        passport = json.load(open("index/passport.json", encoding="utf-8"))
        matrix = np.load("index/embeddings.npy")
        doc_ids = json.load(open("index/doc_ids.json"))
        assert sha256_bytes(matrix.tobytes()) == passport["matrix_sha256"], "матрица не совпадает с паспортом индекса ЛР2"
        assert doc_ids == [str(d["doc_id"]) for d in data["corpus.jsonl"]]
        self.dense = DenseIndex(matrix, doc_ids)
        self.encoder = Encoder(icfg)
        t0 = time.perf_counter()
        self.bm25 = BM25(doc_ids, [doc_text(self.corpus[d]) for d in doc_ids], **self.cfg["bm25"])
        self.bm25_build_s = time.perf_counter() - t0
        self.reranker = CrossEncoder(self.cfg["reranker"])

    def search(self, claim):
        """Все четыре списка с оценками и рангами и время каждого этапа (реальный поиск, не чтение выдачи)."""
        depth, rr = self.cfg["depth"], self.cfg["rrf"]
        t0 = time.perf_counter()
        dense = self.dense.top(self.encoder.encode_query(claim), depth)
        t1 = time.perf_counter()
        bm = self.bm25.top(claim, depth)
        t2 = time.perf_counter()
        fused = rrf_detailed({"dense": [d for d, _ in dense], "bm25": [d for d, _ in bm]}, **rr)
        t3 = time.perf_counter()
        cands = [x["doc_id"] for x in fused]
        ce = reorder(cands, self.reranker.score(claim, [doc_text(self.corpus[d]) for d in cands]))
        t4 = time.perf_counter()
        return {"dense": ranked(dense), "bm25": ranked(bm), "rrf": fused, "rrf_ce": ce,
                "time_s": {"dense": t1 - t0, "bm25": t2 - t1, "rrf": t3 - t2, "ce": t4 - t3}}


def read_lists(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["claim_id"]] = r
    return out
