"""Проверки перед опытами (п. 3.3 методички) и базовые свойства реализации. Сервер модели не нужен."""
import json
import math
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from lr3.bm25 import BM25, tokenize  # noqa: E402
from lr3.data import load_all  # noqa: E402
from lr3.fusion import rrf, rrf_detailed  # noqa: E402
from lr3.metrics import recall_at_k  # noqa: E402
from lr3.parse import parse_answer  # noqa: E402
from lr3.pipeline import Searcher, read_lists  # noqa: E402
from lr3.rerank import reorder  # noqa: E402
from select_variant import choose  # noqa: E402

TOY = ["aldh1 cancer cancer", "Cancer outcome study", "stem cells"]


def test_tokenizer():
    assert tokenize("ALDH1 and IL-6, 3.5%") == ["aldh1", "and", "il", "6", "3", "5"]


def test_bm25_matches_hand_calculation():
    """N = 3, длины 3, 3, 2, средняя 8/3. «cancer» есть в двух документах, в первом — дважды; «aldh1» — в одном."""
    bm = BM25(["1", "2", "3"], TOY)
    idf_cancer = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))  # ln 1.6
    idf_aldh1 = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))   # ln 8/3
    norm = 1.2 * (1 - 0.75 + 0.75 * 3 / (8 / 3))          # 1.3125
    d1 = idf_cancer * 2 * 2.2 / (2 + norm) + idf_aldh1 * 1 * 2.2 / (1 + norm)
    d2 = idf_cancer * 1 * 2.2 / (1 + norm)
    got = bm.top("cancer ALDH1 cancer", 20)  # повтор слова в запросе не учитывается второй раз
    assert [d for d, _ in got] == ["1", "2"]  # документ без совпадений не возвращается
    assert got[0][1] == pytest.approx(d1, rel=1e-12)
    assert got[1][1] == pytest.approx(d2, rel=1e-12)
    assert d1 == pytest.approx(1.5574, abs=1e-4) and d2 == pytest.approx(0.4471, abs=1e-4)


def test_bm25_query_without_matches_is_empty():
    assert BM25(["1", "2", "3"], TOY).top("zebra quantum", 20) == []


def test_bm25_tie_smaller_doc_id_first():
    assert [d for d, _ in BM25(["10", "9"], ["alpha beta", "alpha beta"]).top("alpha")] == ["9", "10"]


def test_rrf_document_in_both_lists_beats_single_first():
    order = rrf([["1", "2"], ["3", "2"]])
    assert order == ["2", "1", "3"]  # 2/62 > 1/61; при равенстве 1 и 3 — меньший doc_id
    det = {x["doc_id"]: x for x in rrf_detailed({"dense": ["1", "2"], "bm25": ["3", "2"]})}
    assert det["2"]["score"] == pytest.approx(2 / 62)
    assert det["1"]["contrib"] == {"dense": pytest.approx(1 / 61), "bm25": 0.0}
    assert det["1"]["source_ranks"] == {"dense": 1, "bm25": None}


def test_rrf_methodology_example_ranks_1_and_4():
    """Документ с рангами 1 и 4 получает 1/61 + 1/64 и обходит документ, первый только у одного метода."""
    det = rrf_detailed({"dense": ["7", "2", "3", "4"], "bm25": ["9", "5", "6", "7"]})
    assert det[0]["doc_id"] == "7" and det[0]["score"] == pytest.approx(1 / 61 + 1 / 64)
    assert next(x for x in det if x["doc_id"] == "9")["score"] == pytest.approx(1 / 61)


def test_reorder_keeps_candidates_and_recall20():
    cands = [str(i) for i in range(1, 21)]
    scores = [((i * 7) % 20) / 3 for i in range(20)]
    out = reorder(cands, scores)
    ids = [x["doc_id"] for x in out]
    assert sorted(ids) == sorted(cands) and ids != cands
    assert recall_at_k(["3", "17", "99"], ids, 20) == recall_at_k(["3", "17", "99"], cands, 20)
    assert [x["score"] for x in out] == sorted(scores, reverse=True)
    assert [x["doc_id"] for x in reorder(["10", "9"], [1.0, 1.0])] == ["9", "10"]


def test_selection_rule():
    m = lambda mrr, rec: {"mrr@3": mrr, "recall@3": rec}  # noqa: E731
    assert choose({"bm25": m(0.7, 0.8), "rrf": m(0.8, 0.7), "rrf_ce": m(0.75, 0.9)}) == "rrf"
    assert choose({"bm25": m(0.8, 0.8), "rrf": m(0.8, 0.9), "rrf_ce": m(0.8, 0.9)}) == "rrf"
    assert choose({"bm25": m(0.8, 0.9), "rrf": m(0.8, 0.9), "rrf_ce": m(0.8, 0.9)}) == "bm25"


def test_parser_rejects_corrupted_doc_id():
    assert parse_answer('{"label": "SUPPORT", "doc_id": "d11", "sentences": [1]}', {"d1": [0, 1]}, "rag")[1] == "doc_not_passed"


@pytest.fixture(scope="module")
def searcher():
    return Searcher()


@pytest.mark.parametrize("split", ["dev", "train20"])
def test_dense_top5_equals_lr2(searcher, split):
    data, _ = load_all()
    claims = {c["id"]: c["claim"] for c in data["claims_dev.jsonl"] + data["claims_train.jsonl"]}
    saved = read_lists(f"index/lr2_retrieval_{split}_top5.jsonl")
    for cid, rec in saved.items():
        got = searcher.dense.top(searcher.encoder.encode_query(claims[cid]), 20)[:5]
        assert [d for d, _ in got] == [x["doc_id"] for x in rec["top"]], cid
        assert [s for _, s in got] == pytest.approx([x["score"] for x in rec["top"]], abs=1e-6)


def test_full_search_on_train_claim(searcher):
    data, _ = load_all()
    r = searcher.search(data["claims_train.jsonl"][0]["claim"])
    assert len(r["dense"]) == 20 and len(r["rrf"]) == 20
    assert sorted(x["doc_id"] for x in r["rrf_ce"]) == sorted(x["doc_id"] for x in r["rrf"])
    assert [x["doc_id"] for x in r["rrf"]] == rrf([[x["doc_id"] for x in r[m]] for m in ("dense", "bm25")])


@pytest.mark.parametrize("path", sorted(Path("search").glob("lists_*.jsonl")))
def test_saved_lists(path):
    for r in read_lists(path).values():
        assert sorted(x["doc_id"] for x in r["rrf_ce"]) == sorted(x["doc_id"] for x in r["rrf"])
        assert all(x["score"] > 0 for x in r["bm25"])
        for x in r["rrf"]:
            assert x["score"] == pytest.approx(sum(x["contrib"].values()))
