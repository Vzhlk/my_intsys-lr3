"""Модуль оценки: единственное место, где читается эталон (метки и обоснования)."""
import json
from statistics import mean, median

from .data import gold, load_all
from .metrics import LABELS, accuracy, citation_correct, hit_at_k, rationale_passed, recall_at_k, recall_by_class, rr_at_k
from .pipeline import VARIANTS

POS = ("SUPPORT", "CONTRADICT")


def gold_map():
    data, _ = load_all()
    return {c["id"]: gold(c) for c in data["claims_dev.jsonl"] + data["claims_train.jsonl"]}


def ids_of(rec, variant, n=20):
    return [d["doc_id"] for d in rec[variant][:n]]


def q_plus(lists, golds):
    return [c for c in lists if golds[c]["label"] in POS]


def search_metrics(lists, golds, variant, ids=None):
    """Hit@3, Recall@3, MRR@3, Recall@20 (и Hit@20) по утверждениям с документами-свидетельствами."""
    ids = q_plus(lists, golds) if ids is None else ids
    rel = {c: list(golds[c]["rationales"]) for c in ids}
    got = {c: ids_of(lists[c], variant) for c in ids}
    return {"n_q_plus": len(ids),
            "hit@3": mean(hit_at_k(rel[c], got[c], 3) for c in ids),
            "recall@3": mean(recall_at_k(rel[c], got[c], 3) for c in ids),
            "mrr@3": mean(rr_at_k(rel[c], got[c], 3) for c in ids),
            "hit@20": mean(hit_at_k(rel[c], got[c], 20) for c in ids),
            "recall@20": mean(recall_at_k(rel[c], got[c], 20) for c in ids)}


def all_search_metrics(lists, golds):
    out = {}
    for v in VARIANTS:
        out[v] = search_metrics(lists, golds, v)
        out[v]["by_class"] = {lab: search_metrics(lists, golds, v, [c for c in lists if golds[c]["label"] == lab])
                              for lab in POS}
    return out


def complementarity(lists, golds, depth):
    """У скольких утверждений Q+ документ-свидетельство нашли оба метода, только Dense, только BM25, ни один;
    для каждой группы — у скольких RRF сохранил находку в первой тройке."""
    groups = {g: [] for g in ("both", "only_dense", "only_bm25", "neither")}
    for c in q_plus(lists, golds):
        rel = list(golds[c]["rationales"])
        d = hit_at_k(rel, ids_of(lists[c], "dense"), depth)
        b = hit_at_k(rel, ids_of(lists[c], "bm25"), depth)
        groups["both" if d and b else "only_dense" if d else "only_bm25" if b else "neither"].append(c)
    return {g: {"n": len(ids),
                "rrf_hit_top3": sum(hit_at_k(list(golds[c]["rationales"]), ids_of(lists[c], "rrf"), 3) for c in ids),
                "claim_ids": ids} for g, ids in groups.items()}


def answer_metrics(recs, golds):
    """recs — записи одного варианта. Знаменатель — все записи (неразобранные и ошибки — неверные)."""
    g = [golds[r["claim_id"]]["label"] for r in recs]
    p = [r["answer"]["label"] if r.get("answer") else None for r in recs]
    pos = [r for r in recs if golds[r["claim_id"]]["label"] in POS]
    out = {"n": len(recs), "n_correct": sum(a == b for a, b in zip(g, p)), "accuracy": accuracy(g, p),
           "recall_by_class": recall_by_class(g, p),
           "n_by_class": {c: g.count(c) for c in LABELS},
           "pred_counts": {str(c): p.count(c) for c in (*LABELS, None)},
           "parse_status": {s: sum(r["parse_status"] == s for r in recs) for s in sorted({r["parse_status"] for r in recs})},
           "n_unparsed": sum(r["parse_status"] != "ok" for r in recs)}
    if pos:
        cit = [citation_correct(golds[r["claim_id"]]["label"], golds[r["claim_id"]]["rationales"], r.get("answer"))
               for r in pos]
        passed = [rationale_passed(golds[r["claim_id"]]["rationales"], r["passed"]) for r in pos]
        out.update(n_pos=len(pos), n_citation_correct=sum(cit), citation_correct=mean(cit),
                   n_rationale_passed=sum(passed), rationale_passed=mean(passed))
    gen = [r["gen_time_s"] for r in recs if r.get("gen_time_s") is not None]
    if gen:
        out["gen_time_s"] = {"median": median(gen), "min": min(gen), "max": max(gen), "sum": sum(gen)}
    toks = [r["usage"]["prompt_tokens"] for r in recs if r.get("usage")]
    if toks:
        out["prompt_tokens"] = {"median": median(toks), "max": max(toks)}
    out["server_prompt_mismatch"] = sum(1 for r in recs
                                        if r.get("usage") and r["usage"]["prompt_tokens"] != r["prompt_tokens_counted"])
    return out


def run_metrics(results, golds=None):
    golds = golds or gold_map()
    groups = {}
    for r in results:
        groups.setdefault(r["variant"], []).append(r)
    return {name: answer_metrics(recs, golds) for name, recs in groups.items()}


def dumps(m):
    return json.dumps(m, ensure_ascii=False, indent=2)
