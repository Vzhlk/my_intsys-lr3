"""Reciprocal Rank Fusion двух списков по позициям (код из приложения методички) и вклады методов."""


def rrf(lists, depth=20, c=60, top=20):
    scores = {}
    for ranked in lists:
        # каждый список — doc_id по убыванию оценки
        for rank, doc_id in enumerate(ranked[:depth], start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (c + rank)
    return sorted(scores, key=lambda d: (-scores[d], int(d)))[:top]


def rrf_detailed(named_lists, depth=20, c=60, top=20):
    """named_lists: {имя метода: [doc_id]}. Порядок тот же, что у rrf; добавлены ранги и вклады методов."""
    order = rrf(list(named_lists.values()), depth, c, top)
    out = []
    for rank, d in enumerate(order, 1):
        ranks = {m: (lst[:depth].index(d) + 1 if d in lst[:depth] else None) for m, lst in named_lists.items()}
        contrib = {m: (1.0 / (c + r) if r else 0.0) for m, r in ranks.items()}
        out.append({"doc_id": d, "rank": rank, "score": sum(contrib.values()), "source_ranks": ranks, "contrib": contrib})
    return out
