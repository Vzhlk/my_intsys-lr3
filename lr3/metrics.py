"""Метрики поиска (Hit@k, Recall@k, RR@k), «обоснование передано», верная ссылка, Accuracy, попарные переходы."""
from collections import Counter

LABELS = ("SUPPORT", "CONTRADICT", "NOINFO")


def hit_at_k(rel, ranked, k):
    return int(bool(set(rel) & set(ranked[:k])))


def recall_at_k(rel, ranked, k):
    return len(set(rel) & set(ranked[:k])) / len(set(rel))


def rr_at_k(rel, ranked, k):
    for r, d in enumerate(ranked[:k], 1):
        if d in rel:
            return 1.0 / r
    return 0.0


def rationale_passed(rationales, passed):
    """Обоснование передано, если хотя бы один эталонный набор предложений документа целиком вошёл в переданные номера.

    rationales: {doc_id: [[s1, s2], ...]}; passed: {doc_id: [номера переданных предложений]}.
    """
    for doc_id, sets in rationales.items():
        got = set(passed.get(doc_id, []))
        if any(set(s) <= got for s in sets):
            return True
    return False


def citation_correct(gold_label, rationales, answer):
    """Ссылка верна: метка совпала с эталоном и названные предложения того же документа включают хотя бы один эталонный набор."""
    if answer is None or gold_label not in ("SUPPORT", "CONTRADICT") or answer["label"] != gold_label:
        return False
    sets = rationales.get(str(answer["doc_id"]), [])
    cited = set(answer["sentences"])
    return any(set(s) <= cited for s in sets)


def accuracy(gold_labels, pred_labels):
    """Неразобранный ответ (pred = None) — неверный, из знаменателя не исключается."""
    return sum(g == p for g, p in zip(gold_labels, pred_labels)) / len(gold_labels)


def recall_by_class(gold_labels, pred_labels):
    out = {}
    for c in LABELS:
        idx = [i for i, g in enumerate(gold_labels) if g == c]
        if idx:
            out[c] = sum(pred_labels[i] == c for i in idx) / len(idx)
    return out


def transitions(gold_labels, pred_a, pred_b):
    """Попарно A -> B на одних и тех же записях: исправлено, испорчено, оба верно, оба неверно."""
    c = Counter()
    for g, a, b in zip(gold_labels, pred_a, pred_b):
        ca, cb = a == g, b == g
        c["fixed" if (not ca and cb) else "broken" if (ca and not cb) else "both_ok" if ca else "both_wrong"] += 1
    n = len(gold_labels)
    return {**{k: c[k] for k in ("fixed", "broken", "both_ok", "both_wrong")}, "n": n,
            "delta": (c["fixed"] - c["broken"]) / n}
