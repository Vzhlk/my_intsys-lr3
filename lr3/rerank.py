"""Переранжирование cross-encoder: утверждение — первый текст пары, заголовок и аннотация — второй."""


class CrossEncoder:
    def __init__(self, cfg):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.max_length = cfg["max_length"]
        self.tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
        self.model = AutoModelForSequenceClassification.from_pretrained(cfg["model"], revision=cfg["revision"]).eval()

    def score(self, claim, texts):
        if not texts:
            return []
        with self.torch.inference_mode():
            batch = self.tok([claim] * len(texts), texts, truncation="only_second", max_length=self.max_length,
                             padding=True, return_tensors="pt")
            return self.model(**batch).logits.squeeze(-1).tolist()

    def n_truncated(self, claim, texts):
        return sum(len(self.tok(claim, t)["input_ids"]) > self.max_length for t in texts)


def reorder(candidates, scores):
    """Те же кандидаты в порядке убывания оценки cross-encoder; при равенстве — меньший doc_id.

    candidates: [doc_id] в порядке RRF. Новых документов не появляется.
    """
    rrf_rank = {d: r for r, d in enumerate(candidates, 1)}
    by = dict(zip(candidates, scores))
    order = sorted(candidates, key=lambda d: (-by[d], int(d)))
    return [{"doc_id": d, "rank": r, "score": float(by[d]), "rrf_rank": rrf_rank[d]} for r, d in enumerate(order, 1)]
