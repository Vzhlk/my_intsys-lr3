"""Плотный поиск (индекс ЛР2): кодировщик sentence-transformers и матрица векторов корпуса."""
import numpy as np


class Encoder:
    def __init__(self, cfg):
        from sentence_transformers import SentenceTransformer
        self.cfg = cfg
        self.model = SentenceTransformer(cfg["model"], revision=cfg.get("revision"), device="cpu")
        if cfg.get("max_seq_length"):
            self.model.max_seq_length = cfg["max_seq_length"]

    def encode_docs(self, texts, batch_size=32):
        texts = [self.cfg.get("doc_prefix", "") + t for t in texts]
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=True).astype(np.float32)

    def encode_query(self, text):
        return self.model.encode([self.cfg.get("query_prefix", "") + text], normalize_embeddings=True,
                                 convert_to_numpy=True)[0].astype(np.float32)


def order_by_score(doc_ids_int, scores, n):
    """Индексы первых n документов: по убыванию оценки, при равенстве — меньший doc_id."""
    return np.lexsort((doc_ids_int, -scores))[:n]


class DenseIndex:
    """Векторы нормированы, поэтому косинус = скалярное произведение; перебор по всей матрице."""

    def __init__(self, matrix, doc_ids):
        self.matrix, self.doc_ids = matrix, doc_ids
        self.ids_int = np.array([int(d) for d in doc_ids], dtype=np.int64)

    def top(self, qvec, n):
        scores = self.matrix @ qvec
        return [(self.doc_ids[i], float(scores[i])) for i in order_by_score(self.ids_int, scores, n)]
