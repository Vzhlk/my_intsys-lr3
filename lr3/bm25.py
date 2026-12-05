"""BM25 (IDF в варианте Lucene) по полному корпусу: заголовок и аннотация, float64."""
import math
import re
from collections import Counter

import numpy as np

from .retrieval import order_by_score

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """Нижний регистр, последовательности латинских букв и цифр; без стемминга и стоп-слов."""
    return TOKEN.findall(text.lower())


class BM25:
    def __init__(self, doc_ids, texts, k1=1.2, b=0.75):
        self.doc_ids, self.k1, self.b = doc_ids, k1, b
        self.ids_int = np.array([int(d) for d in doc_ids], dtype=np.int64)
        counts = [Counter(tokenize(t)) for t in texts]
        self.lengths = np.array([sum(c.values()) for c in counts], dtype=np.float64)
        self.n_docs = len(texts)
        self.avgdl = float(self.lengths.mean())
        postings = {}
        for i, c in enumerate(counts):
            for t, f in c.items():
                postings.setdefault(t, ([], []))
                postings[t][0].append(i)
                postings[t][1].append(f)
        self.postings = {t: (np.array(i, dtype=np.int64), np.array(f, dtype=np.float64)) for t, (i, f) in postings.items()}
        self.norm = k1 * (1 - b + b * self.lengths / self.avgdl)

    def idf(self, term):
        n = len(self.postings[term][0]) if term in self.postings else 0
        return math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5))

    def scores(self, query):
        """Сумма по различным словам запроса (повтор слова в запросе второй раз не учитывается)."""
        s = np.zeros(self.n_docs, dtype=np.float64)
        for t in sorted(set(tokenize(query))):
            if t not in self.postings:
                continue
            idx, f = self.postings[t]
            s[idx] += self.idf(t) * f * (self.k1 + 1) / (f + self.norm[idx])
        return s

    def top(self, query, n=20):
        """До n документов с положительной оценкой; без совпадений список пуст."""
        s = self.scores(query)
        return [(self.doc_ids[i], float(s[i])) for i in order_by_score(self.ids_int, s, n) if s[i] > 0]

    def explain(self, query, doc_id):
        """Вклад каждого слова запроса в оценку документа (для разбора случаев)."""
        i = self.doc_ids.index(doc_id)
        out = {}
        for t in sorted(set(tokenize(query))):
            if t in self.postings:
                idx, f = self.postings[t]
                pos = np.where(idx == i)[0]
                if len(pos):
                    tf = f[pos[0]]
                    out[t] = {"tf": int(tf), "df": len(idx), "idf": self.idf(t),
                              "score": float(self.idf(t) * tf * (self.k1 + 1) / (tf + self.norm[i]))}
        return out

    def passport(self):
        return {"n_docs": self.n_docs, "vocabulary": len(self.postings), "avgdl_tokens": self.avgdl,
                "k1": self.k1, "b": self.b, "idf": "lucene: ln(1 + (N - n + 0.5)/(n + 0.5))",
                "tokenizer": "re.findall(r'[a-z0-9]+', text.lower())", "doc_text": "title + '\\n' + ' '.join(abstract)"}
