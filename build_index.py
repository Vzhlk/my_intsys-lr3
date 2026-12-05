"""Восстановление матрицы векторов ЛР2 (index/embeddings.npy не хранится в git) и сверка с паспортом ЛР2."""
import json

import numpy as np
import yaml

from lr3.data import doc_text, load_all, sha256_bytes
from lr3.retrieval import Encoder

cfg = yaml.safe_load(open("configs/index.yaml", encoding="utf-8"))
passport = json.load(open("index/passport.json", encoding="utf-8"))
data, _ = load_all()
matrix = Encoder(cfg).encode_docs([doc_text(d) for d in data["corpus.jsonl"]])
np.save("index/embeddings.npy", matrix)
print("матрица совпадает с паспортом ЛР2" if sha256_bytes(matrix.tobytes()) == passport["matrix_sha256"] else
      "хеш матрицы отличается от паспорта ЛР2 (другие версии библиотек или машина) — поиск откажется её читать")
