"""SciFact: чтение из архива релиза, метки утверждений, разбиение dev/holdout (код из приложения методички)."""
import hashlib
import json
import tarfile
from pathlib import Path

ARCHIVE = Path("data/raw/data.tar.gz")
URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
ARCHIVE_SHA256 = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
FILES = ("corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl")
LABELS = ("SUPPORT", "CONTRADICT", "NOINFO")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def read_archive(path=ARCHIVE):
    """Байты нужных файлов из архива; служебные файлы macOS «._…» пропускаются."""
    out = {}
    with tarfile.open(path, "r:gz") as tar:
        for m in tar.getmembers():
            name = Path(m.name).name
            if m.isfile() and name in FILES and not name.startswith("._") and Path(m.name).parent.name == "data":
                out[name] = tar.extractfile(m).read()
    missing = set(FILES) - set(out)
    if missing:
        raise RuntimeError(f"в архиве нет файлов: {missing}")
    return out


def parse_jsonl(b):
    return [json.loads(line) for line in b.decode("utf-8").splitlines() if line.strip()]


def load_all(path=ARCHIVE):
    raw = read_archive(path)
    return {name: parse_jsonl(b) for name, b in raw.items()}, raw


def claim_label(claim):
    """Метка утверждения: пустой evidence -> NOINFO; иначе единственная метка обоснований; обе метки -> None (исключить)."""
    labels = {r["label"] for rs in claim["evidence"].values() for r in rs}
    if not claim["evidence"]:
        return "NOINFO"
    return labels.pop() if len(labels) == 1 else None


def split_dev(claims, per_class=30):
    """В каждом классе утверждения упорядочены по SHA-256 строки «scifact:<id>»; первые per_class — dev, остальные — holdout."""
    by_class = {}
    for c in claims:
        by_class.setdefault(claim_label(c), []).append(c["id"])
    dev, holdout = [], []
    for label in LABELS:
        ids = sorted(by_class.get(label, []), key=lambda i: hashlib.sha256(f"scifact:{i}".encode()).hexdigest())
        dev += ids[:per_class]
        holdout += ids[per_class:]
    return dev, holdout


def doc_text(doc):
    """Текст документа для кодировщика: заголовок, перевод строки, предложения аннотации через пробел."""
    return doc["title"] + "\n" + " ".join(doc["abstract"])


def gold(claim):
    """Эталон для модуля оценки: метка, релевантные документы и наборы предложений-обоснований."""
    rel = {}
    for doc_id, rs in claim["evidence"].items():
        rel[str(doc_id)] = [sorted(r["sentences"]) for r in rs]
    return {"label": claim_label(claim), "rationales": rel, "cited_doc_ids": [str(x) for x in claim.get("cited_doc_ids", [])]}
