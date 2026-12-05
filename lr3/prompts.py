"""Промпты, сборка контекста в бюджете токенов и схема ответа.

Эталон сюда не передаётся: в RAG контекст строится только из выдачи поиска; oracle — диагностический режим,
он получает одно эталонное обоснование (п. 2.5 методички) и системой не является.
"""
import json
from pathlib import Path

import httpx

PROMPTS = Path("prompts")
SYSTEM = "You are a careful scientific fact-checking assistant."

SCHEMA = {
    "type": "json_schema",
    "json_schema": {"name": "verdict", "strict": True,
                    "schema": {"type": "object", "additionalProperties": False,
                               "required": ["label", "doc_id", "sentences"],
                               "properties": {
                                   "label": {"enum": ["SUPPORT", "CONTRADICT", "NOINFO"]},
                                   "doc_id": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                                   "sentences": {"type": "array", "items": {"type": "integer"}}}}},
}


def template(mode):
    return (PROMPTS / ("llm_only.txt" if mode == "llm_only" else "rag.txt")).read_text(encoding="utf-8")


def render_docs(blocks):
    """blocks: [(doc_id, title, [(номер, предложение), ...])] — предложения с исходными номерами."""
    out = []
    for doc_id, title, sents in blocks:
        out.append(f"Document {doc_id}: {title}\n" + "\n".join(f"[{i}] {s}" for i, s in sents))
    return "\n\n".join(out)


def messages(mode, claim, blocks=()):
    t = template(mode).replace("{claim}", claim)
    if mode != "llm_only":
        t = t.replace("{documents}", render_docs(blocks))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": t.rstrip("\n")}]


class ServerTokenizer:
    """Токены считаются токенизатором и шаблоном диалога самого сервера llama.cpp (/apply-template, /tokenize)."""

    def __init__(self, base_url):
        self.base = base_url.rstrip("/").removesuffix("/v1")
        self.http = httpx.Client(timeout=120)

    def count(self, msgs):
        p = self.http.post(f"{self.base}/apply-template", json={"messages": msgs})
        p.raise_for_status()
        r = self.http.post(f"{self.base}/tokenize", json={"content": p.json()["prompt"], "add_special": False})
        r.raise_for_status()
        return len(r.json()["tokens"])


def build_context(mode, claim, docs, count, budget):
    """Документы по рангу, целыми предложениями с исходными номерами, пока промпт (после шаблона) <= budget.

    docs: [(doc_id, title, [предложения])]. Если очередной документ целиком не помещается, добавляются
    те его предложения, что входят, и сборка останавливается.
    Возвращает (blocks, passed {doc_id: [номера]}, n_tokens, truncated_doc_rank | None).
    """
    blocks = []
    for rank, (doc_id, title, sents) in enumerate(docs, 1):
        full = blocks + [(doc_id, title, list(enumerate(sents)))]
        n = count(messages(mode, claim, full))
        if n <= budget:
            blocks = full
            continue
        part = []
        for i, s in enumerate(sents):
            trial = blocks + [(doc_id, title, part + [(i, s)])]
            if count(messages(mode, claim, trial)) > budget:
                break
            part.append((i, s))
        if part:
            blocks = blocks + [(doc_id, title, part)]
        passed = {d: [i for i, _ in ss] for d, _, ss in blocks}
        return blocks, passed, count(messages(mode, claim, blocks)), rank
    passed = {d: [i for i, _ in ss] for d, _, ss in blocks}
    return blocks, passed, count(messages(mode, claim, blocks)), None


def schema_json():
    return json.dumps(SCHEMA, indent=2)
