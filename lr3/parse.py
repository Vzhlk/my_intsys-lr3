"""Разбор ответа модели: JSON по схеме + проверки, которые схема не делает (п. 2.4 и приложение)."""
import json

LABELS = ("SUPPORT", "CONTRADICT", "NOINFO")
KEYS = {"label", "doc_id", "sentences"}


def parse_answer(raw, passed, mode):
    """Возвращает (answer | None, status). status == "ok" — ответ принят; иначе он считается неверным.

    passed: {doc_id: [номера переданных предложений]}; mode: llm_only | rag | oracle.
    В режиме llm_only ссылки не требуются: doc_id и sentences не проверяются (но поля должны быть).
    """
    try:
        obj = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None, "invalid_json"
    if not isinstance(obj, dict) or set(obj) != KEYS:
        return None, "invalid_fields"
    label, doc_id, sents = obj["label"], obj["doc_id"], obj["sentences"]
    if label not in LABELS:
        return None, "unknown_label"
    if not (doc_id is None or isinstance(doc_id, str)) or not isinstance(sents, list) \
            or not all(isinstance(s, int) and not isinstance(s, bool) for s in sents):
        return None, "invalid_types"
    if mode == "llm_only":
        return {"label": label, "doc_id": doc_id, "sentences": sents}, "ok"
    if label == "NOINFO":
        if doc_id is not None or sents:
            return None, "noinfo_with_citation"
        return {"label": label, "doc_id": None, "sentences": []}, "ok"
    if doc_id is None or not sents:
        return None, "missing_citation"
    if doc_id not in passed:
        return None, "doc_not_passed"
    if any(s < 0 or s not in passed[doc_id] for s in sents):
        return None, "sentence_not_passed"
    return {"label": label, "doc_id": doc_id, "sentences": sorted(set(sents))}, "ok"
