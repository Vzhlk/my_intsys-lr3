"""Генерация: модель и промпт ЛР2, меняется только то, какие три документа получает сборщик контекста.

    python scripts/run_gen.py --config configs/debug.yaml --debug --limit 5   # отладка на claims_train -> runs_debug/
    python scripts/run_gen.py --config configs/exp2.yaml                      # итоговая серия (только из чистого дерева)
    python scripts/run_gen.py --config configs/exp2.yaml --resume runs/<run_id>

Каждая запись дописывается в results.jsonl сразу. Ошибка вызова или неразобранный ответ — неуспешная запись,
а не выбывшая: в знаменателе она остаётся.
"""
import argparse
import json
import os
import secrets
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402
from openai import OpenAI  # noqa: E402

from lr3.data import load_all, sha256_bytes  # noqa: E402
from lr3.evaluate import dumps, run_metrics  # noqa: E402
from lr3.parse import parse_answer  # noqa: E402
from lr3.pipeline import config_hash, read_lists  # noqa: E402
from lr3.prompts import SCHEMA, ServerTokenizer, build_context, messages  # noqa: E402
from lr3.tracking import RunDir, git_commit, git_dirty, library_versions, now_iso, read_results, require_clean_tree, setup_mlflow  # noqa: E402


def call_model(client, model, msgs, gen):
    t0 = time.perf_counter()
    try:
        resp = client.chat.completions.create(model=model, messages=msgs, temperature=gen["temperature"],
                                              max_tokens=gen["max_tokens"], response_format=SCHEMA)
        dt = time.perf_counter() - t0
        ch = resp.choices[0]
        return {"raw": ch.message.content, "finish_reason": ch.finish_reason, "gen_time_s": dt,
                "usage": {"prompt_tokens": resp.usage.prompt_tokens, "completion_tokens": resp.usage.completion_tokens},
                "call_status": "ok"}
    except Exception as exc:  # noqa: BLE001 — ошибка вызова фиксируется как неуспех
        return {"raw": None, "finish_reason": None, "gen_time_s": time.perf_counter() - t0, "usage": None,
                "call_status": "error", "error": f"{type(exc).__name__}: {exc}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--resume")
    ap.add_argument("--limit", type=int, help="только первые N утверждений (отладка)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    ep = yaml.safe_load(open("endpoint.yaml", encoding="utf-8"))
    commit = git_commit() if args.debug else require_clean_tree()
    data, _ = load_all()
    claims = {c["id"]: c["claim"] for c in data["claims_dev.jsonl"] + data["claims_train.jsonl"]}
    corpus = {str(d["doc_id"]): d for d in data["corpus.jsonl"]}
    lists = read_lists(cfg["lists_file"])
    k = yaml.safe_load(open("configs/retrieval.yaml", encoding="utf-8"))["generation_k"]
    variants = list(cfg["variants"])
    if "@selected" in variants:
        selection = json.load(open("selection.json", encoding="utf-8"))
        assert selection["config_sha256"] == config_hash(), "конфигурация изменилась после выбора"
        variants = list(dict.fromkeys(selection["chosen"] if v == "@selected" else v for v in variants))
    ids = list(lists)
    if cfg["split"] != "train20":
        assert ids == json.load(open("data/split.json"))[cfg["split"]], "списки не совпадают с разбиением"
    if args.limit:
        ids = ids[:args.limit]
    jobs = [(v, c) for c in ids for v in variants]  # варианты чередуются: дрейф скорости машины делится поровну

    root = "runs_debug" if args.debug else "runs"
    if args.resume:
        rd = RunDir.__new__(RunDir)
        rd.path = Path(args.resume)
        rd.metadata = json.load(open(rd.path / "metadata.json", encoding="utf-8"))
        done = {(r["variant"], r["claim_id"]) for r in read_results(rd.path)}
        rd.update_metadata(status="running", resumed=rd.metadata.get("resumed", []) + [{"at": now_iso(), "commit": commit, "already_done": len(done)}])
    else:
        run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{cfg['series']}-{secrets.token_hex(3)}"
        rd = RunDir(root, run_id)
        rd.write_config({"experiment": cfg, "endpoint": ep})
        done = set()
        rd.update_metadata(run_id=run_id, series=cfg["series"], status="running", started=now_iso(), commit=commit,
                           dirty=git_dirty() if args.debug else "", debug=args.debug, versions=library_versions(),
                           planned=len(jobs), endpoint=ep["base_url"], model=ep["model"], generation=ep["generation"],
                           budget_tokens=cfg["budget_tokens"], variants=variants, k=k, config_sha256=config_hash(),
                           split_sha256=sha256_bytes(Path("data/split.json").read_bytes()),
                           lists_file=cfg["lists_file"],
                           lists_sha256=sha256_bytes(Path(cfg["lists_file"]).read_bytes()),
                           prompts_sha256={p.name: sha256_bytes(p.read_bytes()) for p in sorted(Path("prompts").glob("*.txt"))})

    client = OpenAI(base_url=ep["base_url"], api_key="none", timeout=1800, max_retries=0)
    tok = ServerTokenizer(ep["base_url"])
    gen = {"temperature": ep["generation"]["temperature"], "max_tokens": cfg["max_tokens"]}
    t_series = time.perf_counter()
    n_new = 0
    todo = [j for j in jobs if j not in done]
    for variant, cid in todo:
        claim = claims[cid]
        top = lists[cid][variant][:k]
        docs = [(d["doc_id"], corpus[d["doc_id"]]["title"], corpus[d["doc_id"]]["abstract"]) for d in top]
        blocks, passed, _, trunc = build_context("rag", claim, docs, tok.count, cfg["budget_tokens"])
        msgs = messages("rag", claim, blocks)
        rec = {"variant": variant, "mode": "rag", "k": k, "claim_id": cid, "claim": claim,
               "retrieved": [{"doc_id": d["doc_id"], "rank": d["rank"], "score": d["score"]} for d in top],
               "passed": passed, "truncated_doc_rank": trunc, "prompt": msgs, "prompt_tokens_counted": tok.count(msgs)}
        rec.update(call_model(client, ep["model"], msgs, gen))
        answer, status = parse_answer(rec["raw"], rec["passed"], "rag") if rec["call_status"] == "ok" else (None, "call_error")
        rec["answer"], rec["parse_status"] = answer, status
        rd.append_result(rec)
        n_new += 1
        print(f"[{n_new}/{len(todo)}] {variant} claim={cid} tok={rec['prompt_tokens_counted']}/{(rec['usage'] or {}).get('prompt_tokens')} "
              f"t={rec['gen_time_s']:.1f}s {status} {answer['label'] if answer else '-'}", flush=True)

    results = read_results(rd.path)
    metrics = run_metrics(results)
    metrics["_series"] = {"planned": len(jobs), "recorded": len(results), "wall_time_s_this_session": time.perf_counter() - t_series}
    rd.write_metrics(metrics)
    rd.update_metadata(status="completed" if len(results) == len(jobs) else "incomplete", finished=now_iso())

    mlflow = setup_mlflow("lr3_debug" if args.debug else "lr3")
    with mlflow.start_run(run_name=rd.path.name):
        mlflow.set_tags({"series": cfg["series"], "commit": commit, "debug": str(args.debug), "run_dir": str(rd.path)})
        mlflow.log_params({"model": ep["model"], "budget_tokens": cfg["budget_tokens"], "variants": ",".join(variants), "max_tokens": cfg["max_tokens"],
                           "temperature": ep["generation"]["temperature"], "planned": len(jobs)})
        for g, m in metrics.items():
            if g.startswith("_"):
                continue
            for key in ("accuracy", "citation_correct", "rationale_passed"):
                if key in m:
                    mlflow.log_metric(f"{g}.{key}", m[key])
        mlflow.log_artifacts(str(rd.path))
    print(dumps(metrics))


if __name__ == "__main__":
    main()
