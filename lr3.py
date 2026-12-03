"""Materialize the unchanged LR2 inputs, then evaluate LR3 in two locked phases."""
import argparse
import hashlib
import importlib.metadata
import json
import re
import subprocess
import tarfile
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from statistics import fmean, median
from time import perf_counter

import numpy as np

import lr2_eval as ev
from lr2_core import PromptBuilder, append_jsonl, call_model, document_text, download
from lr2_core import load_json, load_jsonl, parse_response, save_json, sha256_file
from retrieval import METHODS, Search, check_algorithms, doc_ids, fuse, retrieval_scores

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
RUN = ROOT / "runs/lr3_final"
CONFIG = ROOT / "configs/lr3.json"
GEN_CONFIG = ROOT / "configs/base.json"
SCHEMA = ROOT / "configs/response_schema.json"
SOURCE_DIR = "runs/lr2_final"
DATA_FILES = ("corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(archive):
    INPUT.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        manifest = json.loads(source.read("data/generated/manifest.json"))
        passport = json.loads(source.read("index/passport.json"))
        assert passport == manifest["index_passport"]
        assert json.loads(source.read(f"{SOURCE_DIR}/config.json")) == load_json(GEN_CONFIG)
        assert passport["encoder"] == load_json(GEN_CONFIG)["encoder"]
        for filename, expected in (("index/embeddings.npy", passport["matrix_sha256"]),
                                   ("index/doc_ids.json", passport["doc_ids_sha256"])):
            data = source.read(filename)
            if digest(data) != expected:
                raise ValueError(f"LR2 index checksum mismatch: {filename}")
            (INPUT / PurePosixPath(filename).name).write_bytes(data)
        original_results = source.read(f"{SOURCE_DIR}/results.jsonl")
        dense = [r for r in map(json.loads, original_results.splitlines()) if r["group"] == "exp1_rag_k3"]
        if len(dense) != 90 or {int(r["claim_id"]) for r in dense} != set(manifest["dev_ids"]):
            raise ValueError("Archive must contain the 90 original LR2 RAG k=3 responses")
        save_json(INPUT / "dense_dev.json", dense)
        dense_sha = digest(original_results)

    dataset = INPUT / "scifact.tar.gz"
    if not dataset.exists():
        print("Скачиваю официальный архив SciFact.", flush=True)
        download(manifest["source"], dataset)
    if sha256_file(dataset) != manifest["archive_sha256"]:
        raise ValueError("SciFact archive differs from the LR2 manifest")
    with tarfile.open(dataset, "r:gz") as tar:
        found = set()
        for member in tar:
            name = PurePosixPath(member.name).name
            if name in DATA_FILES and member.isfile():
                data = tar.extractfile(member).read()
                if digest(data) != manifest["files"][name]["sha256"]:
                    raise ValueError(f"SciFact file hash mismatch: {name}")
                (INPUT / name).write_bytes(data)
                found.add(name)
        if found != set(DATA_FILES):
            raise ValueError("SciFact archive is missing required files")
    save_json(INPUT / "manifest_lr2.json", manifest)
    print("Проверены хеши корпуса, индекса и архивного Dense из ЛР2.", flush=True)
    save_json(INPUT / "provenance.json", {"lr2_archive_sha256": sha256_file(archive),
                                         "lr2_results_sha256": dense_sha})


def locked_inputs():
    if git("status", "--porcelain"):
        raise ValueError("Commit source code, configuration and the forecast before running.")
    manifest = load_json(INPUT / "manifest_lr2.json")
    config = load_json(CONFIG)
    generation = load_json(GEN_CONFIG)
    versions = {name: importlib.metadata.version(name) for name in
                ("numpy", "torch", "transformers", "sentence-transformers", "vllm", "openai")}
    lock = {"commit": git("rev-parse", "HEAD"), "config_sha256": sha256_file(CONFIG),
            "gen_config_sha256": sha256_file(GEN_CONFIG), "schema_sha256": sha256_file(SCHEMA),
            "manifest_sha256": sha256_file(INPUT / "manifest_lr2.json"),
            "dense_dev_sha256": sha256_file(INPUT / "dense_dev.json"), "versions": versions,
            **load_json(INPUT / "provenance.json")}
    record = RUN / "lock.json"
    if record.exists() and load_json(record) != lock:
        raise ValueError("The experiment fingerprint has changed. Preserve the earlier run.")
    save_json(record, lock)
    save_json(RUN / "index_passports.json", {
        "dense": manifest["index_passport"],
        "bm25": {"k1": config["k1"], "b": config["b"], "idf": "Lucene", "tokenizer": "[a-z0-9]+",
                 "corpus_sha256": manifest["files"]["corpus.jsonl"]["sha256"], "dtype": "float64"},
        "rrf": {"constant": config["rrf_constant"], "depth": config["depth"]},
        "cross_encoder": {"model": config["ce_model"], "revision": config["ce_revision"],
                          "max_length": 512, "truncation": "only_second", "device": "cpu"},
    })
    return manifest, config, generation, lock


def assets(manifest, split):
    ids = manifest[f"{split}_ids"]
    expected = {"SUPPORT": 30, "CONTRADICT": 30, "NOINFO": 30} if split == "dev" else {
        "SUPPORT": 94, "CONTRADICT": 34, "NOINFO": 82}
    assert len(set(ids)) == len(ids) == sum(expected.values())
    assert not set(manifest["dev_ids"]).intersection(manifest["holdout_ids"])
    wanted = set(ids)
    claims = {}
    with (INPUT / "claims_dev.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            if item["id"] in wanted:
                claims[item["id"]] = item
    assert Counter(ev.claim_label(c) for c in claims.values()) == expected
    corpus = {str(d["doc_id"]): d for d in load_jsonl(INPUT / "corpus.jsonl")}
    index_ids = load_json(INPUT / "doc_ids.json")
    matrix = np.load(INPUT / "embeddings.npy", allow_pickle=False)
    assert len(set(index_ids)) == len(corpus) == 5183 and set(index_ids) == set(corpus)
    assert matrix.shape == (5183, 384) and matrix.dtype == np.float32
    return ids, claims, corpus, index_ids, matrix


def ranking_phase(split, manifest, cfg, gen, ids, claims, corpus, index_ids, matrix):
    path = RUN / f"rankings_{split}.json"
    if path.exists():
        cached = load_json(path)
        assert [row["claim_id"] for row in cached] == ids
        return cached
    check_algorithms()
    texts = {doc_id: document_text(doc) for doc_id, doc in corpus.items()}
    search = Search(texts, matrix, index_ids, manifest["index_passport"], cfg)
    first_train = load_jsonl(INPUT / "claims_train.jsonl")[0]
    search.run(first_train["claim"])  # warm up search and reranker outside measured splits
    print(f"Поиск {split}: {len(ids)} утверждений × четыре метода.", flush=True)
    baseline = {r["claim_id"]: r for r in load_json(INPUT / "dense_dev.json")} if split == "dev" else {}
    rows = []
    for number, claim_id in enumerate(ids, 1):
        claim = claims[claim_id]
        ranks, timings = search.run(claim["claim"])
        if split == "dev" and doc_ids(ranks["dense"], 5) != doc_ids(baseline[claim_id]["retrieved"], 5):
            raise ValueError(f"Dense top-5 differs from LR2 on claim {claim_id}")
        gold = ev.gold_doc_ids(claim)
        if gold and retrieval_scores(ranks["rrf"], gold, 20)["recall"] != retrieval_scores(ranks["rrf_ce"], gold, 20)["recall"]:
            raise ValueError("Recall@20 must be unchanged by the reranker")
        rows.append({"claim_id": claim_id, "claim": claim["claim"], "gold_label": ev.claim_label(claim),
                     "gold_rationales": ev.gold_rationales(claim), "rankings": ranks, "seconds": timings})
        if number % 10 == 0 or number == len(ids):
            print(f"Поиск: {number}/{len(ids)}", flush=True)
    save_json(path, rows)
    return rows


def search_summary(rows, methods=METHODS):
    positive = [r for r in rows if r["gold_rationales"]]
    return {method: {
        f"{metric}@{k}": fmean(retrieval_scores(row["rankings"][method], set(row["gold_rationales"]), k)[metric]
                                for row in positive)
        for k in (3, 20) for metric in ("hit", "recall", "mrr")
    } for method in methods}


def choose(metrics, cfg):
    return max(cfg["tie_break_order"], key=lambda method: (metrics[method]["mrr@3"], metrics[method]["recall@3"]))


def complementarity(rankings):
    result = {}
    for k in (3, 20):
        counts = {name: {"n": 0, "rrf_hit@3": 0} for name in ("both", "dense_only", "bm25_only", "neither")}
        for r in rankings:
            gold = set(r["gold_rationales"])
            if not gold:
                continue
            dense = bool(gold.intersection(doc_ids(r["rankings"]["dense"], k)))
            bm25 = bool(gold.intersection(doc_ids(r["rankings"]["bm25"], k)))
            key = {(True, True): "both", (True, False): "dense_only",
                   (False, True): "bm25_only", (False, False): "neither"}[dense, bm25]
            counts[key]["n"] += 1
            counts[key]["rrf_hit@3"] += bool(gold.intersection(doc_ids(r["rankings"]["rrf"], 3)))
        result[str(k)] = counts
    return result


def timing_summary(rows):
    result = {}
    for name in ("dense_encode", "dense_rank", "dense", "bm25", "rrf", "ce", "rrf_total", "rrf_ce_total"):
        def seconds(row):
            times = row["seconds"]
            if name == "rrf_total":
                return times["dense"] + times["bm25"] + times["rrf"]
            if name == "rrf_ce_total":
                return times["dense"] + times["bm25"] + times["rrf"] + times["ce"]
            return times[name]
        values = [1000 * seconds(row) for row in rows]
        result[name] = {"n": len(values), "median_ms": median(values), "min_ms": min(values), "max_ms": max(values)}
    return result


def score_response(row, normalized=False):
    if row.get("status") == "request_error":
        return dict(row, parse_ok=False, parsed=None)
    raw = row.get("raw_response") or ""
    if normalized:
        try:
            obj = json.loads(raw)
            doc = obj.get("doc_id") if isinstance(obj, dict) else None
            match = re.fullmatch(r"DOC ([0-9]+)", doc) if isinstance(doc, str) else None
            if match:
                obj["doc_id"] = match[1]
                raw = json.dumps(obj)
        except ValueError:
            pass
    try:
        ok, parsed, why = parse_response(raw, "rag", row["transmitted"])
    except (ValueError, TypeError):
        ok, parsed, why = False, None, "Unexpected field type"
    usage = row.get("usage") or {}
    if usage.get("prompt_tokens") != row["prompt_tokens"]:
        ok, parsed, why = False, None, "API prompt token count differs from the local tokenizer"
    return dict(row, parse_ok=ok, parsed=parsed, parse_error=why,
                status="ok" if ok else "parse_error")


def make_request(row, method, split, builder, gen, cfg):
    prompt = builder.rag(row["claim"], row["rankings"][method], cfg["generation_k"], gen["context_budget"])
    gold = {"evidence": {d: [{"sentences": r} for r in refs] for d, refs in row["gold_rationales"].items()}}
    return {"claim_id": row["claim_id"], "claim": row["claim"], "method": method, "split": split,
            "gold_label": row["gold_label"], "gold_rationales": row["gold_rationales"],
            "rationale_transmitted": ev.rationale_is_transmitted(gold, prompt["transmitted"]),
            "retrieved": row["rankings"][method][:cfg["generation_k"]], **prompt}


def generate(request, gen, schema):
    row = {k: v for k, v in request.items() if k != "messages"}
    start = perf_counter()
    try:
        row.update(call_model(gen, schema, request["messages"]))
    except Exception as exc:
        return dict(row, status="request_error", parse_ok=False, parsed=None, error=repr(exc),
                    generation_seconds=perf_counter() - start)
    return score_response(row)


def generation_phase(split, rankings, methods, corpus, gen, cfg):
    schema = load_json(SCHEMA)
    builder = PromptBuilder(ROOT, gen, corpus)
    if split == "dev":
        dense = {r["claim_id"]: r for r in load_json(INPUT / "dense_dev.json")}
        # A byte-for-byte prompt comparison detects accidental changes to the LR2 baseline.
        for row in rankings:
            req = make_request(row, "dense", "dev", builder, gen, cfg)
            old = dense[row["claim_id"]]
            if any(req[k] != old[k] for k in ("prompt", "prompt_tokens", "transmitted")):
                raise ValueError(f"The Dense prompt does not match LR2 for claim {row['claim_id']}")
        save_json(RUN / "dense_dev_reused.json", [dict(r, method="dense", split="dev") for r in dense.values()])
    path = RUN / f"generation_{split}.jsonl"
    existing = load_jsonl(path) if path.exists() else []
    keys = {(row["method"], row["claim_id"]) for row in existing}
    allowed = {(m, r["claim_id"]) for m in methods for r in rankings}
    assert len(keys) == len(existing) and keys <= allowed
    pending = [(method, row) for method in methods for row in rankings if (method, row["claim_id"]) not in keys]
    if pending:
        train = load_jsonl(INPUT / "claims_train.jsonl")[0]
        smoke_prompt = builder.rag(train["claim"], [{"doc_id": next(iter(corpus))}], 3, gen["context_budget"])
        smoke = call_model(gen, schema, smoke_prompt["messages"])
        assert smoke["usage"]["prompt_tokens"] == smoke_prompt["prompt_tokens"], "Server tokenizer differs from LR2"
        print(f"Генерация {split}: осталось запросов {len(pending)}.", flush=True)
        # Batch dispatch; only unsaved jobs are scheduled after interruptions.
        with ThreadPoolExecutor(max_workers=gen["concurrency"]) as pool:
            for offset in range(0, len(pending), gen["concurrency"]):
                window = pending[offset:offset + gen["concurrency"]]
                jobs = [make_request(row, method, split, builder, gen, cfg) for method, row in window]
                for future in [pool.submit(generate, job, gen, schema) for job in jobs]:
                    result = future.result()
                    append_jsonl(path, result)
                    existing.append(result)
                if len(existing) % 10 == 0 or len(existing) == len(allowed):
                    print(f"Генерация: {len(existing)}/{len(allowed)}", flush=True)
    assert len(existing) == len(allowed)
    return existing


def summarize_generation(rows, normalized=False):
    parsed = [score_response(r, normalized) for r in rows]
    positive = [r for r in parsed if r["gold_rationales"]]
    return {"n": len(parsed), "n_positive": len(positive), "accuracy": ev.accuracy(parsed),
            "class_recall": ev.class_recall(parsed), "correct_links": fmean(ev.link_is_correct(r) for r in positive),
            "rationale_transmitted": fmean(bool(r["rationale_transmitted"]) for r in positive),
            "statuses": dict(Counter(r["status"] for r in parsed))}


def freeze(split, manifest, cfg, gen, lock, state):
    ids, claims, corpus, index_ids, matrix = assets(manifest, split)
    rankings = ranking_phase(split, manifest, cfg, gen, ids, claims, corpus, index_ids, matrix)
    metrics = search_summary(rankings)
    if split == "dev":
        methods = ("rrf", "rrf_ce")
    else:
        methods = ("dense", state["selected"])
    generation = generation_phase(split, rankings, methods, corpus, gen, cfg)
    if split == "dev":
        generation += load_json(RUN / "dense_dev_reused.json")
        methods = ("dense", *methods)
    groups = {m: [r for r in generation if r["method"] == m] for m in methods}
    scores = {label: {m: summarize_generation(rs, norm) for m, rs in groups.items()}
              for label, norm in (("strict", False), ("normalized_doc_prefix", True))}
    paired = {label: {m: ev.paired_changes([score_response(r, norm) for r in groups["dense"]],
                                          [score_response(r, norm) for r in groups[m]])
                      for m in methods if m != "dense"}
              for label, norm in (("strict", False), ("normalized_doc_prefix", True))}
    summary = {"split": split, "n": len(ids), "search": metrics, "answer": scores, "paired_vs_dense": paired,
               "complementarity": complementarity(rankings), "timing": timing_summary(rankings),
               "ce_pairs": sum(len(r["rankings"]["rrf"]) for r in rankings)}
    save_json(RUN / f"summary_{split}.json", summary)
    if split == "dev":
        chosen = choose(metrics, cfg)
        selection = dict(lock, selected=chosen, dev=metrics, tie_break=cfg["tie_break_order"],
                         rankings_dev_sha256=sha256_file(RUN / "rankings_dev.json"))
        if (RUN / "selection.json").exists() and load_json(RUN / "selection.json") != selection:
            raise ValueError("Existing selection must remain unchanged")
        save_json(RUN / "selection.json", selection)
        print(f"Выбор на dev зафиксирован: {chosen}.", flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "dev", "holdout", "report"))
    p.add_argument("--archive", type=Path, default=INPUT / "lr2.zip")
    args = p.parse_args()
    if args.stage == "prepare":
        prepare(args.archive)
        return
    manifest, cfg, gen, lock = locked_inputs()
    if args.stage == "report":
        from report import finish
        finish(ROOT, INPUT, RUN)
        return
    selection = None
    if args.stage == "holdout":
        path = RUN / "selection.json"
        if not path.exists() or not (RUN / "summary_dev.json").exists():
            p.error("Finish dev and freeze selection.json first.")
        selection = load_json(path)
        if any(selection[k] != v for k, v in lock.items()):
            raise ValueError("The holdout configuration differs from the frozen dev run")
        assert selection["rankings_dev_sha256"] == sha256_file(RUN / "rankings_dev.json")
        assert selection["selected"] == choose(selection["dev"], cfg)
    freeze(args.stage, manifest, cfg, gen, lock, selection)


if __name__ == "__main__":
    main()
