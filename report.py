"""Build the report and traces solely from the recorded experiment."""
import json
import subprocess
import zipfile

from lr2_core import load_json, load_jsonl, save_json
from lr3 import score_response
from retrieval import METHODS, doc_ids, fuse, tokens

DISPLAY = {"dense": "Dense", "bm25": "BM25", "rrf": "RRF", "rrf_ce": "RRF + CE"}


def pct(value):
    return f"{100 * value:.1f}%"


def label(row):
    parsed = score_response(row, normalized=True)["parsed"]
    return parsed["label"] if parsed else "ошибка"


def make_traces(rankings, answers):
    answers = {(r["claim_id"], r["method"]): r for r in answers}
    cases = {}
    for r in rankings:
        gold = set(r["gold_rationales"])
        ranks = r["rankings"]
        dense = gold.intersection(doc_ids(ranks["dense"], 3))
        bm25 = gold.intersection(doc_ids(ranks["bm25"], 3))
        a = {m: answers[(r["claim_id"], m)] for m in ("dense", "rrf", "rrf_ce")}
        for name, match in (
            ("bm25_only", bm25 and not dense),
            ("dense_only", dense and not bm25),
            ("rrf_changed", gold and set(doc_ids(ranks["rrf"], 3)) != set(doc_ids(ranks["dense"], 3))),
            ("ce_changed_answer", label(a["rrf"]) != label(a["rrf_ce"])),
        ):
            if match and name not in cases:
                cases[name] = dict(r, responses=a, bm25_tokens=tokens(r["claim"]),
                                   rrf_c1=fuse(ranks["dense"], ranks["bm25"], constant=1))
    return cases


def report_lines(dev, holdout, selected, cases, forecast):
    lines = ["# ЛР3. Улучшение поиска в RAG", "", "## Условия и прогноз", "",
             "SciFact и исходное разбиение ЛР2. Фиксированы модель, промпты, схема JSON, бюджет 2048 токенов и k=3. "
             "Из архива ЛР2 переиспользованы 90 ответов Dense после проверки первых пяти документов и равенства промптов. "
             "RRF использует ранги с константой 60, cross-encoder переставляет только 20 кандидатов.",
             "", forecast, "", "## Dev. Поиск и дополнительность (60 утверждений со свидетельством)", "",
             "| Метод | Hit@3 | Recall@3 | MRR@3 | Recall@20 |", "|---|---:|---:|---:|---:|"]
    for m in METHODS:
        values = [pct(dev["search"][m][metric]) for metric in ("hit@3", "recall@3", "mrr@3", "recall@20")]
        lines += ["| " + " | ".join([DISPLAY[m], *values]) + " |"]
    lines += ["", "В ячейке: число утверждений / число, для которых RRF нашёл свидетельство в топ-3.", "",
              "| Глубина | Оба | Только Dense | Только BM25 | Ни один |", "|---:|---:|---:|---:|---:|"]
    for k, groups in dev["complementarity"].items():
        values = [f"{g['n']} / {g['rrf_hit@3']}" for g in groups.values()]
        lines += ["| " + " | ".join([k, *values]) + " |"]
    lines += ["", "## Ответы на dev и holdout", "",
              f"По предзаданному правилу на dev выбран **{DISPLAY[selected]}**. На holdout генерация выполнена для "
              "двух методов. На dev проведено 180 новых вызовов, на holdout — 420. Поиск оценивается на 60/128 "
              "утверждениях со свидетельством. Accuracy считается по всем 90/210, ошибки учитываются.",
              "", "| Выборка | Метод | MRR@3 | Accuracy | SUPPORT | CONTRADICT | NOINFO | Верные ссылки | Обоснование передано |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for split in (dev, holdout):
        for m, score in split["answer"]["strict"].items():
            metrics = [split["search"][m]["mrr@3"], score["accuracy"],
                       *(score["class_recall"][k] for k in ("SUPPORT", "CONTRADICT", "NOINFO")),
                       score["correct_links"], score["rationale_transmitted"]]
            lines += ["| " + " | ".join([split["split"], DISPLAY[m], *map(pct, metrics)]) + " |"]
    lines += ["", "Попарные переходы относительно Dense при строгой проверке, исправлено / испорчено:", ""]
    for split in (dev, holdout):
        for method, result in split["paired_vs_dense"]["strict"].items():
            lines.append(f"- {split['split']}, {DISPLAY[method]}: {result['fixed']} / {result['spoiled']} из {result['n']}.")
    lines += ["", "Дополнительная проверка с единым снятием буквального префикса DOC из идентификатора, Accuracy:", ""]
    for split in (dev, holdout):
        lines.append("- " + split["split"] + ": " + ", ".join(
            f"{DISPLAY[m]} {pct(s['accuracy'])}" for m, s in split["answer"]["normalized_doc_prefix"].items()) + ".")
    lines += ["", "## Время поиска на dev (90 запросов)", "",
              "| Этап | Медиана, мс | Мин.–макс., мс |", "|---|---:|---:|"]
    for name, times in dev["timing"].items():
        lines.append(f"| {name} | {times['median_ms']:.2f} | {times['min_ms']:.2f}–{times['max_ms']:.2f} |")
    lines += ["", f"Cross-encoder оценил {dev['ce_pairs']} пар на dev и {holdout['ce_pairs']} на holdout.",
              "", "## Четыре трейса", ""]
    case_names = {"bm25_only": "BM25 нашёл свидетельство, пропущенное Dense",
                  "dense_only": "Dense нашёл свидетельство, пропущенное BM25",
                  "rrf_changed": "RRF изменил первую тройку",
                  "ce_changed_answer": "После переранжирования изменился ответ"}
    for name, caption in case_names.items():
        if name not in cases:
            lines.append(f"- {caption}. Критерий не сработал на dev; полный список сохранён для проверки.")
            continue
        row = cases[name]
        lines += [f"**{caption} (№{row['claim_id']}).** {row['claim']}",
                  f"Эталон {row['gold_label']}: {json.dumps(row['gold_rationales'])}.", ""]
        for m in METHODS:
            ranking = row["rankings"][m]
            lines.append(f"- {DISPLAY[m]}, топ-3: {', '.join(doc_ids(ranking, 3)) or '—'}.")
            if m == "rrf":
                parts = [f"{d['doc_id']}: " + " + ".join(f"{k} {v['contribution']:.5f}" for k, v in d["contributions"].items())
                         for d in ranking[:3]]
                lines[-1] += " Вклады: " + ", ".join(parts) + "."
            if m in row["responses"]:
                response = row["responses"][m]
                passed = ", ".join(f"{doc['doc_id']}:{[s['number'] for s in doc['sentences']]}"
                                   for doc in response["transmitted"])
                raw = " ".join((response.get("raw_response") or "ошибка вызова").split())
                lines[-1] += f" Передано {passed}. Ответ: {raw}"
        lines.append("")
    search_gap_dev = dev["search"][selected]["mrr@3"] - dev["search"]["dense"]["mrr@3"]
    search_gap_test = holdout["search"][selected]["mrr@3"] - holdout["search"]["dense"]["mrr@3"]
    a = holdout["answer"]["strict"]
    gap_accuracy = a[selected]["accuracy"] - a["dense"]["accuracy"]
    lines += ["## Вывод", "", f"Разность MRR@3 выбранного метода и Dense: {100 * search_gap_dev:+.1f} п.п. на dev "
              f"и {100 * search_gap_test:+.1f} п.п. на holdout. Разность итоговой Accuracy на holdout при строгой оценке "
              f"составила {100 * gap_accuracy:+.1f} п.п. Полный контекст, вклады, сырые ответы и оценки находятся в артефактах. "
              "Код подготовлен с помощью Codex, метрики рассчитаны из сохранённых ответов и списков."]
    return lines


def log_mlflow(root, run, dev, holdout):
    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("lr3")
    with mlflow.start_run(run_name="lr3_final"):
        mlflow.log_param("selected", load_json(run / "selection.json")["selected"])
        for split in (dev, holdout):
            for m, metrics in split["search"].items():
                mlflow.log_metric(f"{split['split']}_{m}_mrr3", metrics["mrr@3"])
            for m, metrics in split["answer"]["strict"].items():
                mlflow.log_metric(f"{split['split']}_{m}_accuracy", metrics["accuracy"])
        for name in ("selection.json", "summary_dev.json", "summary_holdout.json", "report.md", "traces.json"):
            mlflow.log_artifact(str(run / name))


def finish(root, inputs, run):
    dev = load_json(run / "summary_dev.json")
    holdout = load_json(run / "summary_holdout.json")
    selection = load_json(run / "selection.json")
    rankings = load_json(run / "rankings_dev.json")
    answers = load_jsonl(run / "generation_dev.jsonl") + load_json(run / "dense_dev_reused.json")
    cases = make_traces(rankings, answers)
    save_json(run / "traces.json", cases)
    forecast = (root / "configs/prediction.md").read_text(encoding="utf-8")
    (run / "report.md").write_text("\n".join(report_lines(dev, holdout, selection["selected"], cases, forecast)), encoding="utf-8")
    log_mlflow(root, run, dev, holdout)
    bundle = run / "source_history.bundle"
    subprocess.run(["git", "bundle", "create", str(bundle), "--all"], cwd=root, check=True)
    archive = root / "lr3_final_artifacts.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        selected_paths = [*run.iterdir(), *root.glob("mlflow.db*"), *(root / "mlruns").rglob("*"),
                          inputs / "manifest_lr2.json", inputs / "provenance.json"]
        for base in ("configs", "prompts"):
            selected_paths.extend((root / base).iterdir())
        for path in selected_paths:
            if path.is_file():
                z.write(path, path.relative_to(root))
    print(f"Архив результатов: {archive}", flush=True)
