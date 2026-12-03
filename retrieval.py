"""Four deterministic retrieval rankings, with no access to SciFact annotations."""
import math
import re
from collections import Counter, defaultdict
from time import perf_counter

import numpy as np

METHODS = ("dense", "bm25", "rrf", "rrf_ce")


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def sorted_ranking(scores, depth):
    ordered = sorted(scores, key=lambda d: (-scores[d], int(d)))
    return [{"doc_id": d, "rank": i, "score": float(scores[d])}
            for i, d in enumerate(ordered[:depth], 1)]


class BM25:
    def __init__(self, documents, k1, b):
        self.postings = defaultdict(list)
        lengths = {}
        for doc_id, text in documents.items():
            counts = Counter(tokens(text))
            lengths[doc_id] = sum(counts.values())
            for word, count in counts.items():
                self.postings[word].append((doc_id, count))
        mean_length = sum(lengths.values()) / len(lengths)
        self.norm = {d: k1 * (1 - b + b * n / mean_length) for d, n in lengths.items()}
        self.idf = {word: math.log1p((len(lengths) - len(postings) + .5) / (len(postings) + .5))
                    for word, postings in self.postings.items()}
        self.k1 = k1

    def search(self, query, depth):
        scores = defaultdict(float)
        for word in sorted(set(tokens(query))):
            for doc_id, count in self.postings.get(word, ()):
                scores[doc_id] += self.idf[word] * count * (self.k1 + 1) / (count + self.norm[doc_id])
        return sorted_ranking(scores, depth)


def fuse(dense, bm25, depth=20, constant=60):
    details = defaultdict(lambda: {"dense": {"rank": None, "contribution": 0.0},
                                   "bm25": {"rank": None, "contribution": 0.0}})
    for method, rows in (("dense", dense), ("bm25", bm25)):
        for rank, row in enumerate(rows[:depth], 1):
            details[row["doc_id"]][method] = {"rank": rank, "contribution": 1 / (constant + rank)}
    scores = {d: sum(part["contribution"] for part in parts.values()) for d, parts in details.items()}
    return [dict(row, contributions=details[row["doc_id"]]) for row in sorted_ranking(scores, depth)]


def doc_ids(ranking, k=None):
    return [r["doc_id"] for r in ranking[:k]]


def retrieval_scores(ranking, gold, k):
    ranks = [rank for rank, doc in enumerate(doc_ids(ranking, k), 1) if doc in gold]
    return {"hit": float(bool(ranks)), "recall": len(ranks) / len(gold),
            "mrr": 1 / ranks[0] if ranks else 0.0}


class Search:
    def __init__(self, texts, matrix, ids, passport, config):
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(config["cpu_threads"])
        self.torch = torch
        self.texts = texts
        self.matrix = matrix
        self.ids = np.asarray(ids)
        self.tie_keys = np.asarray([int(d) for d in ids])
        self.config = config
        self.dense_model = SentenceTransformer(passport["encoder"], revision=passport["revision"], device="cpu")
        self.dense_model.max_seq_length = passport["max_length"]
        self.query_prefix = passport["query_prefix"]
        self.bm25 = BM25(texts, config["k1"], config["b"])
        model, revision = config["ce_model"], config["ce_revision"]
        self.ce_tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self.ce_model = AutoModelForSequenceClassification.from_pretrained(
            model, revision=revision, use_safetensors=True).eval()

    def rerank(self, claim, candidates):
        documents = doc_ids(candidates)
        if not documents:
            return []
        with self.torch.inference_mode():
            inputs = self.ce_tokenizer([claim] * len(documents), [self.texts[d] for d in documents],
                                       truncation="only_second", max_length=512,
                                       padding=True, return_tensors="pt")
            scores = self.ce_model(**inputs).logits.reshape(-1).tolist()
        if len(scores) != len(documents) or not all(math.isfinite(s) for s in scores):
            raise ValueError("Invalid cross-encoder scores")
        return sorted_ranking(dict(zip(documents, scores)), len(documents))

    def run(self, claim):
        depth = self.config["depth"]
        start = perf_counter()
        q = self.dense_model.encode([self.query_prefix + claim], batch_size=1,
                                    convert_to_numpy=True, normalize_embeddings=True)[0].astype(np.float32)
        encoded = perf_counter()
        scores = self.matrix @ q
        indices = np.lexsort((self.tie_keys, -scores))[:depth]
        dense = [{"doc_id": str(self.ids[i]), "rank": rank, "score": float(scores[i])}
                 for rank, i in enumerate(indices, 1)]
        after_dense = perf_counter()
        bm25 = self.bm25.search(claim, depth)
        after_bm25 = perf_counter()
        rrf = fuse(dense, bm25, depth, self.config["rrf_constant"])
        after_rrf = perf_counter()
        ce = self.rerank(claim, rrf)
        after_ce = perf_counter()
        if set(doc_ids(rrf)) != set(doc_ids(ce)):
            raise ValueError("Cross-encoder changed the candidate set")
        timings = {"dense_encode": encoded - start, "dense_rank": after_dense - encoded,
                   "dense": after_dense - start, "bm25": after_bm25 - after_dense,
                   "rrf": after_rrf - after_bm25, "ce": after_ce - after_rrf}
        rankings = dict(zip(METHODS, (dense, bm25, rrf, ce)))
        return rankings, timings


def check_algorithms():
    docs = {"1": "fox fox", "2": "fox", "3": "cat"}
    index = BM25(docs, 1.2, .75)
    result = index.search("FOX fox", 20)
    assert [r["doc_id"] for r in result] == ["1", "2"]
    idf = math.log(1.6)
    assert math.isclose(result[0]["score"], idf * 4.4 / 3.65)
    assert math.isclose(result[1]["score"], idf * 2.2 / 1.975)
    assert index.search("absent", 20) == [] and tokens("ALDH1 IL-6") == ["aldh1", "il", "6"]
    result = fuse([{"doc_id": "1"}, {"doc_id": "2"}], [{"doc_id": "2"}])
    assert doc_ids(result) == ["2", "1"]
    assert result[0]["score"] == 1 / 62 + 1 / 61
    assert result[1]["contributions"]["bm25"]["contribution"] == 0
