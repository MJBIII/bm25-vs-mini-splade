"""
Compute nDCG@10, Recall@100, and MRR@10 for both systems against the
eval-category relevance judgments, and assemble one results table plus a
couple of worked examples for the slides.
"""
import json
import math
import os

DATA_DIR = "/home/claude/kc_project/data"


def load(name):
    with open(os.path.join(DATA_DIR, name)) as f:
        return json.load(f)


def ndcg_at_k(ranked_ids, relevant_set, k=10):
    dcg = 0.0
    for i, docid in enumerate(ranked_ids[:k]):
        if docid in relevant_set:
            dcg += 1.0 / math.log2(i + 2)
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked_ids, relevant_set, k=100):
    if not relevant_set:
        return 0.0
    hits = len(set(ranked_ids[:k]) & relevant_set)
    return hits / len(relevant_set)


def mrr_at_k(ranked_ids, relevant_set, k=10):
    for i, docid in enumerate(ranked_ids[:k]):
        if docid in relevant_set:
            return 1.0 / (i + 1)
    return 0.0


def evaluate(results, qrels):
    ndcgs, recalls, mrrs = [], [], []
    per_query = {}
    for cat, ranked in results.items():
        ranked_ids = [docid for docid, _ in ranked]
        relevant_set = set(qrels[cat])
        n = ndcg_at_k(ranked_ids, relevant_set, 10)
        r = recall_at_k(ranked_ids, relevant_set, 100)
        m = mrr_at_k(ranked_ids, relevant_set, 10)
        ndcgs.append(n)
        recalls.append(r)
        mrrs.append(m)
        per_query[cat] = {"ndcg@10": n, "recall@100": r, "mrr@10": m,
                           "num_relevant": len(relevant_set)}
    return {
        "ndcg@10": sum(ndcgs) / len(ndcgs),
        "recall@100": sum(recalls) / len(recalls),
        "mrr@10": sum(mrrs) / len(mrrs),
        "per_query": per_query,
    }


def main():
    eval_q = load("eval_queries.json")
    qrels = eval_q["positives"]

    bm25_results = load("bm25_results.json")
    sparse_results = load("sparse_results.json")
    bm25_stats = load("bm25_stats.json")
    sparse_stats = load("sparse_stats.json")

    bm25_eval = evaluate(bm25_results, qrels)
    sparse_eval = evaluate(sparse_results, qrels)

    summary = {
        "bm25": {
            "ndcg@10": bm25_eval["ndcg@10"],
            "recall@100": bm25_eval["recall@100"],
            "mrr@10": bm25_eval["mrr@10"],
            "index_size_bytes": bm25_stats["index_size_bytes"],
            "avg_query_latency_ms": bm25_stats["avg_query_latency_ms"],
            "build_time_sec": bm25_stats["build_time_sec"],
        },
        "sparse": {
            "ndcg@10": sparse_eval["ndcg@10"],
            "recall@100": sparse_eval["recall@100"],
            "mrr@10": sparse_eval["mrr@10"],
            "index_size_bytes": sparse_stats["index_size_bytes"],
            "avg_query_latency_ms": sparse_stats["avg_query_latency_ms"],
            "build_time_sec": sparse_stats["train_time_sec"] + sparse_stats["index_build_time_sec"],
            "avg_nnz_per_doc": sparse_stats["avg_nnz_per_doc"],
        },
        "bm25_per_query": bm25_eval["per_query"],
        "sparse_per_query": sparse_eval["per_query"],
        "num_docs": bm25_stats["num_docs"],
        "vocab_size_bm25": bm25_stats["vocab_size"],
        "vocab_size_sparse": sparse_stats["vocab_size"],
    }

    with open(os.path.join(DATA_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({"bm25": summary["bm25"], "sparse": summary["sparse"]}, indent=2))

    print("\nPer-query nDCG@10:")
    for cat in qrels:
        b = bm25_eval["per_query"][cat]["ndcg@10"]
        s = sparse_eval["per_query"][cat]["ndcg@10"]
        print(f"  {cat:10s} bm25={b:.3f}  sparse={s:.3f}  n_rel={qrels[cat].__len__()}")


if __name__ == "__main__":
    main()
