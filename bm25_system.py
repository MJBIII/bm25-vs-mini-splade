"""
BM25 indexer and search agent, following the Indexer / SearchAgent skeleton
from the course's search engine assignment: same k1/b parameters, same idea
of an inverted index built once and reused, just pointed at this project's
Reuters-based test collection instead of CNN/DailyMail.
"""
import os
import re
import json
import math
import pickle
import time
from collections import defaultdict, Counter

DATA_DIR = "/home/claude/kc_project/data"
IDX_PATH = "/home/claude/kc_project/data/bm25.idx"

TOKEN_RE = re.compile(r"[a-zA-Z]+")

STOPWORDS = set("""
a an the and or of to in on for with is are was were be been being
this that these those it its as at by from but not no if then so
""".split())


def tokenize(text):
    toks = TOKEN_RE.findall(text.lower())
    return [t for t in toks if t not in STOPWORDS and len(t) > 1]


class Indexer:
    def __init__(self, corpus):
        """corpus: dict docid -> raw text"""
        self.docids = list(corpus.keys())
        self.raw = corpus
        self.postings = defaultdict(list)   # term -> list of (docid_idx, tf)
        self.doc_len = {}
        self.df = defaultdict(int)
        self.N = len(self.docids)
        self.avgdl = 0.0
        self._build()

    def _build(self):
        total_len = 0
        for i, docid in enumerate(self.docids):
            toks = tokenize(self.raw[docid])
            self.doc_len[i] = len(toks)
            total_len += len(toks)
            tf = Counter(toks)
            for term, c in tf.items():
                self.postings[term].append((i, c))
                self.df[term] += 1
        self.avgdl = total_len / max(1, self.N)

    def save(self, path=IDX_PATH):
        with open(path, "wb") as f:
            pickle.dump({
                "docids": self.docids,
                "postings": dict(self.postings),
                "doc_len": self.doc_len,
                "df": dict(self.df),
                "N": self.N,
                "avgdl": self.avgdl,
            }, f)
        return os.path.getsize(path)


class SearchAgent:
    k1 = 1.5
    b = 0.75

    def __init__(self, indexer):
        self.i = indexer

    def _idf(self, term):
        df = self.i.df.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1 + (self.i.N - df + 0.5) / (df + 0.5))

    def query(self, q_str, topk=100):
        q_terms = tokenize(q_str)
        scores = defaultdict(float)
        for term in q_terms:
            if term not in self.i.postings:
                continue
            idf = self._idf(term)
            for doc_idx, tf in self.i.postings[term]:
                dl = self.i.doc_len[doc_idx]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.i.avgdl)
                scores[doc_idx] += idf * (tf * (self.k1 + 1)) / denom
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:topk]
        return [(self.i.docids[idx], s) for idx, s in ranked]


def main():
    with open(os.path.join(DATA_DIR, "corpus.json")) as f:
        corpus = json.load(f)

    t0 = time.time()
    indexer = Indexer(corpus)
    build_time = time.time() - t0
    size_bytes = indexer.save()

    agent = SearchAgent(indexer)

    with open(os.path.join(DATA_DIR, "eval_queries.json")) as f:
        eval_q = json.load(f)

    results = {}
    latencies = []
    for cat, text in eval_q["text"].items():
        t0 = time.time()
        ranked = agent.query(text, topk=100)
        latencies.append(time.time() - t0)
        results[cat] = ranked

    with open(os.path.join(DATA_DIR, "bm25_results.json"), "w") as f:
        json.dump(results, f)

    stats = {
        "build_time_sec": build_time,
        "index_size_bytes": size_bytes,
        "avg_query_latency_ms": 1000 * sum(latencies) / len(latencies),
        "num_docs": indexer.N,
        "vocab_size": len(indexer.postings),
    }
    with open(os.path.join(DATA_DIR, "bm25_stats.json"), "w") as f:
        json.dump(stats, f)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
