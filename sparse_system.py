"""
A small learned sparse retrieval model that follows SPLADE's actual design
(log-saturation activation over a vocab-sized output, plus a FLOPS
sparsity regularizer on top of a ranking loss) but, because this sandboxed
environment could not reach Hugging Face to download a pretrained SPLADE
checkpoint or BERT weights, uses a from-scratch bag-of-embeddings encoder
instead of fine-tuning a pretrained transformer. It is trained directly on
this project's Reuters-based collection using only the TRAIN categories;
the EVAL categories are never seen during training, so evaluation below is
zero-shot, matching how SPLADE and BM25 are actually evaluated on BEIR in
the papers this project cites.
"""
import os
import re
import json
import math
import time
import random
import pickle

import torch
import torch.nn as nn

DATA_DIR = "/home/claude/kc_project/data"
MODEL_PATH = "/home/claude/kc_project/data/sparse_model.pt"

TOKEN_RE = re.compile(r"[a-zA-Z]+")
random.seed(7)
torch.manual_seed(7)

HIDDEN_DIM = 128
MIN_DF = 2
MAX_VOCAB = 20000
PRUNE_THRESHOLD = 1e-3  # zero out tiny activations before "indexing"


def tokenize(text):
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1]


def build_vocab(corpus):
    df = {}
    for text in corpus.values():
        for t in set(tokenize(text)):
            df[t] = df.get(t, 0) + 1
    terms = [t for t, c in df.items() if c >= MIN_DF]
    terms.sort(key=lambda t: -df[t])
    terms = terms[:MAX_VOCAB]
    vocab = {t: i for i, t in enumerate(terms)}
    return vocab


class MiniSplade(nn.Module):
    """Shared encoder used for both queries and documents, same as the
    default (non doc-only) SPLADE setup."""

    def __init__(self, vocab_size, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.EmbeddingBag(vocab_size, hidden_dim, mode="mean")
        self.proj = nn.Linear(hidden_dim, vocab_size)

    def forward(self, bags, offsets):
        h = self.embed(bags, offsets)
        logits = self.proj(h)
        # SPLADE's log-saturation activation
        return torch.log1p(torch.relu(logits))


def encode_text(text, vocab):
    ids = [vocab[t] for t in tokenize(text) if t in vocab]
    if not ids:
        ids = [0]
    return ids


def make_batch(text_list, vocab, device):
    bags, offsets = [], [0]
    for text in text_list:
        ids = encode_text(text, vocab)
        bags.extend(ids)
        offsets.append(offsets[-1] + len(ids))
    offsets = offsets[:-1]
    return (torch.tensor(bags, dtype=torch.long, device=device),
            torch.tensor(offsets, dtype=torch.long, device=device))


def flops_loss(vecs):
    # mean activation per vocab term across the batch, squared and summed
    return (vecs.mean(dim=0) ** 2).sum()


def train_model(corpus, train_q, vocab, device, epochs=25, batch_pairs=48,
                 pairs_per_epoch=25):
    model = MiniSplade(len(vocab)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    margin_loss = nn.MarginRankingLoss(margin=1.0)

    doc_ids = list(corpus.keys())
    cats = list(train_q["positives"].keys())

    for epoch in range(epochs):
        total_loss = 0.0
        for _ in range(pairs_per_epoch):
            queries, pos_docs, neg_docs = [], [], []
            for _ in range(batch_pairs):
                cat = random.choice(cats)
                positives = train_q["positives"][cat]
                if not positives:
                    continue
                pos_id = random.choice(positives)
                neg_id = random.choice(doc_ids)
                tries = 0
                while neg_id in positives and tries < 5:
                    neg_id = random.choice(doc_ids)
                    tries += 1
                queries.append(train_q["text"][cat])
                pos_docs.append(corpus[pos_id])
                neg_docs.append(corpus[neg_id])

            if not queries:
                continue

            q_bags, q_off = make_batch(queries, vocab, device)
            p_bags, p_off = make_batch(pos_docs, vocab, device)
            n_bags, n_off = make_batch(neg_docs, vocab, device)

            q_vec = model(q_bags, q_off)
            p_vec = model(p_bags, p_off)
            n_vec = model(n_bags, n_off)

            pos_score = (q_vec * p_vec).sum(dim=1)
            neg_score = (q_vec * n_vec).sum(dim=1)
            target = torch.ones(pos_score.shape[0], device=device)

            rank_loss = margin_loss(pos_score, neg_score, target)
            reg_weight = min(2.0, 0.05 + epoch * 0.2)  # ramp up sparsity pressure
            reg = reg_weight * (flops_loss(q_vec) + flops_loss(p_vec))
            loss = rank_loss + reg

            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()

        print(f"epoch {epoch+1}/{epochs}  loss={total_loss/pairs_per_epoch:.4f}")

    return model


def main():
    device = "cpu"

    with open(os.path.join(DATA_DIR, "corpus.json")) as f:
        corpus = json.load(f)
    with open(os.path.join(DATA_DIR, "train_queries.json")) as f:
        train_q = json.load(f)
    with open(os.path.join(DATA_DIR, "eval_queries.json")) as f:
        eval_q = json.load(f)

    vocab = build_vocab(corpus)
    print(f"vocab size: {len(vocab)}")

    t0 = time.time()
    model = train_model(corpus, train_q, vocab, device)
    train_time = time.time() - t0
    model.eval()

    # Encode the full corpus once ("build the index")
    doc_ids = list(corpus.keys())
    doc_vecs = {}
    t0 = time.time()
    batch_size = 64
    nnz_total = 0
    with torch.no_grad():
        for i in range(0, len(doc_ids), batch_size):
            chunk_ids = doc_ids[i:i + batch_size]
            texts = [corpus[d] for d in chunk_ids]
            bags, offsets = make_batch(texts, vocab, device)
            vecs = model(bags, offsets).cpu().numpy()
            for j, docid in enumerate(chunk_ids):
                v = vecs[j]
                v[v < PRUNE_THRESHOLD] = 0.0
                nz = v.nonzero()[0]
                doc_vecs[docid] = {int(k): float(v[k]) for k in nz}
                nnz_total += len(nz)
    index_build_time = time.time() - t0

    # Index size estimate: each posting = term id (4 bytes) + weight (4 bytes)
    index_size_bytes = nnz_total * 8

    with open(MODEL_PATH, "wb") as f:
        torch.save(model.state_dict(), f)

    # Score eval queries (zero-shot categories, never seen in training)
    results = {}
    latencies = []
    with torch.no_grad():
        for cat, text in eval_q["text"].items():
            t0 = time.time()
            bags, offsets = make_batch([text], vocab, device)
            qvec = model(bags, offsets)[0].numpy()
            qvec[qvec < PRUNE_THRESHOLD] = 0.0
            q_nz = {int(k): float(qvec[k]) for k in qvec.nonzero()[0]}

            scores = []
            for docid, dvec in doc_vecs.items():
                s = 0.0
                if len(q_nz) < len(dvec):
                    for term, w in q_nz.items():
                        if term in dvec:
                            s += w * dvec[term]
                else:
                    for term, w in dvec.items():
                        if term in q_nz:
                            s += w * q_nz[term]
                if s > 0:
                    scores.append((docid, s))
            scores.sort(key=lambda x: x[1], reverse=True)
            latencies.append(time.time() - t0)
            results[cat] = scores[:100]

    with open(os.path.join(DATA_DIR, "sparse_results.json"), "w") as f:
        json.dump(results, f)

    stats = {
        "train_time_sec": train_time,
        "index_build_time_sec": index_build_time,
        "index_size_bytes": index_size_bytes,
        "avg_query_latency_ms": 1000 * sum(latencies) / len(latencies),
        "num_docs": len(doc_ids),
        "vocab_size": len(vocab),
        "avg_nnz_per_doc": nnz_total / len(doc_ids),
    }
    with open(os.path.join(DATA_DIR, "sparse_stats.json"), "w") as f:
        json.dump(stats, f)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
