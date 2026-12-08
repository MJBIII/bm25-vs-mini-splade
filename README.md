# Keep Current: BM25 vs. Learned Sparse Retrieval (mini-SPLADE)

Final project for Information Retrieval (KSU, Fall 2026). Solo project by Melvin Bryant.

## What this is

A real, from-scratch head-to-head comparison of classic BM25 against a small
learned sparse retrieval model (a simplified, from-scratch stand-in for
SPLADE), evaluated zero-shot on held-out topic categories of the
Reuters-21578 news corpus.

This was built inside a sandboxed environment that blocked Hugging Face,
the BEIR dataset host, and AWS S3, so the original plan (a pretrained
SPLADE checkpoint evaluated on a real BEIR dataset) was not possible. The
substitutions made, and why, are documented in the final report
(`KeepCurrent_FinalReport.docx` / `.pdf`) in the Project Design and
Limitations sections. Every number in this repo was produced by actually
running this code, not copied from a paper.

## Repo contents

| File | Purpose |
|---|---|
| `data_prep.py` | Downloads Reuters-21578, builds the corpus and zero-shot train/eval query sets from category labels |
| `bm25_system.py` | Indexer + classic BM25 search agent (k1=1.5, b=0.75) |
| `sparse_system.py` | `MiniSplade`: a from-scratch bag-of-embeddings sparse model, trained with margin ranking loss + FLOPS sparsity regularization |
| `evaluate.py` | Manual nDCG@10 / Recall@100 / MRR@10 implementation and head-to-head comparison |
| `data/` | All generated artifacts: corpus, queries, trained index/model, and `summary.json` with the final numbers |
| `KeepCurrent_FinalReport.docx` / `.pdf` | The written report |
| `KeepCurrent_AnnotatedBibliography.docx` / `.pdf` | The earlier annotated bibliography this report was built from |

## Setup

```bash
pip install torch numpy nltk
```

(Everything else used is the Python standard library.)

## How to reproduce the results

```bash
python data_prep.py      # builds data/corpus.json, train_queries.json, eval_queries.json
python bm25_system.py    # builds data/bm25.idx, bm25_results.json, bm25_stats.json
python sparse_system.py  # trains the sparse model, saves sparse_model.pt, sparse_results.json, sparse_stats.json
python evaluate.py       # computes nDCG@10, Recall@100, MRR@10 for both systems -> data/summary.json
```

Each script is independent and re-reads its inputs from `data/`, so you can
re-run any later stage after editing an earlier one without starting over.

## Dataset

Reuters-21578 (ModApte split), fetched from the public NLTK data mirror at
`raw.githubusercontent.com/nltk/nltk_data`. Documents are split into 10
training categories (used only to mine training pairs) and 10 held-out
evaluation categories (used for zero-shot queries), so the sparse model
never sees the evaluation categories during training. Degenerate
dateline-only documents (no real article text) are filtered out in
`data_prep.py`.

## Key parameters

- BM25: `k1=1.5`, `b=0.75`
- MiniSplade: 128-dim mean `EmbeddingBag` -> linear projection to vocab size -> `log1p(relu(.))`, 25 training epochs, FLOPS regularization weight ramped from 0.05 to 2.0 across training
- Full numeric results: `data/summary.json`

## AI use disclosure

See the AI Tool Disclosure section at the end of the final report.
