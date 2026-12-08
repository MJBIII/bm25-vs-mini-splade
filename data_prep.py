"""
Build a BM25-vs-learned-sparse-retrieval test collection out of the real
Reuters-21578 corpus (downloaded from the nltk_data GitHub repo), using the
corpus's own human-assigned topic categories as relevance judgments.

Train categories are used ONLY to mine training pairs for the learned sparse
model. Eval categories are held out entirely during training, so evaluation
is zero-shot, the same way BEIR evaluates SPLADE and BM25 in the literature
this project cites.
"""
import os
import re
import json
import random

BASE = "/tmp/reuters_extract/reuters"
OUT_DIR = "/home/claude/kc_project/data"
os.makedirs(OUT_DIR, exist_ok=True)

random.seed(13)

TRAIN_CATS = ["trade", "ship", "wheat", "corn", "money-supply",
              "oilseed", "sugar", "coffee", "gnp", "bop"]

EVAL_CATS = ["crude", "grain", "interest", "money-fx", "gold",
             "veg-oil", "soybean", "nat-gas", "cocoa", "copper"]

EVAL_QUERY_TEXT = {
    "crude": "crude oil prices and the oil market",
    "grain": "grain production and the global grain market",
    "interest": "interest rate changes set by central banks",
    "money-fx": "foreign exchange markets and currency trading",
    "gold": "gold prices and the gold market",
    "veg-oil": "vegetable oil production and trade",
    "soybean": "soybean prices and the soybean market",
    "nat-gas": "natural gas prices and supply",
    "cocoa": "cocoa prices and the cocoa market",
    "copper": "copper prices and the copper market",
}

TRAIN_QUERY_TEXT = {
    "trade": "international trade and trade deficits",
    "ship": "shipping and maritime freight",
    "wheat": "wheat prices and the wheat harvest",
    "corn": "corn prices and the corn crop",
    "money-supply": "the money supply and monetary policy",
    "oilseed": "oilseed crops and oilseed prices",
    "sugar": "sugar prices and the sugar market",
    "coffee": "coffee prices and the coffee market",
    "gnp": "gross national product and economic growth",
    "bop": "the balance of payments",
}


def load_cats():
    cats = {}
    with open(os.path.join(BASE, "cats.txt")) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            docid, labels = parts[0], parts[1:]
            cats[docid] = labels
    return cats


def read_doc(relpath):
    path = os.path.join(BASE, relpath)
    with open(path, encoding="latin-1") as f:
        return f.read().strip()


def main():
    cats = load_cats()
    all_cats = set(TRAIN_CATS) | set(EVAL_CATS)

    # Collect positive doc ids for each of our 20 categories of interest.
    cat_to_docids = {c: [] for c in all_cats}
    for relpath, labels in cats.items():
        for c in labels:
            if c in cat_to_docids:
                cat_to_docids[c].append(relpath)

    relevant_docids = set()
    for c in all_cats:
        relevant_docids.update(cat_to_docids[c])

    # Distractor pool: docs that have NONE of our 20 categories of interest
    # (they may still carry other labels, e.g. earn/acq), used purely so the
    # corpus has plenty of non-relevant documents for every query.
    distractor_pool = [r for r, labels in cats.items()
                        if not (set(labels) & all_cats)]
    random.shuffle(distractor_pool)
    distractors = distractor_pool[:1800]

    corpus_ids = sorted(relevant_docids | set(distractors))
    random.shuffle(corpus_ids)

    print(f"relevant docs: {len(relevant_docids)}  "
          f"distractors: {len(distractors)}  "
          f"total corpus: {len(corpus_ids)}")

    corpus = {}
    for relpath in corpus_ids:
        text = read_doc(relpath)
        # Drop the small number of degenerate stub entries in this nltk_data
        # packaging of Reuters that contain nothing but a repeated dateline
        # (e.g. "26-FEB-1987\n  26-FEB-1987") and no real article text.
        if text and len(re.findall(r"[a-zA-Z]{2,}", text)) >= 15:
            corpus[relpath] = text

    with open(os.path.join(OUT_DIR, "corpus.json"), "w") as f:
        json.dump(corpus, f)

    # Training pairs source: for each train category, which corpus docs are
    # positive for it.
    train_pos = {c: [d for d in cat_to_docids[c] if d in corpus]
                 for c in TRAIN_CATS}
    eval_pos = {c: [d for d in cat_to_docids[c] if d in corpus]
                for c in EVAL_CATS}

    with open(os.path.join(OUT_DIR, "train_queries.json"), "w") as f:
        json.dump({"text": TRAIN_QUERY_TEXT, "positives": train_pos}, f)

    with open(os.path.join(OUT_DIR, "eval_queries.json"), "w") as f:
        json.dump({"text": EVAL_QUERY_TEXT, "positives": eval_pos}, f)

    for c in EVAL_CATS:
        print(f"  eval  {c:10s} {len(eval_pos[c]):4d} relevant docs")
    for c in TRAIN_CATS:
        print(f"  train {c:10s} {len(train_pos[c]):4d} relevant docs")


if __name__ == "__main__":
    main()
