# bm25_retriever.py
# BM25 keyword retrieval baseline, using the rank_bm25 package.
# This is the keyword-search counterpart to the cosine similarity
# search in retriever.py.

import numpy as np
from rank_bm25 import BM25Okapi


def build_bm25_index(texts):
    """
    Tokenize chunk texts (lowercased, whitespace split) and build a
    BM25Okapi index over them. Call this once at startup, same as
    the embedding matrix.
    """
    tokenized_chunks = [t.lower().split() for t in texts]
    return BM25Okapi(tokenized_chunks)


def bm25_scores(query, bm25):
    """
    Score every chunk against a query using BM25.
    Returns a 1D numpy array of raw BM25 scores. These are unbounded
    (not in [0, 1]), so normalize before combining with cosine similarity.
    """
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    return np.array(scores, dtype=float)


def normalize_scores(scores):
    """
    Min-max normalize scores into [0, 1] so BM25 scores can be combined
    with cosine similarities on the same scale.
    """
    scores = np.array(scores, dtype=float)
    lo, hi = scores.min(), scores.max()
    if hi - lo < 1e-12:
        # all scores identical (e.g. query has no matching terms at all)
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


if __name__ == "__main__":
    from chunker import load_and_chunk

    chunks = load_and_chunk("main.tex", chunk_size=90, overlap=20)
    texts = [text for idx, text in chunks]

    bm25 = build_bm25_index(texts)

    test_queries = [
        "what is the S8 tension?",
        "how does the Limber approximation work?",
    ]

    for query in test_queries:
        print(f"\nQuery: {query}")
        raw = bm25_scores(query, bm25)
        norm = normalize_scores(raw)
        top3 = np.argsort(norm)[::-1][:3]
        for i in top3:
            print(f"  chunk {i} | score {norm[i]:.3f} | {texts[i][:100]}...")