# retriever.py
# Given a query, find the most relevant chunks.
#
# retrieve() is the original hybrid retrieval used by app.py: cosine
# similarity plus a naive keyword-overlap boost. Left unchanged so the
# live demo keeps working exactly as before.
#
# retrieve_with_indices() is new, added for the evaluation harness. It
# supports three retrieval modes (cosine-only, BM25-only, hybrid using
# BM25) and returns chunk indices alongside scores, since recall@k needs
# to know WHICH chunk came back, not just its text.

import numpy as np


def cosine_similarity(query_vec, chunk_matrix):
    """
    Compute cosine similarity between a query vector and all chunk vectors.

    query_vec:    1D array of shape (dim,)
    chunk_matrix: 2D array of shape (num_chunks, dim)

    Returns a 1D array of shape (num_chunks,) with similarities in [-1, 1].
    """
    query_norm = query_vec / np.linalg.norm(query_vec)
    chunk_norms = np.linalg.norm(chunk_matrix, axis=1, keepdims=True)
    chunk_normalized = chunk_matrix / chunk_norms
    similarities = chunk_normalized @ query_norm
    return similarities


def keyword_scores(query, texts):
    """
    For each chunk, count how many query words appear in it.
    Returns a normalized array of shape (num_chunks,).

    This is the original naive keyword scorer, kept for the live app.
    The evaluation harness uses BM25 instead (see bm25_retriever.py).
    """
    stopwords = {"the", "a", "an", "is", "how", "what", "does", "do", "it",
                 "in", "of", "to", "and", "for", "that", "this", "are", "by"}

    query_words = [w.lower() for w in query.split() if w.lower() not in stopwords]

    scores = []
    for text in texts:
        text_lower = text.lower()
        hits = sum(1 for w in query_words if w in text_lower)
        scores.append(hits / max(len(query_words), 1))

    scores = np.array(scores, dtype=float)

    if scores.max() > 0:
        scores = scores / scores.max()

    return scores


def retrieve(query, model, embeddings, texts, top_k=3, keyword_weight=0.3):
    """
    Original retrieval function used by the live app (app.py).
    Final score = (1 - keyword_weight) * cosine + keyword_weight * keyword_overlap.

    Returns a list of (score, chunk_text) tuples, sorted by score descending.
    """
    from embedder import embed_query

    query_vec = embed_query(query, model)
    semantic = cosine_similarity(query_vec, embeddings)
    keyword = keyword_scores(query, texts)

    combined = (1 - keyword_weight) * semantic + keyword_weight * keyword

    top_indices = np.argsort(combined)[::-1][:top_k]
    results = [(float(combined[i]), texts[i]) for i in top_indices]
    return results


def retrieve_with_indices(query, model, embeddings, texts, bm25=None, top_k=3,
                           mode="hybrid", keyword_weight=0.3):
    """
    Retrieval function for the evaluation harness. Supports three modes
    and returns chunk indices so recall@k can check them against the
    QA dataset's source_chunks.

    mode:
        "cosine" -> semantic similarity only
        "bm25"   -> BM25 keyword search only (rank_bm25)
        "hybrid" -> (1 - keyword_weight) * cosine + keyword_weight * BM25
                    (BM25 scores min-max normalized to [0, 1] first, so
                    they're on the same scale as cosine similarity)

    bm25 is a prebuilt index from bm25_retriever.build_bm25_index().
    Required for "bm25" and "hybrid" modes.

    Returns a list of (score, chunk_index, chunk_text) tuples, sorted
    by score descending.
    """
    from embedder import embed_query
    from bm25_retriever import bm25_scores, normalize_scores

    if mode == "cosine":
        query_vec = embed_query(query, model)
        scores = cosine_similarity(query_vec, embeddings)

    elif mode == "bm25":
        if bm25 is None:
            raise ValueError("bm25 index required for mode='bm25'")
        raw = bm25_scores(query, bm25)
        scores = normalize_scores(raw)

    elif mode == "hybrid":
        if bm25 is None:
            raise ValueError("bm25 index required for mode='hybrid'")
        query_vec = embed_query(query, model)
        cosine = cosine_similarity(query_vec, embeddings)
        raw_bm25 = bm25_scores(query, bm25)
        bm25_norm = normalize_scores(raw_bm25)
        scores = (1 - keyword_weight) * cosine + keyword_weight * bm25_norm

    else:
        raise ValueError(f"unknown mode: {mode!r} (use 'cosine', 'bm25', or 'hybrid')")

    top_indices = np.argsort(scores)[::-1][:top_k]
    results = [(float(scores[i]), int(i), texts[i]) for i in top_indices]
    return results


if __name__ == "__main__":
    from chunker import load_and_chunk
    from embedder import load_model, embed_chunks
    from bm25_retriever import build_bm25_index

    chunks = load_and_chunk("main.tex", chunk_size=90, overlap=20)
    model = load_model()
    embeddings, texts, indices = embed_chunks(chunks, model)
    bm25 = build_bm25_index(texts)

    test_queries = [
        "what is the S8 tension?",
        "how does the Limber approximation work?",
        "what parameters affect xi_plus the most?",
    ]

    for query in test_queries:
        print(f"\nQuery: {query}")
        for mode in ["cosine", "bm25", "hybrid"]:
            results = retrieve_with_indices(query, model, embeddings, texts,
                                             bm25=bm25, top_k=3, mode=mode)
            top_chunk_ids = [idx for score, idx, text in results]
            print(f"  {mode:<8} top-3 chunks: {top_chunk_ids}")