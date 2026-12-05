# retriever.py
# Given a query, find the most relevant chunks by cosine similarity.
# Uses hybrid scoring: semantic similarity + keyword overlap boost.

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
    """
    # ignore common words that add no signal
    stopwords = {"the", "a", "an", "is", "how", "what", "does", "do", "it",
                 "in", "of", "to", "and", "for", "that", "this", "are", "by"}

    query_words = [w.lower() for w in query.split() if w.lower() not in stopwords]

    scores = []
    for text in texts:
        text_lower = text.lower()
        hits = sum(1 for w in query_words if w in text_lower)
        scores.append(hits / max(len(query_words), 1))

    scores = np.array(scores, dtype=float)

    # normalize to [0, 1] so it's on the same scale as cosine similarity
    if scores.max() > 0:
        scores = scores / scores.max()

    return scores


def retrieve(query, model, embeddings, texts, top_k=3, keyword_weight=0.3):
    """
    Find the top_k most relevant chunks for a query.
    Final score = (1 - keyword_weight) * semantic + keyword_weight * keyword.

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


if __name__ == "__main__":
    from chunker import load_and_chunk
    from embedder import load_model, embed_chunks

    chunks = load_and_chunk("main.tex", chunk_size=200, overlap=40)
    model = load_model()
    embeddings, texts, indices = embed_chunks(chunks, model)

    test_queries = [
        "what is the S8 tension?",
        "how does the Limber approximation work?",
        "what parameters affect xi_plus the most?",
    ]

    for query in test_queries:
        print(f"\nQuery: {query}")
        results = retrieve(query, model, embeddings, texts, top_k=2)
        for score, chunk in results:
            print(f"  Score: {score:.3f} | {chunk[:150]}...")