# embedder.py
# Embed text chunks using a local sentence-transformers model.
# The model downloads once (~90MB) and is cached automatically.

import numpy as np
from sentence_transformers import SentenceTransformer

# this model is small, fast, and good enough for retrieval
MODEL_NAME = "all-MiniLM-L6-v2"


def load_model():
    """Load the embedding model. First call downloads it, after that it's cached."""
    return SentenceTransformer(MODEL_NAME)


def embed_chunks(chunks, model):
    """
    Embed a list of (index, text) chunk tuples.

    Returns:
        embeddings: numpy array of shape (num_chunks, embedding_dim)
        texts:      list of chunk strings in the same order
        indices:    list of chunk indices in the same order
    """
    indices = [idx for idx, text in chunks]
    texts = [text for idx, text in chunks]

    # encode all chunks at once, batch_size controls memory use
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True)
    embeddings = np.array(embeddings)

    return embeddings, texts, indices


def embed_query(query, model):
    """Embed a single query string. Returns a 1D numpy array."""
    return model.encode([query])[0]


if __name__ == "__main__":
    from chunker import load_and_chunk

    chunks = load_and_chunk("main.tex")
    print(f"Loaded {len(chunks)} chunks")

    model = load_model()
    embeddings, texts, indices = embed_chunks(chunks, model)

    print(f"Embedding matrix shape: {embeddings.shape}")
    print(f"Each chunk is a vector of {embeddings.shape[1]} numbers")