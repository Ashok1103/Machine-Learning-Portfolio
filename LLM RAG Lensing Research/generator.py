# generator.py
# Send retrieved chunks + user query to Claude and return the answer.

import os
import anthropic
from dotenv import load_dotenv

load_dotenv()

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

SYSTEM_PROMPT = """You are a research assistant answering questions about a 
weak gravitational lensing paper. You are given a set of retrieved excerpts 
from the paper as context.

Rules:
- Answer only from the provided context. Do not use outside knowledge.
- If the context does not contain enough information to answer, say so clearly.
- Be concise and precise. This is a physics paper so use the correct terminology.
- If the context contains relevant equations or numbers, include them in your answer.
"""


def generate_answer(query, retrieved_chunks):
    """
    Call Claude with the retrieved chunks as context and return the answer.

    Args:
        query:            the user's question string
        retrieved_chunks: list of (score, chunk_text) tuples from retrieve()

    Returns:
        answer string from Claude
    """
    # format the retrieved chunks into a readable context block
    context_parts = []
    for i, (score, chunk) in enumerate(retrieved_chunks):
        context_parts.append(f"[Excerpt {i+1} | relevance: {score:.2f}]\n{chunk}")
    context = "\n\n".join(context_parts)

    user_message = f"""Here are the most relevant excerpts from the paper:

{context}

Question: {query}"""

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        messages=[
            {"role": "user", "content": user_message}
        ]
    )

    return response.content[0].text


if __name__ == "__main__":
    from chunker import load_and_chunk
    from embedder import load_model, embed_chunks
    from retriever import retrieve

    chunks = load_and_chunk("main.tex", chunk_size=200, overlap=40)
    model = load_model()
    embeddings, texts, indices = embed_chunks(chunks, model)

    test_queries = [
        "what is the S8 tension?",
        "what parameters affect xi_plus the most?",
    ]

    for query in test_queries:
        print(f"\nQuestion: {query}")
        results = retrieve(query, model, embeddings, texts, top_k=3)
        answer = generate_answer(query, results)
        print(f"Answer: {answer}")
        print("-" * 60)