# app.py
# Gradio interface for the lensing RAG pipeline.
# Loads the document and builds embeddings once at startup,
# then answers questions on demand.

import gradio as gr
from dotenv import load_dotenv

from chunker import load_and_chunk
from embedder import load_model, embed_chunks
from retriever import retrieve
from generator import generate_answer

load_dotenv()

# build the index once at startup
print("Loading document and building embeddings...")
chunks = load_and_chunk("main.tex", chunk_size=200, overlap=40)
model = load_model()
embeddings, texts, indices = embed_chunks(chunks, model)
print(f"Ready. {len(chunks)} chunks indexed.")


def answer_query(query):
    """Run the full RAG pipeline for a user query."""
    if not query.strip():
        return "Please enter a question.", ""

    # retrieve top 3 chunks
    results = retrieve(query, model, embeddings, texts, top_k=3)

    # generate answer
    answer = generate_answer(query, results)

    # format the retrieved chunks for display
    chunks_display = ""
    for i, (score, chunk) in enumerate(results):
        chunks_display += f"--- Chunk {i+1} (score: {score:.3f}) ---\n"
        chunks_display += chunk[:300] + "...\n\n"

    return answer, chunks_display


# build the interface
with gr.Blocks(title="Lensing RAG") as demo:
    gr.Markdown("# Weak Lensing Research Assistant")
    gr.Markdown("Ask questions about the weak gravitational lensing forward model paper.")

    with gr.Row():
        with gr.Column(scale=2):
            query_box = gr.Textbox(
                label="Your question",
                placeholder="e.g. what is the S8 tension?",
                lines=2
            )
            submit_btn = gr.Button("Ask", variant="primary")
            answer_box = gr.Textbox(
                label="Answer",
                lines=10,
                interactive=False
            )

        with gr.Column(scale=1):
            chunks_box = gr.Textbox(
                label="Retrieved chunks",
                lines=20,
                interactive=False
            )

    submit_btn.click(
        fn=answer_query,
        inputs=query_box,
        outputs=[answer_box, chunks_box]
    )

    # also trigger on Enter key
    query_box.submit(
        fn=answer_query,
        inputs=query_box,
        outputs=[answer_box, chunks_box]
    )

if __name__ == "__main__":
    demo.launch()