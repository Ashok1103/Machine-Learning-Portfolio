# Weak Lensing RAG Pipeline

A retrieval-augmented generation (RAG) app built from scratch to answer questions about my weak gravitational lensing research paper.

## What it does

At startup the app chunks the LaTeX source of my lensing paper, embeds each chunk using a local sentence-transformer model, and stores the vectors in memory. When you ask a question, it embeds the query, retrieves the most relevant chunks by cosine similarity, and sends them to Claude as context to generate a grounded answer.

## Stack

- Anthropic API (claude-sonnet-4-6) for answer generation
- sentence-transformers (all-MiniLM-L6-v2) for local embeddings
- numpy for cosine similarity search
- Gradio for the web interface
- No LangChain, no LlamaIndex, no vector database -- everything built from scratch

## Project structure

    app.py           Gradio interface, ties everything together
    chunker.py       LaTeX stripping and overlapping word chunking
    embedder.py      loads sentence-transformer, embeds chunks and queries
    retriever.py     hybrid cosine + keyword scoring to find relevant chunks
    generator.py     calls Anthropic API with retrieved context
    main.tex         the source document being queried
    requirements.txt
    .env.example     copy to .env and add your API key

## How to run

1. Clone the repo
2. Install dependencies

        pip install -r requirements.txt

3. Rename .env.example to .env and add your Anthropic API key

        ANTHROPIC_API_KEY=your-key-here

4. Run the app

        python app.py

5. Open http://127.0.0.1:7860 in your browser

## The paper

The corpus is my weak gravitational lensing forward model, built from scratch in numpy and scipy. It implements the Eisenstein-Hu transfer function, the Heath growth factor, the Limber approximation, and Hankel transforms to compute shear correlation functions. The model reproduces the S8 tension between Planck 2018 and KiDS-1000 at 3.8 sigma.

Full paper and figures: https://github.com/Ashok1103/Physics-Research-Portfolio
