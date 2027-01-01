# Weak Lensing RAG Pipeline

A retrieval-augmented generation (RAG) app built from scratch to answer questions about my weak gravitational lensing research paper.

## What it does

At startup the app chunks the LaTeX source of my lensing paper, embeds each chunk using a local sentence-transformer model, and stores the vectors in memory. When you ask a question, it embeds the query, retrieves the most relevant chunks by cosine similarity, and sends them to Claude as context to generate a grounded answer.

## Stack

- Anthropic API (claude-sonnet-4-6) for answer generation
- sentence-transformers (all-MiniLM-L6-v2) for local embeddings
- rank_bm25 for keyword search, combined with cosine similarity into a hybrid retriever
- numpy for cosine similarity search
- Gradio for the web interface
- No LangChain, no LlamaIndex, no vector database -- everything built from scratch

## Project structure

    app.py                              Gradio interface, ties everything together
    chunker.py                          LaTeX stripping and overlapping word chunking
    embedder.py                         loads sentence-transformer, embeds chunks and queries
    bm25_retriever.py                   BM25 keyword retrieval baseline
    retriever.py                        cosine, BM25, and hybrid retrieval
    generator.py                        calls Anthropic API with retrieved context
    main.tex                            the source document being queried
    qa_dataset.json                     35-question evaluation set with reference answers and source chunks
    recall_eval.py                      computes recall@1 and recall@3 across retrieval methods
    judge_eval.py                       LLM-judge faithfulness evaluation
    eval_details.json                   per-question retrieval results from recall_eval.py
    faithfulness_results_hybrid.json    per-question faithfulness judgments from judge_eval.py
    requirements.txt
    .env.example                        copy to .env and add your API key

## How to run

1. Clone the repo
2. Install dependencies

        pip install -r requirements.txt

3. Rename .env.example to .env and add your Anthropic API key

        ANTHROPIC_API_KEY=your-key-here

4. Run the app

        python app.py

5. Open http://127.0.0.1:7860 in your browser

To reproduce the evaluation numbers below:

        python recall_eval.py
        python judge_eval.py

## Evaluation

To go beyond a working demo, I built a small evaluation harness measuring retrieval accuracy and answer faithfulness, rather than just checking that answers look reasonable.

### QA dataset

35 question-answer pairs, each with a reference answer and the index (or indices) of the paper chunk(s) that answer is grounded in. I drafted these directly from the paper's content after chunking (not from the raw LaTeX), so the source chunk labels line up exactly with what the retrieval system actually indexes. Split by difficulty: 12 easy (a fact stated directly in one chunk), 13 medium (the same facts, phrased differently from the paper's wording), and 10 hard (requires combining two separately-stated facts into one answer). Five of the hard questions are explicitly flagged as two-chunk questions, where recall is scored both as "either chunk retrieved" and, separately, "both chunks retrieved." No single chunk backs more than 3 of the 35 questions, so no one easy chunk can inflate the recall numbers.

### Retrieval: recall@1 and recall@3

Three retrieval methods were compared: cosine similarity over sentence-transformer embeddings, BM25 keyword search, and a hybrid combining both (cosine weighted 0.7, BM25 weighted 0.3, after min-max normalizing BM25 scores to [0, 1]). Hybrid scores highest: recall@1 of 0.571 and recall@3 of 0.800, compared to 0.543 / 0.686 for cosine alone and 0.486 / 0.714 for BM25 alone. It also does best on the hardest test: of the 5 questions that genuinely require two different chunks, hybrid retrieves both chunks in the top 3 for 60% of them (cosine also 60%, BM25 only 40%).

One counterintuitive result worth naming rather than hiding: on the medium-difficulty (paraphrased) questions, BM25 actually outperforms cosine (0.769 vs 0.538 recall@3). The paper is short and jargon-dense, so even a paraphrased question still shares distinctive technical terms (Omega_m, S8, Limber, sigma_8) with the correct chunk, which plays to BM25's strength. Semantic embeddings don't have an obvious edge in a small, 27-chunk corpus where there's limited contrastive signal between similar-but-wrong chunks and the right one. Hybrid still comes out ahead overall by combining both signals.

### Faithfulness (LLM judge)

Rather than scoring answer quality, a second Claude call judges each generated answer purely for groundedness: does every claim trace back to the retrieved chunks, independent of whether the claim happens to be true in general physics. The judge was applied to the hybrid pipeline (the method actually shipped in app.py), across all 35 questions: 24 (68.6%) fully grounded, 11 (31.4%) partially grounded, 0 ungrounded.

Zero answers were ungrounded or contradicted the retrieved context. But roughly a third added something not explicitly stated in the chunks. Spot-checking the judge's reasoning on several of these showed it wasn't nitpicking: the two most instructive cases both share the same pattern. The retrieved chunks state two facts separately but never state the combination; the model then bridges that gap using its own background knowledge instead of flagging that the connection isn't explicit in the source. For example, one answer combined the power spectrum normalization formula and the growth factor definition into the standard relation P(k,z) = D^2(z)P(k,0), which is physically correct but never written that way in the retrieved text.

This is a different and more interesting failure mode than hallucination: the system isn't inventing facts, it's doing legitimate synthesis across retrieved chunks without flagging that the synthesis step itself isn't sourced. For a research-assistant tool, that's worth knowing, since a user skimming an answer might assume every sentence is a direct paper quote when some are the model's own (correct) inference.

### What this means for the retrieval design

Hybrid scored highest on every metric reported, though at recall@1 its lead over cosine is a single question out of 35, so the clearest benefit is at recall@3 (0.800 vs 0.686 and 0.714). The main limitation isn't retrieval accuracy, it's that even correctly retrieved chunks sometimes require the generator to connect them itself, and roughly a third of the time it does so silently rather than noting the connection isn't directly quoted.

### Limitations

- The evaluation set is small. With 35 questions, one question is worth about 0.03 recall, and each difficulty group has only 10 to 13 questions, so small gaps (including hybrid vs cosine at recall@1) are not statistically meaningful.
- I wrote the questions myself, after chunking, for a single 27-chunk paper that I also wrote. That makes the set easier and less independent than questions from a third party.
- The faithfulness judge is a Claude model grading a Claude model's answers, and I did not validate its scores against human labels beyond spot-checking.
- Results are for one short, jargon-dense document. They say nothing about larger corpora, where semantic embeddings may do better relative to BM25.

## The paper

The corpus is my weak gravitational lensing forward model, built from scratch in numpy and scipy. It implements the Eisenstein-Hu transfer function, the Heath growth factor, the Limber approximation, and Hankel transforms to compute shear correlation functions. The model compares published S8 constraints from Planck 2018 and KiDS-1000, a tension of about 3 sigma.

Full paper and figures: https://github.com/Ashok1103/Physics-Research-Portfolio
