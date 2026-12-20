# recall_eval.py
# Compute recall@1 and recall@3 for cosine-only, BM25-only, and hybrid
# retrieval against the QA dataset in qa_dataset.json.

import json

from chunker import load_and_chunk
from embedder import load_model, embed_chunks
from bm25_retriever import build_bm25_index
from retriever import retrieve_with_indices

MODES = ["cosine", "bm25", "hybrid"]
TOP_K = 3  # retrieve top 3; recall@1 just looks at the first result


def load_qa(path="qa_dataset.json"):
    with open(path, "r") as f:
        return json.load(f)


def is_hit(retrieved_indices, source_chunks, k):
    """True if ANY of the question's source chunks is in the top-k retrieved."""
    top_k_indices = set(retrieved_indices[:k])
    return any(idx in top_k_indices for idx in source_chunks)


def all_hit(retrieved_indices, source_chunks, k):
    """True if ALL of the question's source chunks are in the top-k retrieved."""
    top_k_indices = set(retrieved_indices[:k])
    return all(idx in top_k_indices for idx in source_chunks)


def run_eval():
    chunks = load_and_chunk("main.tex", chunk_size=90, overlap=20)
    model = load_model()
    embeddings, texts, indices = embed_chunks(chunks, model)
    bm25 = build_bm25_index(texts)

    qa = load_qa()
    n = len(qa)

    recall1 = {mode: 0 for mode in MODES}
    recall3 = {mode: 0 for mode in MODES}

    flagged = [q for q in qa if q["all_chunks_flag"]]
    all_hit3 = {mode: 0 for mode in MODES}

    # per-question detail, useful for the "where retrieval fails" writeup
    details = []

    for q in qa:
        source_chunks = q["source_chunks"]
        row = {"id": q["id"], "difficulty": q["difficulty"], "question": q["question"]}

        for mode in MODES:
            results = retrieve_with_indices(
                q["question"], model, embeddings, texts,
                bm25=bm25, top_k=TOP_K, mode=mode,
            )
            retrieved_indices = [idx for score, idx, text in results]

            hit1 = is_hit(retrieved_indices, source_chunks, k=1)
            hit3 = is_hit(retrieved_indices, source_chunks, k=3)

            if hit1:
                recall1[mode] += 1
            if hit3:
                recall3[mode] += 1
            if q["all_chunks_flag"] and all_hit(retrieved_indices, source_chunks, k=3):
                all_hit3[mode] += 1

            row[f"{mode}_top3"] = retrieved_indices
            row[f"{mode}_hit@1"] = hit1
            row[f"{mode}_hit@3"] = hit3

        details.append(row)

    print(f"Evaluated {n} questions ({len(flagged)} flagged as multi-chunk)\n")
    print(f"{'Method':<10} {'Recall@1':<12} {'Recall@3':<12}")
    for mode in MODES:
        r1 = recall1[mode] / n
        r3 = recall3[mode] / n
        print(f"{mode:<10} {r1:<12.3f} {r3:<12.3f}")

    print(f"\nAll-chunks-in-top-3 rate, flagged multi-chunk questions only (n={len(flagged)}):")
    for mode in MODES:
        rate = all_hit3[mode] / len(flagged) if flagged else 0.0
        print(f"  {mode:<10} {rate:.3f}")

    # break down recall@3 by difficulty, useful for the README discussion
    print("\nRecall@3 by difficulty:")
    for difficulty in ["easy", "medium", "hard"]:
        subset = [q for q in qa if q["difficulty"] == difficulty]
        print(f"  {difficulty} (n={len(subset)}):")
        for mode in MODES:
            hits = sum(
                1 for q in subset
                for row in details
                if row["id"] == q["id"] and row[f"{mode}_hit@3"]
            )
            print(f"    {mode:<8} {hits}/{len(subset)} = {hits/len(subset):.3f}")

    with open("eval_details.json", "w") as f:
        json.dump(details, f, indent=2)
    print("\nPer-question detail written to eval_details.json")

    return recall1, recall3, all_hit3, details


if __name__ == "__main__":
    run_eval()