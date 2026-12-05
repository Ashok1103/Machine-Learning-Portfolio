# chunker.py
# Load a LaTeX file, strip markup, and split into overlapping word chunks.

import re


def strip_latex(raw_text):
    """Remove LaTeX commands and environments, leaving readable prose."""
    text = raw_text

    # start after \begin{document}
    doc_start = text.find(r"\begin{document}")
    if doc_start != -1:
        text = text[doc_start:]

    # drop figure environments (captions are repetitive noise)
    text = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", "", text, flags=re.DOTALL)

    # remove equations entirely, keep surrounding prose
    text = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " ", text, flags=re.DOTALL)
    text = re.sub(r"\\begin\{align\}.*?\\end\{align\}", " ", text, flags=re.DOTALL)
    text = re.sub(r"\$\$.*?\$\$", " ", text, flags=re.DOTALL)

    # remove inline math entirely
    text = re.sub(r"\$[^$\n]+\$", "", text)

    # catch any leftover dollar signs and content between them
    text = re.sub(r"\$[^$]*\$", "", text)

    # remove lone dollar signs
    text = re.sub(r"\$", "", text)

    # drop bibliography
    text = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", "", text, flags=re.DOTALL)

    # keep readable content from common commands
    text = re.sub(r"\\(section|subsection|textbf|textit|emph)\*?\{([^}]*)\}", r"\2", text)
    text = re.sub(r"\\(citep|citet|cite)\*?\{([^}]*)\}", r"(\2)", text)
    text = re.sub(r"\\texttt\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\url\{([^}]*)\}", r"\1", text)

    # drop remaining LaTeX commands
    text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?\{[^}]*\}", " ", text)
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)

    # clean up punctuation and whitespace
    text = re.sub(r"[{}%~]", " ", text)
    text = re.sub(r"={3,}", " ", text)

    # remove backslash artifacts
    text = re.sub(r"\\(?=\s|$)", "", text)

    # remove superscript and subscript markers
    text = re.sub(r"[_^]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


def chunk_text(text, chunk_size=150, overlap=30):
    """
    Split text into overlapping chunks of roughly chunk_size words.

    Args:
        text:       cleaned text string
        chunk_size: target number of words per chunk
        overlap:    number of words shared between consecutive chunks

    Returns:
        list of (chunk_index, chunk_text) tuples
    """
    words = text.split()
    chunks = []
    step = chunk_size - overlap

    start = 0
    idx = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append((idx, chunk))
        idx += 1
        start += step

    return chunks


def load_and_chunk(filepath, chunk_size=200, overlap=40):
    """Load a .tex file, strip LaTeX, and return chunks."""
    with open(filepath, "r") as f:
        raw = f.read()
    text = strip_latex(raw)
    return chunk_text(text, chunk_size=chunk_size, overlap=overlap)


if __name__ == "__main__":
    chunks = load_and_chunk("main.tex", chunk_size=200, overlap=40)
    print(f"Number of chunks: {len(chunks)}")
    print(f"\n--- Chunk 0 ---")
    print(chunks[0][1])
    print(f"\n--- Chunk 5 ---")
    print(chunks[5][1])