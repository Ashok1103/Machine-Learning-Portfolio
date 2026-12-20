# chunker.py
# Load a LaTeX file, strip markup, and split into overlapping word chunks.

import re


def clean_math(math_text):
    """
    Convert the inside of a $...$ block into readable text instead of
    deleting it. Keeps numbers, variable names, and common symbols so
    facts like "S_8 = 0.831" survive as "S_8 = 0.831" in the chunk text.
    """
    t = math_text

    # common symbols -> words/ascii
    t = re.sub(r"\\pm", " +/- ", t)
    t = re.sub(r"\\sim", " ~", t)
    t = re.sub(r"\\approx", " ~", t)
    t = re.sub(r"\\gg", " >> ", t)
    t = re.sub(r"\\ll", " << ", t)
    t = re.sub(r"\\lesssim", " <~ ", t)
    t = re.sub(r"\\gtrsim", " >~ ", t)
    t = re.sub(r"\\propto", " is proportional to ", t)
    t = re.sub(r"\\equiv", " = ", t)
    t = re.sub(r"\\times", " x ", t)
    t = re.sub(r"\\cdot", " . ", t)
    t = re.sub(r"\\infty", "infinity", t)
    t = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\text\{([^}]*)\}", r"\1", t)

    # greek letters commonly used as variable names -> keep as readable words
    greek = {
        "Omega": "Omega", "sigma": "sigma", "Sigma": "Sigma", "ell": "ell",
        "chi": "chi", "Lambda": "Lambda", "alpha": "alpha", "beta": "beta",
        "delta": "delta", "kappa": "kappa", "theta": "theta",
    }
    for name, word in greek.items():
        t = re.sub(rf"\\{name}", word, t)

    # drop any remaining backslash-commands but keep what follows
    t = re.sub(r"\\[a-zA-Z]+", "", t)

    # subscripts/superscripts: _8 or ^2 -> _8 / ^2 as plain text (keep digit/letter)
    t = re.sub(r"[_^]\{([^}]*)\}", r"_\1", t)
    t = re.sub(r"[_^]", "_", t)

    # drop braces left over
    t = re.sub(r"[{}]", "", t)

    t = re.sub(r"\s+", " ", t).strip()
    return t


def strip_latex(raw_text):
    """Remove LaTeX commands and environments, leaving readable prose."""
    text = raw_text

    doc_start = text.find(r"\begin{document}")
    if doc_start != -1:
        text = text[doc_start:]

    text = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", "", text, flags=re.DOTALL)

    # equations: keep readable text instead of dropping, since results often
    # live only in equation blocks
    text = re.sub(
        r"\\begin\{equation\}(.*?)\\end\{equation\}",
        lambda m: " " + clean_math(m.group(1)) + " ",
        text, flags=re.DOTALL,
    )
    text = re.sub(
        r"\\begin\{align\}(.*?)\\end\{align\}",
        lambda m: " " + clean_math(m.group(1)) + " ",
        text, flags=re.DOTALL,
    )
    text = re.sub(
        r"\$\$(.*?)\$\$",
        lambda m: " " + clean_math(m.group(1)) + " ",
        text, flags=re.DOTALL,
    )

    # inline math: clean instead of delete
    text = re.sub(r"\$([^$\n]+)\$", lambda m: " " + clean_math(m.group(1)) + " ", text)

    text = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", "", text, flags=re.DOTALL)

    text = re.sub(r"\\(section|subsection|textbf|textit|emph)\*?\{([^}]*)\}", r"\2", text)
    text = re.sub(r"\\(citep|citet|cite)\*?\{([^}]*)\}", r"(\2)", text)
    text = re.sub(r"\\texttt\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\url\{([^}]*)\}", r"\1", text)

    text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?\{[^}]*\}", " ", text)
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)

    text = re.sub(r"[{}%~]", " ", text)
    text = re.sub(r"={3,}", " ", text)
    text = re.sub(r"\\(?=\s|$)", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def chunk_text(text, chunk_size=90, overlap=20):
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


def load_and_chunk(filepath, chunk_size=90, overlap=20):
    with open(filepath, "r") as f:
        raw = f.read()
    text = strip_latex(raw)
    return chunk_text(text, chunk_size=chunk_size, overlap=overlap)


if __name__ == "__main__":
    chunks = load_and_chunk("main.tex", chunk_size=90, overlap=20)
    print(f"Number of chunks: {len(chunks)}\n")
    for idx, text in chunks:
        print(f"--- Chunk {idx} ---")
        print(text)
        print()