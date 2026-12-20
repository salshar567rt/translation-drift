"""
translation-drift: measure how far different English translations of the same
Urdu poem drift from each other (and from the original), line by line.

Data layout (line-aligned: line N of every file is the same couplet/verse):
    data/poems/<poem_name>/original.txt
    data/poems/<poem_name>/<translator_name>.txt   (two or more of these)

Run:
    python src/drift.py --data data/poems --backend labse
    python src/drift.py --data data/demo_weather --backend tfidf   # quick test
"""
import argparse
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------- loading ----------

def read_lines(path):
    return [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def load_poems(root):
    """Return {poem_name: {version_name: [lines]}}; checks that files are line-aligned."""
    root = Path(root)
    # allow pointing directly at a single poem folder
    folders = [root] if (root / "original.txt").exists() else sorted(p for p in root.iterdir() if p.is_dir())
    poems = {}
    for folder in folders:
        texts = {f.stem: read_lines(f) for f in sorted(folder.glob("*.txt"))}
        if "original" not in texts:
            raise ValueError(f"{folder} has no original.txt")
        if len(texts) < 3:
            raise ValueError(f"{folder} needs original.txt plus at least 2 translations")
        n = len(texts["original"])
        for name, lines in texts.items():
            if len(lines) != n:
                raise ValueError(f"{folder.name}/{name}.txt has {len(lines)} lines, original has {n}. Files must be line-aligned.")
        poems[folder.name] = texts
    if not poems:
        raise ValueError(f"No poem folders found in {root}")
    return poems


# ---------- embedding ----------

class Embedder:
    def __init__(self, backend):
        self.backend = backend
        self.cross_lingual = backend != "tfidf"
        if backend == "labse":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("sentence-transformers/LaBSE")
        elif backend == "minilm":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        elif backend != "tfidf":
            raise ValueError("backend must be labse, minilm or tfidf")

    def embed(self, texts):
        if self.backend == "tfidf":  # crude word-overlap baseline, English-only
            from sklearn.feature_extraction.text import TfidfVectorizer
            m = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit_transform(texts).toarray()
        else:
            m = self.model.encode(texts, show_progress_bar=False)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.clip(norms, 1e-9, None)


# ---------- analysis ----------

def analyse(poems, embedder):
    rows = []
    for poem, texts in poems.items():
        names = list(texts)
        flat = [(n, i, t) for n in names for i, t in enumerate(texts[n])]
        vecs = embedder.embed([t for _, _, t in flat])
        vec = {(n, i): v for (n, i, _), v in zip(flat, vecs)}
        translators = [n for n in names if n != "original"]
        for i in range(len(texts["original"])):
            for tr in translators:
                others = [o for o in translators if o != tr]
                sim_others = np.mean([vec[(tr, i)] @ vec[(o, i)] for o in others])
                sim_orig = vec[(tr, i)] @ vec[("original", i)] if embedder.cross_lingual else np.nan
                rows.append(dict(poem=poem, line=i + 1, translator=tr,
                                 sim_to_other_translations=float(sim_others),
                                 sim_to_original=float(sim_orig),
                                 original=texts["original"][i], translation=texts[tr][i]))
    return pd.DataFrame(rows)


def line_disagreement(df):
    """Per line: 1 - mean pairwise similarity among translators (higher = translators disagree more)."""
    g = df.groupby(["poem", "line"])["sim_to_other_translations"].mean().reset_index()
    g["disagreement"] = 1 - g["sim_to_other_translations"]
    return g.sort_values("disagreement", ascending=False)


def write_outputs(df, outdir, top_k, meta_path=None):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "per_line.csv", index=False, encoding="utf-8-sig")

    summary = df.groupby(["poem", "translator"])[["sim_to_other_translations", "sim_to_original"]].mean().round(3)
    summary.to_csv(outdir / "summary.csv", encoding="utf-8-sig")

    dis = line_disagreement(df)
    dis.to_csv(outdir / "line_disagreement.csv", index=False)

    # optional: compare translation forms (e.g. rhymed vs literal) using data/translation_meta.csv
    if meta_path and Path(meta_path).exists():
        meta = pd.read_csv(meta_path)
        merged = df.merge(meta, on=["poem", "translator"], how="left")
        by_form = merged.groupby("form")[["sim_to_other_translations", "sim_to_original"]].agg(["mean", "count"]).round(3)
        by_form.to_csv(outdir / "summary_by_form.csv")
        print("\nBy translation form:\n", by_form)

    # side-by-side file for close reading: the lines translators disagree on most
    with open(outdir / "close_reading_candidates.md", "w", encoding="utf-8") as f:
        f.write("# Lines where translations disagree most (pick 1-2 to close-read by hand)\n\n")
        for _, r in dis.head(top_k).iterrows():
            sub = df[(df.poem == r.poem) & (df.line == r.line)]
            f.write(f"## {r.poem}, line {int(r.line)}  (disagreement {r.disagreement:.3f})\n\n")
            f.write(f"**Original:** {sub.iloc[0].original}\n\n")
            for _, s in sub.iterrows():
                f.write(f"- **{s.translator}:** {s.translation}\n")
            f.write("\n")

    # figure 1: how close each translator is to the others, per poem
    piv = summary["sim_to_other_translations"].unstack("translator")
    ax = piv.plot(kind="bar", figsize=(8, 4.5))
    ax.set_ylabel("Mean similarity to other translations")
    ax.set_title("Which translations stay closest to the consensus?")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(outdir / "fig_consensus.png", dpi=160)
    plt.close()

    # figure 2: distribution of line-level disagreement
    plt.figure(figsize=(6, 4))
    plt.hist(dis["disagreement"], bins=15)
    plt.xlabel("Line-level disagreement (1 - mean similarity)")
    plt.ylabel("Number of lines")
    plt.title("How much do translators diverge, line by line?")
    plt.tight_layout()
    plt.savefig(outdir / "fig_disagreement_hist.png", dpi=160)
    plt.close()

    return summary, dis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/poems")
    ap.add_argument("--backend", default="labse", choices=["labse", "minilm", "tfidf"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--meta", default="data/translation_meta.csv")
    a = ap.parse_args()

    poems = load_poems(a.data)
    emb = Embedder(a.backend)
    df = analyse(poems, emb)
    summary, dis = write_outputs(df, a.out, a.top, a.meta)
    print(summary)
    print("\nMost contested lines:")
    print(dis.head(5).to_string(index=False))
    print(f"\nWrote results to {a.out}/")


if __name__ == "__main__":
    main()
