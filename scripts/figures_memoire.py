"""Figures descriptives du corpus pour le mémoire (reports/figures/donnees_*.png).

Usage : .venv/bin/python scripts/figures_memoire.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detector.config import FIGURES_DIR  # noqa: E402
from detector.data import load_corpus  # noqa: E402

BLEU, ORANGE = "#2f5bd3", "#c2410c"


def main():
    df = load_corpus(1.0)
    df["n_mots"] = df["text"].str.split().str.len()

    # 1. Distribution des longueurs par classe
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bins = np.arange(0, 1300, 25)
    for lab, nom, c in [(0, "Humain", BLEU), (1, "IA", ORANGE)]:
        x = df.loc[df.label == lab, "n_mots"]
        ax.hist(x.clip(upper=1275), bins=bins, alpha=0.55, color=c,
                label=f"{nom} (n = {len(x):,} ; médiane {int(x.median())} mots)".replace(",", " "))
    ax.set_xlabel("Nombre de mots (textes de plus de 1 275 mots regroupés à droite)")
    ax.set_ylabel("Nombre de textes"), ax.legend(), ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "donnees_longueurs.png", dpi=170)

    # 2. Textes par source
    # une barre par source, colorée selon sa classe majoritaire (train_essays : 1 375 humains + 3 IA)
    sources = (df.groupby("source").agg(n=("label", "size"), label=("label", lambda s: s.mode()[0]))
                 .reset_index().sort_values("n"))
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(sources))
    ax.barh(y, sources.n, color=[BLEU if l == 0 else ORANGE for l in sources.label])
    ax.set_yticks(y, sources.source)
    for yi, n in zip(y, sources.n):
        ax.text(n * 1.08, yi, f"{n:,}".replace(",", " "), va="center", fontsize=8)
    ax.set_xscale("log"), ax.set_xlabel("Nombre de textes (échelle logarithmique)")
    ax.set_xlim(100, 80_000)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLEU), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
              labels=["Humain", "IA"], loc="lower right")
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "donnees_sources.png", dpi=170)
    print("Écrit : reports/figures/donnees_longueurs.png, donnees_sources.png")


if __name__ == "__main__":
    main()
