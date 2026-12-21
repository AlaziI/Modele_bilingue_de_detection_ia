"""Figures du volet francophone pour le mémoire (reports/figures/phase13_*.png, phase14_*.png).

Lit les rapports JSON des phases 12, 13 et 14 ; ne réentraîne rien.
Usage : .venv/bin/python scripts/figures_francais.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detector.config import FIGURES_DIR, REPORTS_DIR  # noqa: E402

BLEU, ORANGE, GRIS = "#2f5bd3", "#c2410c", "#64748b"
STYLES = {"synthese": "Synthèse", "formel": "Formel", "etudiant": "Étudiant", "reformulation": "Reformulation",
          "fidele": "Fidèle"}
GENERATEURS = {"claude": "Claude\nOpus 5.5", "ollama": "Llama 3.2\n3B"}


def lire(nom):
    chemin = REPORTS_DIR / nom
    return json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else None


def figure_phase13(p12, p13):
    vc = p13["validation_croisee"]
    styles = sorted(vc["par_style"], key=lambda k: -vc["par_style"][k])
    gens = sorted(vc["par_generateur"], key=lambda k: -vc["par_generateur"][k])
    noms = [STYLES.get(s, s) for s in styles] + [""] + [next(v for k, v in GENERATEURS.items() if k in g) for g in gens]
    valeurs = [vc["par_style"][s] for s in styles] + [np.nan] + [vc["par_generateur"][g] for g in gens]
    couleurs = [ORANGE if s == "fidele" else BLEU for s in styles] + [BLEU] + [BLEU] * len(gens)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(noms))
    ax.bar(x, valeurs, color=couleurs, width=0.65)
    for xi, v in zip(x, valeurs):
        if not np.isnan(v):
            ax.text(xi, v + 0.008, f"{v:.3f}".replace(".", ","), ha="center", fontsize=8)
    base = p13["ligne_de_base_superficielle"]
    fmt = lambda v: f"{v:.3f}".replace(".", ",")  # noqa: E731
    ax.axhline(vc["roc_auc"], color=BLEU, ls="-", lw=1, alpha=.6, label=f"détecteur français, global ({fmt(vc['roc_auc'])})")
    ax.axhline(base, color=GRIS, ls="--", lw=1.2, label=f"ligne de base « forme seule » ({fmt(base)})")
    ax.axhline(p12["global"]["roc_auc"], color=GRIS, ls=":", lw=1.4,
               label=f"détecteur anglais sur ces textes ({fmt(p12['global']['roc_auc'])})")
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    ax.set_xticks(x, noms, fontsize=9)
    ax.set_ylim(0.5, 1.03), ax.set_ylabel("ROC-AUC (validation croisée\npar thèse)")
    ax.text(2, -0.16, "par style de consigne", ha="center", fontsize=8, color=GRIS, transform=ax.get_xaxis_transform())
    ax.text(len(styles) + 1.5, -0.16, "par générateur", ha="center", fontsize=8, color=GRIS,
            transform=ax.get_xaxis_transform())
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "phase13_detecteur_fr.png", dpi=170)


def figure_phase14(p14):
    m = p14["modeles"]
    cles = [k for k in ("A", "C_demi", "C", "B") if k in m]
    noms = [m[k]["nom"].replace("bilingue ", "bilingue\n").replace(" seul", "\nseul") for k in cles]
    fr = [m[k]["francais"]["roc_auc"] for k in cles]
    fid = [m[k]["francais_style_fidele"] for k in cles]
    en = [m[k]["anglais_test_auc"] if m[k]["anglais_test_auc"] is not None else np.nan for k in cles]

    fig, ax = plt.subplots(figsize=(8, 3.8))
    x, w = np.arange(len(cles)), 0.26
    for dx, vals, c, nom in ((-w, fr, BLEU, "français (tous styles)"), (0, fid, ORANGE, "français, style « fidèle »"),
                             (w, en, GRIS, "anglais (test DAIGT)")):
        ax.bar(x + dx, vals, w, color=c, label=nom)
        for xi, v in zip(x + dx, vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.008, f"{v:.3f}".replace(".", ","), ha="center", fontsize=7)
    ax.set_xticks(x, noms, fontsize=9)
    ax.set_ylim(0.4, 1.06), ax.set_ylabel("ROC-AUC")
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "phase14_bilingue.png", dpi=170)


def main():
    p12, p13, p14 = lire("phase12_reference_fr.json"), lire("phase13_detecteur_fr.json"), lire("phase14_bilingue.json")
    figure_phase13(p12, p13)
    print("Écrit : reports/figures/phase13_detecteur_fr.png")
    if p14:
        figure_phase14(p14)
        print("Écrit : reports/figures/phase14_bilingue.png")


if __name__ == "__main__":
    main()
