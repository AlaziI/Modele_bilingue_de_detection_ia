"""Phase 11 Robustesse du détecteur final à des modifications simples des textes.

Échantillon : 500 textes IA et 500 textes humains du jeu de test (graine 42), détecteur final (stacking).
Transformations, appliquées aux textes IA (peut-on échapper à la détection ?) puis aux textes humains
(un humain qui fait les mêmes modifications est-il accusé à tort ?) :

  - fautes de frappe : une proportion des mots reçoit une erreur (inversion, suppression, doublement
    ou remplacement d'une lettre) ;
  - fautes d'élève : règles déterministes imitant l'orthographe des essais humains du corpus
    (« dont », « alot », « would of », « i » minuscule, virgules supprimées…) ;
  - sans connecteurs : suppression des connecteurs de début de phrase typiques des LLM
    (« Additionally, », « Furthermore, », « In conclusion, »…) ;
  - texte mélangé : début d'un essai humain + fin d'un essai IA sur le même sujet, avec une part IA
    de 0 à 100 %.

Aucune paraphrase par un LLM (pas de modèle génératif disponible localement) : c'est une limite.
Usage : .venv/bin/python scripts/phase11_robustesse.py
"""
import json
import re
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detector.config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, SEED, get_config  # noqa: E402
from detector.data import load_corpus, stratified_split  # noqa: E402

N = 500
T0 = time.perf_counter()
CLAVIER = "qwertyuiopasdfghjklzxcvbnm"


def log(msg):
    print(f"[{time.perf_counter() - T0:6.1f} s] {msg}", flush=True)


# ---------- Transformations ----------
def fautes_frappe(texte: str, taux: float, rng) -> str:
    def abimer(mot):
        if len(mot) < 3 or not mot.isalpha() or rng.random() >= taux:
            return mot
        i = int(rng.integers(0, len(mot) - 1))
        op = rng.integers(0, 4)
        if op == 0:
            return mot[:i] + mot[i + 1] + mot[i] + mot[i + 2:]          # inversion
        if op == 1:
            return mot[:i] + mot[i + 1:]                                  # suppression
        if op == 2:
            return mot[:i] + mot[i] + mot[i:]                             # doublement
        return mot[:i] + CLAVIER[rng.integers(0, 26)] + mot[i + 1:]       # remplacement
    return re.sub(r"[A-Za-z]+", lambda m: abimer(m.group()), texte)


REGLES_ELEVE = [
    (r"\b(do|does|did|is|are|was|were|can|could|would|should|have|has)n't\b", r"\1nt"),
    (r"\b(it|that|there|what)'s\b", r"\1s"),
    (r"\bI'm\b", "im"), (r"\bI\b", "i"),
    (r"\ba lot\b", "alot"), (r"\b(would|could|should) have\b", r"\1 of"),
    (r"\btheir\b", "there"), (r"\byou're\b", "your"),
    (r"\bbecause\b", "becuase"), (r"\bdefinitely\b", "definately"),
]


def fautes_eleve(texte: str, rng) -> str:
    for motif, remplacement in REGLES_ELEVE:
        texte = re.sub(motif, remplacement, texte)
    # une virgule sur deux disparaît
    return re.sub(r",", lambda m: "," if rng.random() < 0.5 else "", texte)


CONNECTEURS = ["Additionally", "Furthermore", "Moreover", "In conclusion", "In addition", "Overall",
               "Ultimately", "However", "Firstly", "Secondly", "Lastly", "First and foremost",
               "Nevertheless", "Consequently", "Therefore", "Finally", "Ultimately", "In summary",
               "Furthermore", "Additionally", "On the other hand", "For example", "For instance"]
RE_CONNECTEURS = re.compile(r"(^|(?<=[.!?]\s)|(?<=\n))(" + "|".join(sorted(set(CONNECTEURS), key=len, reverse=True))
                            + r"),\s+(\w)")


def sans_connecteurs(texte: str, rng=None) -> str:
    return RE_CONNECTEURS.sub(lambda m: m.group(1) + m.group(3).upper(), texte)


def melanger(humain: str, ia: str, part_ia: float) -> str:
    """Début du texte humain + fin du texte IA ; part_ia = proportion de mots venant de l'IA."""
    h, a = re.split(r"(\s+)", humain), re.split(r"(\s+)", ia)   # mots aux indices pairs, espaces aux impairs
    n_h = round(len(h[::2]) * (1 - part_ia))
    n_a = round(len(a[::2]) * part_ia)
    debut = "".join(h[:2 * n_h]).rstrip()
    fin = "".join(a[len(a) - 2 * n_a + 1:]) if n_a else ""
    return (debut + "\n\n" + fin.lstrip()).strip()


# ---------- Expérience ----------
def main():
    det = joblib.load(MODELS_DIR / "detecteur_final.joblib")
    _, test = stratified_split(load_corpus(1.0), get_config("complet").test_size)
    ia = test[test.label == 1].sample(N, random_state=SEED)
    hum = test[test.label == 0].sample(N, random_state=SEED)
    log(f"{len(ia)} textes IA, {len(hum)} textes humains")

    def scores(textes):
        return det.stacking(det.probas_modeles(det.vectorizer.transform(list(textes))))

    conditions = {"original": lambda t, rng: t}
    conditions |= {f"fautes de frappe {int(r * 100)} %": (lambda t, rng, r=r: fautes_frappe(t, r, rng))
                   for r in (0.02, 0.05, 0.10, 0.20)}
    conditions |= {"fautes d'élève": fautes_eleve, "sans connecteurs": sans_connecteurs,
                   "fautes d'élève + sans connecteurs": lambda t, rng: fautes_eleve(sans_connecteurs(t), rng)}

    lignes = []
    for nom, f in conditions.items():
        rng = np.random.default_rng(SEED)
        p_ia = scores(f(t, rng) for t in ia.text)
        p_h = scores(f(t, rng) for t in hum.text)
        y = np.r_[np.ones(N), np.zeros(N)]
        lignes.append({"condition": nom,
                       "ia_detectes": float((p_ia >= det.seuil).mean()),
                       "humains_accuses": float((p_h >= det.seuil).mean()),
                       "p_ia_mediane_textes_ia": float(np.median(p_ia)),
                       "roc_auc": roc_auc_score(y, np.r_[p_ia, p_h])})
        log(f"{nom:36s} IA détectés {lignes[-1]['ia_detectes']:.1%}  humains accusés {lignes[-1]['humains_accuses']:.1%}"
            f"  AUC {lignes[-1]['roc_auc']:.4f}")

    # Textes mélangés : paires humain / IA sur le même sujet
    paires = []
    for _, a in ia.iterrows():
        cand = hum[hum.prompt_name == a.prompt_name]
        if len(cand):
            paires.append((cand.sample(1, random_state=len(paires)).text.iloc[0], a.text))
    melange = []
    for part in (0, 0.25, 0.5, 0.75, 1):
        p = scores(melanger(h, a, part) for h, a in paires)
        melange.append({"part_ia": part, "classes_ia": float((p >= det.seuil).mean()),
                        "p_ia_mediane": float(np.median(p)), "p_ia_moyenne": float(p.mean())})
        log(f"mélange {part:.0%} IA : {melange[-1]['classes_ia']:.1%} classés IA (médiane P = {np.median(p):.3f})")

    res = {"n_ia": N, "n_humains": N, "n_paires_melange": len(paires), "seuil": det.seuil,
           "transformations": lignes, "melange": melange,
           "exemple": {"original": ia.text.iloc[0][:600],
                       "fautes_eleve_sans_connecteurs": fautes_eleve(sans_connecteurs(ia.text.iloc[0]),
                                                                     np.random.default_rng(SEED))[:600]}}
    (REPORTS_DIR / "phase11_robustesse.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(pd.DataFrame(lignes).round(4).to_string(index=False))
    print(pd.DataFrame(melange).round(4).to_string(index=False))
    tracer(pd.DataFrame(lignes), pd.DataFrame(melange))
    log("Écrit : reports/phase11_robustesse.json et reports/figures/phase11_robustesse.png")


def tracer(t: pd.DataFrame, m: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    y = np.arange(len(t))[::-1]
    axes[0].barh(y + 0.2, t.ia_detectes * 100, 0.4, label="Textes IA détectés")
    axes[0].barh(y - 0.2, t.humains_accuses * 100, 0.4, label="Textes humains accusés à tort")
    axes[0].set_yticks(y, t.condition), axes[0].set_xlabel("%"), axes[0].set_xlim(0, 100)
    axes[0].legend(loc="lower right", fontsize=9), axes[0].grid(axis="x", alpha=.3)
    axes[0].set_title("Modifications appliquées aux textes")
    axes[1].plot(m.part_ia * 100, m.classes_ia * 100, "o-", label="classés IA")
    axes[1].plot(m.part_ia * 100, m.p_ia_mediane * 100, "s--", label="P(IA) médiane")
    axes[1].set_xlabel("Part du texte écrite par l'IA (%)"), axes[1].set_ylabel("%")
    axes[1].set_title("Textes mélangés humain + IA"), axes[1].grid(alpha=.3), axes[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "phase11_robustesse.png", dpi=150)


if __name__ == "__main__":
    main()
