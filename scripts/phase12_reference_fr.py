"""Phase 12 Mesure de référence : le détecteur anglais (phase 8) appliqué au dataset français.

Le détecteur final a été entraîné uniquement sur des dissertations d'élèves en anglais. On mesure ici ce qu'il
vaut sur les paires (humain, IA) du dataset francophone construit à partir des travaux de l'UAM : c'est le point
de départ qui justifie l'entraînement d'un détecteur français (phase 13).

On compare aussi à la « ligne de base superficielle » (audit des raccourcis : régression logistique sur des
indices de forme), qu'un détecteur utile doit dépasser.

Usage : .venv/bin/python scripts/phase12_reference_fr.py
Sortie : reports/phase12_reference_fr.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
sys.path.insert(0, str(RACINE / "dataset_fr"))

try:
    from constructeur import audit, pipeline  # noqa: E402
    from constructeur.config import DOSSIER_CACHE  # noqa: E402
except ModuleNotFoundError:
    sys.exit("Ce script travaille sur le corpus français : il lit le corpus de l'UAM produit par le constructeur de "
             "dataset (dossier dataset_fr/), qui ne fait pas partie de ce dépôt. Le détecteur français déjà entraîné "
             "est fourni dans models/detecteur_fr.joblib.")

SORTIE = RACINE / "reports" / "phase12_reference_fr.json"


def paires():
    segments, _, valides, _ = pipeline.charger_cache(DOSSIER_CACHE)
    par_id = {s.pair_id: s for s in segments}
    return [(par_id[p], g) for p, g in valides.items() if p in par_id and not pipeline.est_fictive(g)]


def mesures(y, p, seuil):
    pred = (p >= seuil).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else None,
            "exactitude": float((pred == y).mean()), "f1": float(f1_score(y, pred, zero_division=0)),
            "vp": int(tp), "fp": int(fp), "vn": int(tn), "fn": int(fn),
            "rappel_ia": float(tp / max(tp + fn, 1)), "faux_positifs_humain": float(fp / max(fp + tn, 1))}


def main():
    det = joblib.load(RACINE / "models" / "detecteur_final.joblib")
    lot = paires()
    textes = [s.text for s, _ in lot] + [g.text for _, g in lot]
    y = np.array([0] * len(lot) + [1] * len(lot))
    res = det.predire(textes)
    p = np.array([r["probabilite_ia"] if r["probabilite_ia"] is not None else 0.0 for r in res])
    generateur = [""] * len(lot) + [g.generator_name for _, g in lot]
    style = [""] * len(lot) + [g.prompt_type for _, g in lot]

    rapport = {"paires": len(lot), "seuil": det.seuil, "global": mesures(y, p, det.seuil),
               "probabilite_moyenne": {"humain": float(p[y == 0].mean()), "ia": float(p[y == 1].mean())},
               "par_generateur": {}, "par_style": {}}
    for cle, valeurs in (("par_generateur", generateur), ("par_style", style)):
        groupes = defaultdict(list)
        for i, v in enumerate(valeurs):
            if v:
                groupes[v].append(i)
        for v, idx in groupes.items():
            # Chaque groupe IA est comparé à TOUS les textes humains (AUC « ce générateur contre l'humain »)
            sel = list(range(len(lot))) + idx
            rapport[cle][v] = mesures(y[sel], p[sel], det.seuil)
    base = audit.auditer([(s.pair_id, s.text, g.text) for s, g in lot])
    rapport["ligne_de_base_superficielle"] = {k: base[k] for k in ("auc_tous", "auc_normalise")}
    SORTIE.write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")

    g = rapport["global"]
    print(f"{len(lot)} paires détecteur ANGLAIS sur textes FRANÇAIS (seuil {det.seuil})")
    print(f"  ROC-AUC {g['roc_auc']:.3f} · exactitude {g['exactitude']:.1%} · F1 {g['f1']:.3f}")
    print(f"  IA détectées : {g['vp']}/{g['vp'] + g['fn']} ({g['rappel_ia']:.1%}) · humains classés IA : {g['fp']}/{g['fp'] + g['vn']}")
    print(f"  P(IA) moyenne : humain {rapport['probabilite_moyenne']['humain']:.3f}, IA {rapport['probabilite_moyenne']['ia']:.3f}")
    for cle in ("par_generateur", "par_style"):
        for v, m in rapport[cle].items():
            print(f"  {cle[4:]:<11} {v:<26} AUC {m['roc_auc']:.3f}  rappel IA {m['rappel_ia']:.1%}")
    print(f"  Ligne de base superficielle : AUC {base['auc_tous']:.3f} (normalisée {base['auc_normalise']:.3f})")


if __name__ == "__main__":
    main()
