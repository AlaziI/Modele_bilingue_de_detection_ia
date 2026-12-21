"""Phase 15 Courbe d'apprentissage du détecteur français : l'AUC progresse-t-elle avec la quantité de données ?

Même méthode que le détecteur déployé (phase 13) : textes à mise en page neutralisée, mêmes 5 plis groupés par
thèse, modèles sur 80 % du pli d'entraînement et stacking sur 20 %. Pour chaque pli, on n'utilise qu'une fraction
des thèses d'entraînement (25, 50, 75, 100 %), tirées au hasard ; le pli de test est toujours complet.
Résultat : reports/phase15_courbe_apprentissage.json (AUC globale, par pli et par modèle, pour chaque fraction).

Usage : .venv/bin/python scripts/phase15_courbe_apprentissage.py     (environ 15 minutes)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import phase13_detecteur_fr as p13  # noqa: E402  (mêmes fonctions que le détecteur déployé)
from detector.config import REPORTS_DIR  # noqa: E402
from detector.models import ESTIMATOR_NAMES  # noqa: E402
from detector.predictor import mise_en_page_neutre  # noqa: E402

FRACTIONS, PLIS, GRAINE = (0.25, 0.5, 0.75, 1.0), 5, 42
SORTIE = REPORTS_DIR / "phase15_courbe_apprentissage.json"


def main():
    t0 = time.perf_counter()
    df = p13.donnees()
    textes = [mise_en_page_neutre(t) for t in df["text"]]
    y, groupes = df["label"].values, df["groupe"].values
    cfg = p13.config_fr(len(df))
    plis = list(GroupKFold(PLIS).split(textes, y, groupes))
    resultats = []
    for frac in FRACTIONS:
        oof, P_oof, par_pli, n_textes = np.zeros(len(y)), np.zeros((len(y), 4)), [], []
        for k, (tr, te) in enumerate(plis, 1):
            rng = np.random.default_rng(GRAINE + k)
            theses = np.unique(groupes[tr])
            gardees = rng.choice(theses, size=max(2, round(frac * len(theses))), replace=False)
            sous = tr[np.isin(groupes[tr], gardees)]
            oof[te], P_oof[te] = p13.un_pli(textes, y, groupes, sous, te, cfg)
            par_pli.append(float(roc_auc_score(y[te], oof[te])))
            n_textes.append(int(len(sous)))
        r = {"fraction": frac, "textes_entrainement_moyen": float(np.mean(n_textes)),
             "roc_auc": float(roc_auc_score(y, oof)), "roc_auc_plis": par_pli,
             "par_modele": {n: float(roc_auc_score(y, P_oof[:, i])) for i, n in enumerate(ESTIMATOR_NAMES)}}
        resultats.append(r)
        print(f"  {frac:.0%} des thèses ({r['textes_entrainement_moyen']:.0f} textes) : AUC {r['roc_auc']:.3f} "
              f"[plis {min(par_pli):.3f}–{max(par_pli):.3f}] ({time.perf_counter() - t0:.0f} s)", flush=True)
    SORTIE.write_text(json.dumps({"protocole": {"plis": PLIS, "fractions": FRACTIONS, "textes": len(df),
                                                "mise_en_page": "neutralisée", "graine": GRAINE},
                                  "resultats": resultats, "duree_s": round(time.perf_counter() - t0)},
                                 indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"✓ {SORTIE.name}")


if __name__ == "__main__":
    main()
