"""Phase 13 b Le détecteur français s'appuie-t-il sur la mise en page ?

L'explication des décisions (phase 13) place le saut de paragraphe « .↵↵ » en tête des indices « IA », et les numéros
de section (« 1.2. ») parmi les indices « humain ». Ce sont des indices de mise en page, pas de style : un utilisateur
qui recolle un texte généré sur une seule ligne, ou qui y ajoute une numérotation, les ferait disparaître.

On refait la validation croisée de la phase 13 (mêmes plis groupés par thèse, mêmes hyperparamètres) sur des textes
dont la mise en page est neutralisée dans les DEUX classes :
- « sans sauts de ligne » : tous les blancs (retours à la ligne compris) deviennent une espace ;
- « mise en page neutre » : idem, et les numéros de section et puces en début de ligne sont supprimés avant.
La normalisation des chiffres et parenthèses de la phase 13 est aussi cumulée, pour l'ablation la plus stricte.

Usage : .venv/bin/python scripts/phase13b_ablation_mise_en_page.py
Sortie : reports/phase13b_ablation_mise_en_page.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "scripts"))
import phase13_detecteur_fr as p13  # noqa: E402
from detector.predictor import mise_en_page_neutre as neutre  # noqa: E402  (celle du détecteur déployé)

SORTIE = RACINE / "reports" / "phase13b_ablation_mise_en_page.json"


def sans_sauts(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()


def cv(df, cfg, transformer):
    textes = [transformer(t) for t in df["text"]]
    y, g = df["label"].values, df["groupe"].values
    plis = list(GroupKFold(5).split(textes, y, g))
    oof = np.zeros(len(y))
    for tr, te in plis:
        oof[te] = p13.un_pli(textes, y, g, tr, te, cfg)[0]
    base = p13.ligne_de_base(textes, y, g, plis)
    fidele = (df["prompt_type"].values == "fidele") | (y == 0)
    return {"detecteur": float(roc_auc_score(y, oof)), "ligne_de_base": float(roc_auc_score(y, base)),
            "style_fidele": float(roc_auc_score(y[fidele], oof[fidele]))}


def main():
    df = p13.donnees()
    cfg = p13.config_fr(len(df))
    variantes = {"brut": lambda t: t, "sans_sauts_de_ligne": sans_sauts, "mise_en_page_neutre": neutre,
                 "mise_en_page_neutre_et_chiffres": lambda t: p13.audit.normaliser(neutre(t))}
    rapport = {}
    for nom, f in variantes.items():
        rapport[nom] = cv(df, cfg, f)
        r = rapport[nom]
        print(f"{nom:<34} détecteur {r['detecteur']:.3f} · « fidèle » {r['style_fidele']:.3f} · "
              f"ligne de base {r['ligne_de_base']:.3f}", flush=True)
    SORTIE.write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
