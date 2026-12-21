"""Phase 8 Export du détecteur final (allégé, avec stacking) et vérification.

1. Construit models/detecteur_final.joblib à partir de models/detecteur_complet.joblib et du
   méta-modèle de stacking de la phase 6 (reports/phase6_resultats.json).
2. Vérifie sur le jeu de test que les probabilités sont identiques (à la précision float32 près)
   à celles du stacking évalué en phase 6.
3. Mesure taille, temps de chargement et latence ; écrit la fiche du modèle models/detecteur_final.json.

Usage : .venv/bin/python scripts/phase8_export.py
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detector.config import DATA_PROCESSED, MODELS_DIR, REPORTS_DIR, get_config  # noqa: E402
from detector.data import load_corpus, stratified_split  # noqa: E402
from detector.models import ESTIMATOR_NAMES  # noqa: E402
from detector.predictor import Detecteur  # noqa: E402

COLS = list(ESTIMATOR_NAMES)
OUT = MODELS_DIR / "detecteur_final.joblib"


def main():
    p6 = json.loads((REPORTS_DIR / "phase6_resultats.json").read_text())
    stack = next(r for r in p6["resultats"] if r["configuration"].startswith("Stacking"))

    pipeline = joblib.load(MODELS_DIR / "detecteur_complet.joblib")
    det = Detecteur.depuis_pipeline(
        pipeline, list(p6["stacking_coef"].values()), p6["stacking_intercept"],
        seuil=round(stack["seuil_val"], 3), mots_min=50, mots_fiable=200,
        infos={"entrainement": "35 894 essais DAIGT v2 (80 %, stratifié, graine 42)",
               "combinaison": "stacking (régression logistique sur les logits des 4 modèles)",
               "seuil_origine": "F1 maximal sur la validation (phase 6)",
               "test": {"n": p6["n_test"], "roc_auc": stack["roc_auc"], "f1": stack["f1_seuil_val"],
                        "fp": stack["fp"], "fn": stack["fn"]}})
    del pipeline
    joblib.dump(det, OUT, compress=3)
    taille = OUT.stat().st_size / 1e6

    t = time.perf_counter()
    det = joblib.load(OUT)
    t_charg = time.perf_counter() - t

    # Vérification sur le test
    _, test_df = stratified_split(load_corpus(1.0), get_config("complet").test_size)
    ref = pd.read_parquet(DATA_PROCESSED / "probas_test_complet.parquet").set_index("id").loc[test_df["id"]]
    X = det.vectorizer.transform(test_df["text"])
    P = det.probas_modeles(X)
    p = det.stacking(P)
    p_ref = det.stacking(ref[COLS].values)
    y = test_df["label"].values
    ecart_modeles = np.abs(P - ref[COLS].values).max(axis=0)
    tn, fp, fn, tp = confusion_matrix(y, (p >= det.seuil).astype(int)).ravel()

    # Latence
    textes = test_df["text"].iloc[:100].tolist()
    det.predire(textes[:1])
    t = time.perf_counter(); det.predire(textes[:1]); lat1 = time.perf_counter() - t
    t = time.perf_counter(); det.predire(textes); lat100 = time.perf_counter() - t
    t = time.perf_counter(); expl = det.expliquer(textes[0]); lat_expl = time.perf_counter() - t

    verif = {
        "taille_mo": round(taille, 1), "chargement_s": round(t_charg, 2),
        "latence_1_texte_ms": round(lat1 * 1000), "latence_100_textes_s": round(lat100, 2),
        "latence_explication_ms": round(lat_expl * 1000),
        "ecart_max_par_modele": dict(zip(COLS, ecart_modeles.round(7).tolist())),
        "ecart_max_stacking": float(np.abs(p - p_ref).max()),
        "decisions_differentes": int(((p >= det.seuil) != (p_ref >= det.seuil)).sum()),
        "test_roc_auc": roc_auc_score(y, p), "test_f1": f1_score(y, p >= det.seuil),
        "test_fp": int(fp), "test_fn": int(fn),
    }
    det.infos["verification"] = verif
    joblib.dump(det, OUT, compress=3)
    fiche = {"seuil": det.seuil, "mots_min": det.mots_min, "mots_fiable": det.mots_fiable,
             "stacking": {"coef": dict(zip(COLS, det.meta_coef.tolist())), "intercept": det.meta_intercept},
             "colonnes": {k: (None if v is None else len(v)) for k, v in det.colonnes.items()},
             **det.infos}
    (MODELS_DIR / "detecteur_final.json").write_text(json.dumps(fiche, indent=2, ensure_ascii=False))
    print(json.dumps(verif, indent=2, ensure_ascii=False))
    print("Exemple d'explication :", json.dumps({k: v[:3] for k, v in expl.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
