"""Détecteur final : artefact allégé utilisé par l'API.

Contient uniquement ce qui sert à prédire :
- le vectoriseur (tokenizer BPE + hachage des n-grammes + pondération IDF) ;
- les 4 modèles, avec pour LightGBM et CatBoost la liste des colonnes retenues par le chi²
  (au lieu des sélecteurs SelectKBest, qui stockent les scores des 2 millions de colonnes) ;
- le méta-modèle de stacking (phase 6), le seuil de décision et les seuils de longueur (phase 7).
"""
import re
from dataclasses import dataclass, field
from datetime import date

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from tokenizers import decoders

from .models import ESTIMATOR_NAMES
from .weights import EPS

VERSION = "1.0.0"

# Numéros de section et puces en début de ligne (« 1.2. », « II- », « a) », « - », « • »)
NUMEROTATION = re.compile(r"(?m)^\s*(?:[IVX]+[./)-]|\d+(?:\.\d+)*[./)-]|[a-z][)./]|[-•➢◦▪*])\s+")


def mise_en_page_neutre(texte: str) -> str:
    """Retire numérotation, puces et retours à la ligne : le détecteur français ne doit pas reconnaître un texte
    à sa mise en page, qu'un simple copier-coller suffit à changer (phase 13 b)."""
    return re.sub(r"\s+", " ", NUMEROTATION.sub("", texte)).strip()


NORMALISATIONS = {"mise_en_page_neutre": mise_en_page_neutre}


@dataclass
class Detecteur:
    vectorizer: object
    modeles: dict                 # nom -> estimateur scikit-learn / LightGBM / CatBoost
    colonnes: dict                # nom -> indices des colonnes utilisées (None = toutes)
    meta_coef: np.ndarray         # coefficients du stacking (sur les logits des 4 modèles)
    meta_intercept: float
    seuil: float = 0.5
    mots_min: int = 50            # en dessous : pas de prédiction
    mots_fiable: int = 200        # en dessous : prédiction signalée comme peu fiable
    infos: dict = field(default_factory=dict)
    normalisation: str | None = None   # clé de NORMALISATIONS, appliquée avant la vectorisation (None : texte brut)

    # ---------- construction ----------
    @classmethod
    def depuis_pipeline(cls, pipeline, meta_coef, meta_intercept, **kwargs) -> "Detecteur":
        """Extrait un Detecteur allégé du Pipeline(vectorizer, VotingClassifier) entraîné."""
        ens = pipeline.named_steps["ensemble"]
        modeles, colonnes = {}, {}
        for nom in ESTIMATOR_NAMES:
            est = ens.named_estimators_[nom]
            if hasattr(est, "named_steps"):            # Pipeline(chi2, clf)
                colonnes[nom] = est.named_steps["chi2"].get_support(indices=True).astype(np.int32)
                est = est.named_steps["clf"]
            else:
                colonnes[nom] = None
            modeles[nom] = est
        _alleger_mnb(modeles["mnb"])
        modeles["sgd"].coef_ = modeles["sgd"].coef_.astype(np.float32)
        infos = {"version": VERSION, "date": date.today().isoformat()} | kwargs.pop("infos", {})
        return cls(pipeline.named_steps["vectorizer"], modeles, colonnes,
                   np.asarray(meta_coef, dtype=float), float(meta_intercept), infos=infos, **kwargs)

    # ---------- prédiction ----------
    def preparer(self, texte: str) -> str:
        """Texte tel que le voit le modèle (même transformation qu'à l'entraînement)."""
        f = NORMALISATIONS.get(self.normalisation)
        return f(texte) if f else texte

    def probas_modeles(self, X) -> np.ndarray:
        """Matrice (n × 4) des P(IA) de chaque modèle, dans l'ordre mnb, sgd, lgb, cat."""
        cols = []
        for nom in ESTIMATOR_NAMES:
            idx = self.colonnes[nom]
            Xn = X if idx is None else X[:, idx]
            cols.append(self.modeles[nom].predict_proba(Xn)[:, 1])
        return np.column_stack(cols)

    def stacking(self, P: np.ndarray) -> np.ndarray:
        Pc = np.clip(P, EPS, 1 - EPS)
        z = np.log(Pc / (1 - Pc)) @ self.meta_coef + self.meta_intercept
        return 1 / (1 + np.exp(-z))

    def predire(self, textes: list[str]) -> list[dict]:
        """Prédiction complète pour une liste de textes (voir README de l'API pour le format)."""
        n_mots = [len(t.split()) for t in textes]
        ok = [i for i, n in enumerate(n_mots) if n >= self.mots_min]
        res = [None] * len(textes)
        if ok:
            X = self.vectorizer.transform([self.preparer(textes[i]) for i in ok])
            P = self.probas_modeles(X)
            p_final = self.stacking(P)
            for j, i in enumerate(ok):
                res[i] = {
                    "probabilite_ia": float(p_final[j]),
                    "label": "IA" if p_final[j] >= self.seuil else "Humain",
                    "fiable": n_mots[i] >= self.mots_fiable,
                    "n_mots": n_mots[i],
                    "modeles": {nom: float(P[j, k]) for k, nom in enumerate(ESTIMATOR_NAMES)},
                }
        for i, n in enumerate(n_mots):
            if res[i] is None:
                res[i] = {"probabilite_ia": None, "label": "Trop court", "fiable": False,
                          "n_mots": n, "modeles": None}
        return res

    # ---------- explication ----------
    def expliquer(self, texte: str, k: int = 10) -> dict:
        """N-grammes du texte qui poussent le plus vers « IA » ou vers « humain ».

        Contribution d'un n-gramme = poids TF-IDF dans le texte × coefficient du modèle SGD
        (régression logistique) pour sa colonne. Seul SGD est utilisé : c'est un modèle linéaire,
        dont la décision est exactement la somme de ces contributions (+ constante).
        """
        hv = self.vectorizer.named_steps["hash"]
        texte = self.preparer(texte)
        ngrammes = sorted(set(hv.analyzer(texte)))
        # Même fonction de hachage que HashingVectorizer : colonne de chaque n-gramme
        hasher = FeatureHasher(hv.n_features, input_type="string", alternate_sign=False)
        idx = hasher.transform([[g] for g in ngrammes]).indices
        x = self.vectorizer.transform([texte]).toarray()[0]
        coef = self.modeles["sgd"].coef_[0]
        contrib = {g: float(x[j] * coef[j]) for g, j in zip(ngrammes, idx)}
        decodeur = decoders.ByteLevel()
        lisible = lambda ng: decodeur.decode(ng.split(" ")).replace("\n", "↵").strip()  # noqa: E731

        def meilleurs(signe):
            # Les n-grammes se chevauchent (« it is important » ⊂ « it is important to ») :
            # on garde le plus influent de chaque groupe pour éviter les doublons.
            choisis = []
            for g, c in sorted(contrib.items(), key=lambda kv: -signe * kv[1]):
                if signe * c <= 0 or len(choisis) == k:
                    break
                txt = lisible(g)
                if txt and not any(txt in d["ngramme"] or d["ngramme"] in txt for d in choisis):
                    choisis.append({"ngramme": txt, "contribution": c})
            return choisis

        return {"vers_ia": meilleurs(+1), "vers_humain": meilleurs(-1)}


def _alleger_mnb(mnb):
    """Seuls feature_log_prob_ et class_log_prior_ servent à predict_proba."""
    mnb.feature_log_prob_ = mnb.feature_log_prob_.astype(np.float32)
    if hasattr(mnb, "feature_count_"):
        del mnb.feature_count_
