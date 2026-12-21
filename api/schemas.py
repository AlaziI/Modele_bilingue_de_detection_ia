"""Schémas des requêtes et réponses de l'API (validation automatique par Pydantic)."""
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from .config import MAX_CARACTERES, MAX_TEXTES_LOT

Texte = Field(min_length=1, max_length=MAX_CARACTERES, description="Texte à analyser (anglais ou français)")
ChoixLangue = Field("auto", description="Modèle à utiliser : « auto » (langue détectée), « fr » ou « en »")
Langue = Literal["fr", "en"]


class RequetePrediction(BaseModel):
    texte: str = Texte
    expliquer: bool = Field(False, description="Ajouter les n-grammes qui influencent la décision")
    details: bool = Field(False, description="Ajouter les mesures de chaque étape (tokens, n-grammes, durées)")
    langue: Literal["auto", "fr", "en"] = ChoixLangue

    model_config = {"json_schema_extra": {"examples": [{
        "texte": "In conclusion, limiting car usage offers numerous benefits ...", "expliquer": True}]}}


class RequeteLot(BaseModel):
    textes: list[Annotated[str, StringConstraints(min_length=1, max_length=MAX_CARACTERES)]] = Field(
        min_length=1, max_length=MAX_TEXTES_LOT,
        description=f"De 1 à {MAX_TEXTES_LOT} textes")
    langue: Literal["auto", "fr", "en"] = ChoixLangue
    langue_document: Langue | None = Field(
        None, description="Langue du document dont les textes sont les sections (mode « auto ») : détecteur utilisé "
                          "pour une section dont la langue n'est pas reconnue (tableaux, chiffres, citations…)")


class SectionASurligner(BaseModel):
    texte: str = Field(min_length=1, max_length=MAX_CARACTERES, description="Texte de la section, tel qu'analysé")
    probabilite: float | None = Field(None, ge=0, le=1, description="P(IA) de la section (commentaire du PDF)")


class ProbasModeles(BaseModel):
    mnb: float = Field(description="Multinomial Naive Bayes")
    sgd: float = Field(description="Régression logistique (SGD)")
    lgb: float = Field(description="LightGBM")
    cat: float = Field(description="CatBoost")


class NGramme(BaseModel):
    ngramme: str
    contribution: float


class Explication(BaseModel):
    vers_ia: list[NGramme]
    vers_humain: list[NGramme]


class Etape(BaseModel):
    id: str
    titre: str
    detail: str
    duree_ms: float


class Details(BaseModel):
    n_tokens: int = Field(description="Tokens BPE du texte")
    n_ngrammes: int = Field(description="N-grammes de 3 à 5 tokens générés")
    dimensions_actives: int = Field(description="Colonnes non nulles du vecteur TF-IDF")
    dimensions_totales: int
    contributions: dict[str, float] = Field(description="Poids × logit de chaque modèle dans le stacking")
    intercept: float
    etapes: list[Etape]


class Document(BaseModel):
    nom: str
    format: str
    pages: int
    n_mots_brut: int
    n_mots: int
    langue: Literal["fr", "en", "inconnue"]
    texte: str
    tronque: bool = Field(description="Vrai si le texte a été coupé à la longueur maximale")
    sections: list[str] = Field(description="Découpage d'un document long, à analyser par lot")
    avertissements: list[str]
    etapes: list[Etape]


class Prediction(BaseModel):
    probabilite_ia: float | None = Field(description="P(IA) donnée par le stacking ; null si texte trop court")
    label: Literal["IA", "Humain", "Trop court"]
    fiable: bool = Field(description="Faux si le texte fait moins de `mots_fiable` mots")
    n_mots: int
    modeles: ProbasModeles | None = Field(description="P(IA) de chacun des 4 modèles")
    langue: Langue = Field(description="Langue du détecteur qui a rendu le verdict")
    langue_detectee: Literal["fr", "en", "inconnue"] = Field(description="Langue reconnue dans le texte")
    seuil: float = Field(description="Seuil de décision de ce détecteur")
    explication: Explication | None = None
    details: Details | None = None


class ReponseLot(BaseModel):
    resultats: list[Prediction]
    duree_ms: float


class InfosModele(BaseModel):
    version_modele: str | None
    seuil: float
    mots_min: int
    mots_fiable: int
    performances_test: dict | None
    corpus: str | None = None


class Sante(BaseModel):
    statut: Literal["ok", "modele_absent"]
    version_modele: str | None
    seuil: float | None
    mots_min: int | None
    mots_fiable: int | None
    performances_test: dict | None = Field(description="Métriques mesurées sur le jeu de test (phase 8)")
    modeles: dict[Langue, InfosModele] = Field(default_factory=dict,
                                               description="Détecteurs chargés, par langue (en : phase 8, fr : phase 13)")
