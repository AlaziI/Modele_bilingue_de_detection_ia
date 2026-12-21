"""API de détection de textes générés par IA.

Lancement (depuis la racine du projet) :
    .venv/bin/python -m uvicorn api.main:app --port 8000
Documentation interactive : http://localhost:8000/docs

Les points d'accès sont servis à la racine (/health, /predict…) et sous /api (/api/health…).
Si l'interface a été compilée (frontend/dist, `npm run build`), elle est servie sur http://localhost:8000/ :
un seul serveur suffit alors (déploiement local, voir lancer.sh).
"""
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

import joblib
import numpy as np
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import TypeAdapter, ValidationError
from starlette.responses import JSONResponse, Response

from .config import CORS_ORIGINES, FRONTEND_DIST, MAX_OCTETS, MAX_TEXTES_LOT, MODELE, MODELE_FR, ROOT
from .documents import DocumentInvalide, detecter_langue, extraire_document
from .schemas import Document, Prediction, ReponseLot, RequeteLot, RequetePrediction, Sante, SectionASurligner
from .surlignage import TYPES_MIME, Section, SurlignageImpossible, surligner_document

sys.path.insert(0, str(ROOT / "src"))   # le modèle sérialisé référence le paquet `detector`

log = logging.getLogger("uvicorn.error")
etat = {"detecteurs": {}}   # langue → Detecteur ; « en » est le détecteur principal (phase 8)
EN_TETES_SURLIGNAGE = ["Content-Disposition", "X-Sections-Trouvees", "X-Sections-Total", "X-Note-Format"]
FICHIERS = {"en": (MODELE, "scripts/phase8_export.py"), "fr": (MODELE_FR, "scripts/phase13_detecteur_fr.py")}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge les détecteurs une seule fois, au démarrage du serveur."""
    for langue, (chemin, script) in FICHIERS.items():
        if chemin.exists():
            t = time.perf_counter()
            etat["detecteurs"][langue] = joblib.load(chemin)
            log.info("Détecteur « %s » chargé depuis %s en %.2f s", langue, chemin, time.perf_counter() - t)
        else:
            log.log(logging.ERROR if langue == "en" else logging.WARNING,
                    "Modèle « %s » introuvable : %s (lancer %s)", langue, chemin, script)
    yield
    etat["detecteurs"] = {}


app = FastAPI(
    title="Détecteur de textes générés par IA",
    description="Ensemble MNB + SGD + LightGBM + CatBoost sur n-grammes BPE (TF-IDF), combiné par stacking. "
                "Deux détecteurs, choisis selon la langue du texte : anglais (DAIGT) et français (travaux de "
                "l'Université Abdou Moumouni). Projet de mémoire de Master 2.",
    version="1.1.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINES, allow_methods=["GET", "POST"],
                   allow_headers=["Content-Type"], expose_headers=EN_TETES_SURLIGNAGE)


# ---------- Sécurité ----------
CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
       "connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'")
SANS_CSP = ("/docs", "/redoc", "/openapi.json")   # Swagger charge ses scripts depuis un CDN


@app.middleware("http")
async def securite(request, call_next):
    """Taille maximale des requêtes et en-têtes de sécurité.

    La validation Pydantic borne la taille de chaque texte, mais seulement APRÈS lecture du corps :
    on refuse donc en amont tout corps plus grand que MAX_OCTETS (ou de taille non annoncée),
    pour qu'un client ne puisse pas saturer la mémoire du serveur.
    """
    if request.method == "POST":
        taille = request.headers.get("content-length")
        if taille is None:
            return JSONResponse({"detail": "En-tête Content-Length requis."}, status_code=411)
        if not taille.isdigit():
            return JSONResponse({"detail": "En-tête Content-Length invalide."}, status_code=400)
        if int(taille) > MAX_OCTETS:
            return JSONResponse({"detail": f"Requête trop volumineuse (max {MAX_OCTETS // 1_000_000} Mo)."},
                                status_code=413)
    rep = await call_next(request)
    rep.headers["X-Content-Type-Options"] = "nosniff"
    rep.headers["X-Frame-Options"] = "DENY"
    rep.headers["Referrer-Policy"] = "no-referrer"
    if not request.url.path.startswith(SANS_CSP):
        rep.headers["Content-Security-Policy"] = CSP
    # Interface : la page est toujours revérifiée (sinon une ancienne version reste affichée après
    # une mise à jour) ; les fichiers de /assets portent un hachage dans leur nom et ne changent jamais.
    chemin = request.url.path
    if chemin == "/" or chemin.endswith(".html"):
        rep.headers["Cache-Control"] = "no-cache"
    elif chemin.startswith("/assets/"):
        rep.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    return rep


# ---------- Points d'accès ----------
router = APIRouter()


def detecteur(langue: str = "en"):
    det = etat["detecteurs"].get(langue)
    if det is None:
        raise HTTPException(503, f"Modèle « {langue} » non chargé : lancer {FICHIERS[langue][1]} puis redémarrer l'API.")
    return det


def router_langue(texte: str, demande: str, langue_document: str | None = None) -> tuple[str, str]:
    """(langue du détecteur à utiliser, langue reconnue dans le texte).

    En mode « auto », un texte français va au détecteur français s'il est chargé, un texte anglais au détecteur
    anglais. Un texte dont la langue n'est pas reconnue (section d'un document faite surtout de tableaux, de
    chiffres ou de citations) va au détecteur de la langue du document s'il est connu et chargé, sinon au
    détecteur anglais ; l'interface signale alors le résultat comme peu significatif.
    """
    detectee = detecter_langue(texte)
    if demande != "auto":
        return demande, detectee
    if detectee == "inconnue" and langue_document in etat["detecteurs"]:
        return langue_document, detectee
    return ("fr" if detectee == "fr" and "fr" in etat["detecteurs"] else "en"), detectee


def infos(det) -> dict:
    return {"version_modele": det.infos.get("version"), "seuil": det.seuil, "mots_min": det.mots_min,
            "mots_fiable": det.mots_fiable, "performances_test": det.infos.get("test"),
            "corpus": det.infos.get("corpus")}


@router.get("/health", response_model=Sante, summary="État du service et des modèles")
def health():
    dets = etat["detecteurs"]
    if "en" not in dets:
        return Sante(statut="modele_absent", version_modele=None, seuil=None, mots_min=None,
                     mots_fiable=None, performances_test=None)
    en = infos(dets["en"])
    return Sante(statut="ok", **{k: v for k, v in en.items() if k != "corpus"},
                 modeles={langue: infos(det) for langue, det in dets.items()})


# Fonctions synchrones (def) : FastAPI les exécute dans un pool de threads,
# le calcul (CPU) ne bloque donc pas la boucle d'événements.
@router.post("/predict", response_model=Prediction, summary="Analyser un texte")
def predict(req: RequetePrediction):
    langue, detectee = router_langue(req.texte, req.langue)
    det = detecteur(langue)
    res = det.predire([req.texte])[0] | {"langue": langue, "langue_detectee": detectee, "seuil": det.seuil}
    if req.expliquer and res["probabilite_ia"] is not None:
        res["explication"] = det.expliquer(req.texte, k=10)
    if req.details and res["probabilite_ia"] is not None:
        res["details"] = details_analyse(det, req.texte)
    return res


NOMS = {"mnb": "Naive Bayes", "sgd": "Régression logistique", "lgb": "LightGBM", "cat": "CatBoost"}


def details_analyse(det, texte: str) -> dict:
    """Refait l'analyse étape par étape en mesurant chacune : l'interface anime le pipeline avec ces valeurs."""
    hv = det.vectorizer.named_steps["hash"]
    texte = det.preparer(texte)
    ms = lambda t0: round((time.perf_counter() - t0) * 1000, 2)  # noqa: E731
    etapes = []
    t0 = time.perf_counter()
    tokens = hv.analyzer.tokens(texte)
    etapes.append({"id": "tokenisation", "titre": "Tokenisation BPE", "detail": f"{len(tokens)} tokens", "duree_ms": ms(t0)})
    t0 = time.perf_counter()
    n_ngrammes = len(hv.analyzer(texte))
    X = det.vectorizer.transform([texte])
    etapes.append({"id": "vectorisation", "titre": "N-grammes 3–5 + TF-IDF",
                   "detail": f"{n_ngrammes} n-grammes · {X.nnz} dimensions actives", "duree_ms": ms(t0)})
    probas = {}
    for nom in det.modeles:
        t0 = time.perf_counter()
        idx = det.colonnes[nom]
        probas[nom] = float(det.modeles[nom].predict_proba(X if idx is None else X[:, idx])[0, 1])
        etapes.append({"id": nom, "titre": NOMS.get(nom, nom), "detail": f"P(IA) = {probas[nom]:.3f}", "duree_ms": ms(t0)})
    t0 = time.perf_counter()
    P = np.clip(np.array([list(probas.values())]), 1e-6, 1 - 1e-6)
    logits = np.log(P / (1 - P))[0]
    contributions = {nom: float(c * l) for nom, c, l in zip(probas, det.meta_coef, logits)}
    p_final = float(det.stacking(np.array([list(probas.values())]))[0])
    etapes.append({"id": "stacking", "titre": "Stacking", "detail": f"P(IA) finale = {p_final:.3f}", "duree_ms": ms(t0)})
    return {"n_tokens": len(tokens), "n_ngrammes": n_ngrammes, "dimensions_actives": int(X.nnz),
            "dimensions_totales": int(X.shape[1]), "contributions": contributions,
            "intercept": float(det.meta_intercept), "etapes": etapes}


@router.post("/extraire", response_model=Document, summary="Extraire le texte d'un document (PDF, Word…)")
def extraire(fichier: UploadFile = File(description="Fichier .pdf, .docx, .doc, .odt, .rtf, .txt ou .md")):
    contenu = fichier.file.read()
    try:
        return extraire_document(fichier.filename or "document", contenu)
    except DocumentInvalide as e:
        raise HTTPException(422, str(e))


SECTIONS = TypeAdapter(list[SectionASurligner])


@router.post("/surligner", summary="Document d'origine avec les sections jugées IA surlignées en jaune",
             response_class=Response,
             responses={200: {"description": "Le document surligné, dans son format d'origine si possible",
                              "content": {m: {} for m in TYPES_MIME.values()}}})
def surligner(fichier: UploadFile = File(description="Le document soumis (.pdf, .docx, .doc, .odt, .rtf, .txt ou .md)"),
              sections: str = Form(description="JSON : liste de {texte, probabilite} des sections jugées IA")):
    """Rend le document soumis, avec le même contenu, où les sections jugées IA sont surlignées en jaune.

    En-têtes de la réponse : `X-Sections-Trouvees` / `X-Sections-Total` (sections retrouvées dans le document)
    et `X-Note-Format` quand le format rendu diffère de celui d'origine (texte brut → Word).
    """
    try:
        liste = SECTIONS.validate_json(sections)
    except ValidationError:
        raise HTTPException(422, "Liste des sections invalide.")
    if len(liste) > MAX_TEXTES_LOT:
        raise HTTPException(422, f"Au plus {MAX_TEXTES_LOT} sections.")
    nom = fichier.filename or "document"
    try:
        res = surligner_document(nom, fichier.file.read(), [Section(s.texte, s.probabilite) for s in liste])
    except SurlignageImpossible as e:
        raise HTTPException(422, str(e))
    nom_sortie = f"{Path(nom).stem or 'document'}_surligne{res.extension}"
    return Response(res.contenu, media_type=TYPES_MIME.get(res.extension, "application/octet-stream"), headers={
        "Content-Disposition": f"attachment; filename=\"document_surligne{res.extension}\"; "
                               f"filename*=UTF-8''{quote(nom_sortie)}",
        "X-Sections-Trouvees": str(res.trouvees), "X-Sections-Total": str(res.total),
        "X-Note-Format": quote(res.note),
    })


@router.post("/predict/batch", response_model=ReponseLot, summary="Analyser plusieurs textes")
def predict_batch(req: RequeteLot):
    t = time.perf_counter()
    routes = [router_langue(texte, req.langue, req.langue_document) for texte in req.textes]
    res = [None] * len(req.textes)
    for langue in {l for l, _ in routes}:   # un seul appel par détecteur
        det = detecteur(langue)
        idx = [i for i, (l, _) in enumerate(routes) if l == langue]
        for i, r in zip(idx, det.predire([req.textes[i] for i in idx])):
            res[i] = r | {"langue": langue, "langue_detectee": routes[i][1], "seuil": det.seuil}
    return ReponseLot(resultats=res, duree_ms=round((time.perf_counter() - t) * 1000, 1))


app.include_router(router)
app.include_router(router, prefix="/api", include_in_schema=False)   # chemins utilisés par l'interface

# Interface compilée (mode « production ») : montée en dernier, les routes ci-dessus restent prioritaires.
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="interface")
