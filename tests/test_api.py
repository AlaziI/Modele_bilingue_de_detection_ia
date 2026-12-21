"""Tests d'intégration de l'API (ignorés si le modèle final est absent)."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "detecteur_final.joblib").exists(),
                                reason="modèle final absent (phase 8)")

LONG = ("In conclusion, limiting car usage offers numerous benefits for communities. " * 30).strip()


@pytest.fixture(scope="module")
def client():
    from api.main import app
    with TestClient(app) as c:   # le « with » déclenche le chargement du modèle (lifespan)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    d = r.json()
    assert d["statut"] == "ok" and 0 < d["seuil"] < 1 and d["mots_min"] < d["mots_fiable"]


def test_predict(client):
    r = client.post("/predict", json={"texte": LONG})
    assert r.status_code == 200
    d = r.json()
    assert d["label"] in {"IA", "Humain"} and 0 <= d["probabilite_ia"] <= 1
    assert set(d["modeles"]) == {"mnb", "sgd", "lgb", "cat"} and d["explication"] is None


def test_predict_avec_explication(client):
    d = client.post("/predict", json={"texte": LONG, "expliquer": True}).json()
    assert set(d["explication"]) == {"vers_ia", "vers_humain"}


def test_texte_trop_court(client):
    d = client.post("/predict", json={"texte": "Hello world.", "expliquer": True}).json()
    assert d["label"] == "Trop court" and d["probabilite_ia"] is None and d["explication"] is None


def test_batch(client):
    r = client.post("/predict/batch", json={"textes": [LONG, "short", LONG]})
    assert r.status_code == 200
    res = r.json()["resultats"]
    assert [x["label"] == "Trop court" for x in res] == [False, True, False]


@pytest.mark.parametrize("corps", [
    {},                                   # champ manquant
    {"texte": ""},                        # texte vide
    {"texte": "a" * 20_001},              # texte trop long
    {"texte": 123},                       # mauvais type
])
def test_validation_predict(client, corps):
    assert client.post("/predict", json=corps).status_code == 422


@pytest.mark.parametrize("textes", [[], ["ok"] * 101, ["a" * 20_001]])
def test_validation_batch(client, textes):
    assert client.post("/predict/batch", json={"textes": textes}).status_code == 422


def test_cors(client):
    r = client.options("/predict", headers={"Origin": "http://localhost:5173",
                                            "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"
    r = client.options("/predict", headers={"Origin": "http://site-inconnu.example",
                                            "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in r.headers


# ---------- Phase 11 : sécurité, préfixe /api, interface compilée ----------

def test_prefixe_api(client):
    assert client.get("/api/health").json() == client.get("/health").json()
    assert client.post("/api/predict", json={"texte": LONG}).status_code == 200


def test_requete_trop_volumineuse(client):
    from api.config import MAX_OCTETS
    r = client.post("/predict", content=b"x" * (MAX_OCTETS + 1), headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_taille_non_annoncee(client):
    # Corps envoyé « par morceaux » (chunked) : pas de Content-Length, donc refusé.
    r = client.post("/predict", content=iter([b'{"texte": "', b"hello", b'"}']),
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 411


def test_entetes_securite(client):
    r = client.get("/health")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert "content-security-policy" not in client.get("/docs").headers   # Swagger utilise un CDN


@pytest.mark.skipif(not (ROOT / "frontend" / "dist" / "index.html").exists(),
                    reason="interface non compilée (npm run build)")
def test_interface_servie(client):
    r = client.get("/")
    assert r.status_code == 200 and '<div id="root">' in r.text
    assert r.headers["cache-control"] == "no-cache"   # jamais d'ancienne version après une mise à jour


# ---------- Import de documents et détails de l'analyse ----------

def test_details_analyse(client):
    d = client.post("/predict", json={"texte": LONG, "details": True}).json()
    det = d["details"]
    assert det["n_tokens"] > 0 and det["n_ngrammes"] >= det["dimensions_actives"] > 0
    assert [e["id"] for e in det["etapes"]] == ["tokenisation", "vectorisation", "mnb", "sgd", "lgb", "cat", "stacking"]
    assert set(det["contributions"]) == {"mnb", "sgd", "lgb", "cat"}


def _docx(paragraphes):
    import io
    import docx
    d = docx.Document()
    for p in paragraphes:
        d.add_paragraph(p)
    tampon = io.BytesIO()
    d.save(tampon)
    return tampon.getvalue()


def test_extraire_docx_et_txt(client):
    paragraphes = [LONG[:400], LONG[400:800], LONG[800:1200]]
    r = client.post("/extraire", files={"fichier": ("memoire.docx", _docx(paragraphes))})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["format"] == "Word" and d["n_mots"] > 50 and "car usage" in d["texte"]
    assert [e["id"] for e in d["etapes"]] == ["reception", "lecture", "nettoyage", "preparation"]
    r = client.post("/api/extraire", files={"fichier": ("essai.txt", LONG.encode())})
    assert r.status_code == 200 and r.json()["langue"] == "en"


def test_extraire_pdf(client):
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(8.3, 11.7))
    for i in range(20):
        fig.text(0.05, 0.95 - i * 0.045, "Limiting car usage offers numerous benefits for communities and cities.", fontsize=11)
    tampon = io.BytesIO()
    fig.savefig(tampon, format="pdf")
    plt.close(fig)
    d = client.post("/extraire", files={"fichier": ("doc.pdf", tampon.getvalue())}).json()
    assert d["format"] == "PDF" and d["pages"] == 1 and "benefits" in d["texte"]


def test_extraire_document_long_en_sections(client):
    paragraphes = [LONG] * 12   # environ 3 400 mots
    d = client.post("/extraire", files={"fichier": ("long.docx", _docx(paragraphes))}).json()
    assert len(d["sections"]) >= 5 and all(len(s.split()) >= 200 for s in d["sections"][:-1])


@pytest.mark.parametrize("nom,contenu", [("image.png", b"\x89PNG"), ("vide.txt", b""), ("faux.docx", b"pas un docx")])
def test_extraire_refus(client, nom, contenu):
    r = client.post("/extraire", files={"fichier": (nom, contenu)})
    assert r.status_code == 422 and r.json()["detail"]


# ---------- Routage par langue (phase 13) ----------
FR = ("Cette étude rétrospective a porté sur les patients admis dans le service de chirurgie de l'hôpital "
      "national de Niamey pendant une période de deux ans. " * 8).strip()
avec_fr = pytest.mark.skipif(not (ROOT / "models" / "detecteur_fr.joblib").exists(),
                             reason="détecteur français absent (phase 13)")


def test_predict_indique_langue_et_seuil(client):
    d = client.post("/predict", json={"texte": LONG}).json()
    assert d["langue"] == "en" and d["langue_detectee"] == "en" and 0 < d["seuil"] < 1


@avec_fr
def test_texte_francais_route_vers_detecteur_francais(client):
    sante = client.get("/health").json()
    assert set(sante["modeles"]) == {"en", "fr"}
    d = client.post("/predict", json={"texte": FR, "details": True}).json()
    assert d["langue"] == "fr" and d["langue_detectee"] == "fr"
    assert d["seuil"] == sante["modeles"]["fr"]["seuil"] and d["details"]["etapes"]


@avec_fr
def test_langue_forcee(client):
    d = client.post("/predict", json={"texte": FR, "langue": "en"}).json()
    assert d["langue"] == "en" and d["langue_detectee"] == "fr"


@avec_fr
def test_lot_mixte(client):
    res = client.post("/predict/batch", json={"textes": [LONG, FR, "court"]}).json()["resultats"]
    assert [r["langue"] for r in res] == ["en", "fr", "en"]
    assert res[2]["label"] == "Trop court"


def test_langue_invalide(client):
    assert client.post("/predict", json={"texte": LONG, "langue": "de"}).status_code == 422


@avec_fr
def test_detecteur_francais_insensible_a_la_mise_en_page(client):
    """Recoller un texte sur une seule ligne, ou le numéroter, ne change pas le verdict (phase 13 b)."""
    paragraphes = FR.replace(". ", ".\n\n")
    numerote = "\n".join(f"{i}. {l}" for i, l in enumerate(paragraphes.split("\n\n"), 1))
    p = [client.post("/predict", json={"texte": t}).json()["probabilite_ia"] for t in (FR, paragraphes, numerote)]
    assert max(p) - min(p) < 1e-6


# ---------- Sections d'un document : langue non reconnue ----------
TABLEAU = "Tableau 3 : 12,5 % ; 47,1 % ; 3,8 % ; 21 ; 64 ; 2019 ; 2020 ; 2021 ; p < 0,05 ; n = 312"


def test_section_langue_inconnue_sans_langue_document(client):
    """Sans langue de document (lot de textes indépendants), une langue non reconnue va au détecteur anglais."""
    from api.documents import detecter_langue
    assert detecter_langue(TABLEAU) == "inconnue"
    r = client.post("/predict/batch", json={"textes": [TABLEAU]}).json()["resultats"][0]
    assert r["langue"] == "en" and r["langue_detectee"] == "inconnue"


@avec_fr
def test_section_langue_inconnue_va_au_detecteur_du_document(client):
    res = client.post("/predict/batch", json={"textes": [FR, TABLEAU, LONG], "langue_document": "fr"}).json()["resultats"]
    assert [r["langue"] for r in res] == ["fr", "fr", "en"]   # une section reconnue garde sa propre langue
    assert [r["langue_detectee"] for r in res] == ["fr", "inconnue", "en"]
    seuil_fr = client.get("/health").json()["modeles"]["fr"]["seuil"]
    assert res[1]["seuil"] == seuil_fr


def test_langue_document_invalide(client):
    assert client.post("/predict/batch", json={"textes": [LONG], "langue_document": "de"}).status_code == 422
