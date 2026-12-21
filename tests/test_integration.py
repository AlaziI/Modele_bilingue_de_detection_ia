"""Test d'intégration de bout en bout : vrai serveur uvicorn, vraies requêtes HTTP.

Complète tests/test_api.py (qui appelle l'application en mémoire) : vérifie le démarrage réel,
le chargement du modèle, l'interface compilée et l'arrêt propre.
"""
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "detecteur_final.joblib").exists(),
                                reason="modèle final absent (phase 8)")
LONG = ("In conclusion, limiting car usage offers numerous benefits for communities. " * 30).strip()


def port_libre() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def serveur():
    port = port_libre()
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1",
                             "--port", str(port), "--log-level", "warning"], cwd=ROOT)
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            if httpx.get(url + "/health").json()["statut"] == "ok":
                break
        except httpx.TransportError:
            time.sleep(0.25)
    else:
        proc.kill()
        pytest.fail("le serveur n'a pas démarré en 30 s")
    yield url
    proc.terminate()
    # uvicorn s'arrête proprement puis renvoie le signal reçu : code 0 ou -SIGTERM selon la version
    assert proc.wait(timeout=10) in (0, -signal.SIGTERM), "arrêt du serveur non propre"


def test_parcours_complet(serveur):
    sante = httpx.get(serveur + "/api/health").json()
    r = httpx.post(serveur + "/api/predict", json={"texte": LONG, "expliquer": True}).json()
    assert r["label"] in {"IA", "Humain"} and (r["probabilite_ia"] >= sante["seuil"]) == (r["label"] == "IA")
    lot = httpx.post(serveur + "/api/predict/batch", json={"textes": [LONG] * 50}, timeout=30).json()
    assert len(lot["resultats"]) == 50 and lot["duree_ms"] < 10_000


def test_requetes_concurrentes(serveur):
    """10 requêtes simultanées : le calcul s'exécute dans un pool de threads, aucune ne doit échouer."""
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(10) as pool:
        reps = list(pool.map(lambda _: httpx.post(serveur + "/predict", json={"texte": LONG}, timeout=30),
                             range(10)))
    assert all(r.status_code == 200 for r in reps)
    assert len({round(r.json()["probabilite_ia"], 9) for r in reps}) == 1   # résultat déterministe


@pytest.mark.skipif(not (ROOT / "frontend" / "dist" / "index.html").exists(), reason="interface non compilée")
def test_interface_et_ressources(serveur):
    page = httpx.get(serveur + "/")
    assert page.status_code == 200
    for ressource in __import__("re").findall(r'(?:src|href)="(/assets/[^"]+)"', page.text):
        assert httpx.get(serveur + ressource).status_code == 200
