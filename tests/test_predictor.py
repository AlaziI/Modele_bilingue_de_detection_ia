"""Tests du détecteur final (ignorés si models/detecteur_final.joblib n'existe pas)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
MODELE = ROOT / "models" / "detecteur_final.joblib"
pytestmark = pytest.mark.skipif(not MODELE.exists(), reason="modèle final absent (phase 8)")

LONG = ("In conclusion, limiting car usage offers numerous benefits for communities. " * 30).strip()


@pytest.fixture(scope="module")
def det():
    import joblib
    return joblib.load(MODELE)


def test_format_de_sortie(det):
    (r,) = det.predire([LONG])
    assert 0 <= r["probabilite_ia"] <= 1
    assert r["label"] in {"IA", "Humain"}
    assert r["fiable"] is True and r["n_mots"] == len(LONG.split())
    assert set(r["modeles"]) == {"mnb", "sgd", "lgb", "cat"}


def test_textes_courts(det):
    court, moyen = "Too short.", " ".join(["word"] * 100)
    r_court, r_moyen = det.predire([court, moyen])
    assert r_court["label"] == "Trop court" and r_court["probabilite_ia"] is None
    assert r_moyen["probabilite_ia"] is not None and r_moyen["fiable"] is False


def test_ordre_conserve_en_lot(det):
    textes = [LONG, "short", LONG.replace("car", "bike")]
    lot = det.predire(textes)
    assert [r["n_mots"] for r in lot] == [len(t.split()) for t in textes]
    assert lot[0]["probabilite_ia"] == pytest.approx(det.predire([LONG])[0]["probabilite_ia"], abs=1e-9)


def test_explication(det):
    e = det.expliquer(LONG, k=5)
    assert len(e["vers_ia"]) <= 5 and len(e["vers_humain"]) <= 5
    assert all(x["contribution"] > 0 for x in e["vers_ia"])
    assert all(x["contribution"] < 0 for x in e["vers_humain"])
