"""Paramètres de l'API, modifiables par variables d'environnement."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODELE = Path(os.getenv("DETECTEUR_MODELE", ROOT / "models" / "detecteur_final.joblib"))
# Détecteur français (phase 13), entraîné sur les travaux de l'UAM : facultatif, l'API reste anglaise sans lui
MODELE_FR = Path(os.getenv("DETECTEUR_MODELE_FR", ROOT / "models" / "detecteur_fr.joblib"))
# Origines autorisées à appeler l'API depuis un navigateur (interface React en développement)
CORS_ORIGINES = os.getenv("CORS_ORIGINES", "http://localhost:5173,http://127.0.0.1:5173").split(",")
MAX_CARACTERES = int(os.getenv("MAX_CARACTERES", 20_000))   # ~3 500 mots, bien au-delà des essais du corpus
MAX_TEXTES_LOT = int(os.getenv("MAX_TEXTES_LOT", 100))
# Taille maximale d'une requête : 100 textes × 20 000 caractères, chacun pouvant occuper jusqu'à
# 6 octets en JSON (échappement \uXXXX), soit 12 Mo.
MAX_OCTETS = int(os.getenv("MAX_OCTETS", 6 * MAX_TEXTES_LOT * MAX_CARACTERES))
# Interface compilée (npm run build), servie par l'API si elle existe
FRONTEND_DIST = Path(os.getenv("FRONTEND_DIST", ROOT / "frontend" / "dist"))
