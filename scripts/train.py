"""Entraîne et évalue le détecteur depuis le terminal.

Exemples :
    python scripts/train.py --profil rapide
    python scripts/train.py --profil complet
    python scripts/train.py --profil rapide --sample 0.05 --no-save   # test de fumée
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from detector.config import get_config  # noqa: E402
from detector.train import run  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--profil", choices=["rapide", "complet"], default="rapide")
parser.add_argument("--sample", type=float, help="fraction du corpus (remplace celle du profil)")
parser.add_argument("--no-save", action="store_true", help="ne pas sauvegarder modèle et rapports")
args = parser.parse_args()

cfg = get_config(args.profil)
if args.sample:
    cfg = replace(cfg, sample_frac=args.sample)
run(cfg, nom=args.profil, save=not args.no_save)
