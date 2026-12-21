"""Détection légère de la langue par les mots-outils (même méthode que l'interface du détecteur)."""
import re

MOTS_FR = set(("le la les de des du un une et est que qui dans pour pas sur au aux avec ce cette ces sont il elle "
               "ils elles nous vous on mais ou donc je tu leur leurs être avoir plus comme son sa ses se ne").split())
MOTS_EN = set(("the and of to is in that it for was on are with as be this have not but you they we at by from or "
               "an their which would can will there what about if has been his her its").split())


def detecter_langue(texte: str) -> str:
    """« fr », « en » ou « inconnue » (texte trop court ou ambigu)."""
    mots = re.findall(r"[a-zà-öø-ÿœ']+", texte.lower())
    fr = en = 0
    for m in mots:
        base = re.sub(r"^(l|d|j|qu|n|s|c|m|t)'", "", m)
        if m in MOTS_FR or base in MOTS_FR or re.match(r"^(l|d|j|qu|n|s|c)'", m):
            fr += 1
        if m in MOTS_EN:
            en += 1
    if fr + en < 5:
        return "inconnue"
    if en >= 2 * fr:
        return "en"
    return "fr" if fr >= 2 * en else "inconnue"
