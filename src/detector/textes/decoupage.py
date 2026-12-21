"""Découpage des documents humains en segments homogènes (par défaut 200 à 400 mots).

Les segments suivent les paragraphes ; un paragraphe trop long est coupé entre deux phrases.
"""
import re

FIN_PHRASE = re.compile(r"(?<=[.!?»])\s+(?=[A-ZÀ-Ý«])")


def compter_mots(texte: str) -> int:
    return len(texte.split())


def _phrases(paragraphe: str) -> list[str]:
    return [p for p in FIN_PHRASE.split(paragraphe) if p.strip()]


def decouper(texte: str, mots_min: int = 200, mots_max: int = 400) -> list[str]:
    unites = []   # paragraphes, ou phrases des paragraphes trop longs
    for p in (p.strip() for p in texte.split("\n\n")):
        if not p:
            continue
        if compter_mots(p) <= mots_max:
            unites.append((p, True))
        else:
            unites.extend((ph, False) for ph in _phrases(p))

    segments, courant, n = [], [], 0
    unites.reverse()   # pile : un paragraphe peut être remis en phrases pendant le parcours
    while unites:
        unite, est_paragraphe = unites.pop()
        m = compter_mots(unite)
        if m > mots_max:            # phrase géante (texte mal ponctué) : on l'écarte
            continue
        if n + m > mots_max:
            if n >= mots_min:
                segments.append(courant)
                courant, n = [], 0
            elif est_paragraphe and len(_phrases(unite)) > 1:
                # Segment encore trop court : on le complète phrase par phrase au lieu de dépasser mots_max
                unites.extend(reversed([(ph, False) for ph in _phrases(unite)]))
                continue
            else:                   # impossible d'atteindre mots_min sans dépasser mots_max : on repart de cette unité
                courant, n = [], 0
        courant.append((unite, est_paragraphe))
        n += m
    if courant and n >= mots_min:
        segments.append(courant)

    # Les paragraphes sont séparés par une ligne vide, les phrases d'un même paragraphe par un espace
    resultat = []
    for seg in segments:
        texte_seg = ""
        for i, (u, est_par) in enumerate(seg):
            if i == 0:
                texte_seg = u
            else:
                texte_seg += ("\n\n" if est_par or seg[i - 1][1] else " ") + u
        resultat.append(texte_seg)
    return resultat
