"""Nettoyage des textes.

Deux niveaux :
- `nettoyer_document` : propre aux documents humains (en-têtes et pieds de page répétés, numéros de page,
  bibliographie, annexes, légendes, URL, courriels, citations) ;
- `normaliser` : appliqué À L'IDENTIQUE aux textes humains et IA (espaces, apostrophes, Markdown…).
  Sans cela, le détecteur apprendrait la mise en forme (artefacts d'extraction contre texte propre)
  au lieu du style d'écriture.
"""
import re
import unicodedata
from collections import Counter

TITRES_FIN = {
    "bibliographie": r"(bibliographie|r[ée]f[ée]rences(\s+bibliographiques)?|references|webographie|sitographie|sources)",
    "annexes": r"(annexes?)",
}


def _titre_section(motif: str) -> re.Pattern:
    # « 5. Références », « BIBLIOGRAPHIE », « Références : »… seuls sur leur ligne
    return re.compile(rf"^\s*(?:[IVX\d]+[.)-]?\s*)?{motif}\s*:?\s*$", re.IGNORECASE | re.MULTILINE)


def lignes_repetees(pages: list[str], seuil: float = 0.5, bord: int = 3) -> set[str]:
    """Lignes présentes en haut ou en bas d'au moins `seuil` des pages : en-têtes et pieds de page."""
    if len(pages) < 3:
        return set()
    compte = Counter()
    for page in pages:
        lignes = [l.strip() for l in page.splitlines() if l.strip()]
        bords = {re.sub(r"\d+", "#", l) for l in lignes[:bord] + lignes[-bord:]}
        compte.update(bords)
    return {l for l, n in compte.items() if n >= seuil * len(pages)}


INTRODUCTION = re.compile(
    r"^\s*(?:(?:chapitre|partie)\s+[\wIVX]+\s*[:.–-]?\s*)?(?:[IVX\d]+[.)-]?\s*)?introduction(?:\s+g[ée]n[ée]rale)?\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE)
# Lignes de métadonnées des pages de garde : jury, adresses, dates de soutenance (contiennent aussi des noms de personnes)
METADONNEES = re.compile(
    r"\b(jury|pr[ée]sident\s*(du jury)?\s*:|rapporteur|assesseur|examinateur|encadr(eur|ant|ée? par)|directeur de "
    r"(m[ée]moire|th[èe]se)|sous la direction|soutenue?\s+(le|publiquement|devant)|pr[ée]sent[ée]e?\s+(par|et soutenu)|"
    r"ann[ée]e\s+(acad[ée]mique|universitaire)|num[ée]ro d'ordre|b\.?\s?p\.?\s*\d|t[ée]l\.?\s*(/\s*fax)?\s*:|fax\s*:)",
    re.IGNORECASE)
LEGENDE = re.compile(r"^\s*[\[(]?\s*(figure|fig\.|tableau|table|graphique|sch[ée]ma|image|photo|source)\b", re.IGNORECASE)


def est_ligne_parasite(ligne: str) -> bool:
    """Lignes à retirer des documents humains : sommaire, numéros de page, métadonnées, légendes."""
    if re.search(r"\.{4,}|…{2,}|(?:\. ){4,}|_{4,}", ligne):                       # points de conduite du sommaire
        return True
    if re.fullmatch(r"[ivxlcdm]{1,7}\.?", ligne, re.IGNORECASE):                  # page en chiffres romains
        return True
    if METADONNEES.search(ligne):
        return True
    return bool(LEGENDE.match(ligne)) and len(ligne.split()) <= 30


def nettoyer_document(pages: list[str], couper_bibliographie=True, couper_annexes=True,
                      supprimer_citations=True, couper_pages_liminaires=True) -> str:
    repetees = lignes_repetees(pages)
    lignes = []
    for page in pages:
        for l in page.splitlines():
            s = l.strip()
            if re.sub(r"\d+", "#", s) in repetees:
                continue
            if re.fullmatch(r"[-–\u2014\s]*(page\s*)?\d+(\s*(/|sur)\s*\d+)?[-–\u2014\s]*", s, re.IGNORECASE):
                continue   # numéro de page
            if s and (est_formule(s) or est_ligne_parasite(s)):
                continue   # formule, tableau, sommaire, métadonnées, légende
            lignes.append(l)
        lignes.append("")   # fin de page = fin de paragraphe
    texte = "\n".join(lignes)

    # Pages liminaires (couverture, dédicace, remerciements, résumé, sommaire, listes) : tout ce qui précède
    # le titre « Introduction », s'il apparaît dans le premier tiers du document
    if couper_pages_liminaires:
        m = INTRODUCTION.search(texte)
        if m and m.start() < len(texte) * 0.35:
            texte = texte[m.end():]

    # Couper la fin du document (seulement dans sa seconde moitié, pour ne pas couper un sommaire)
    for cle, actif in (("bibliographie", couper_bibliographie), ("annexes", couper_annexes)):
        if actif:
            for m in _titre_section(TITRES_FIN[cle]).finditer(texte):
                if m.start() > len(texte) * 0.4:
                    texte = texte[: m.start()]
                    break

    texte = re.sub(r"https?://\S+|www\.\S+", "", texte)                       # URL
    texte = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", "", texte)                 # courriels
    texte = re.sub(r"(\+?\d{2,3}[\s.]?)?(\d{2}[\s.]?){4}\d{2}", "", texte)    # téléphones
    texte = TELEPHONE_EN_CONTEXTE.sub("", texte)                                 # « nous contacter au 96520767 »
    texte = re.sub(r"\bdoi:\s*\S+", "", texte, flags=re.IGNORECASE)
    if supprimer_citations:
        texte = re.sub(r"\[\d+(?:\s*[-,–]\s*\d+)*\]", "", texte)              # [12], [3-5]
        texte = re.sub(r"\[[^\[\]]{2,200}?\b(?:1[89]|20)\d{2}[a-z]?\]", "", texte)   # [Dupont et al., 2019 ; Wu, 2024]
        texte = PARENTHESE.sub(_sans_citation, texte)                          # (Dupont, 2019)
    texte = _supprimer_titres(texte)
    texte = _recoller_lignes(texte)
    # On ne garde que la prose : au moins 50 % de lettres (pas de tableau ni de liste de chiffres), et des phrases
    # (une page de garde, un sommaire ou une liste de mots-clés n'a presque pas de fin de phrase)
    paragraphes = [p for p in texte.split("\n\n") if _part_lettres(p) >= 0.5 and est_prose(p)]
    return normaliser("\n\n".join(paragraphes))


# Parenthèse courte, sans parenthèse imbriquée : recherche en temps linéaire. L'ancienne expression, avec des
# quantificateurs imbriqués, pouvait explorer un nombre exponentiel de découpages sur certains textes (blocage de
# plusieurs heures sur une thèse de médecine).
PARENTHESE = re.compile(r"\(([^()]{2,200})\)")
FIN_ANNEE = re.compile(r"\b(?:1[89]|20)\d{2}[a-z]?\s*$")


# Pages liminaires restées dans le corps d'un fichier (dédicace, remerciements, liste des enseignants, jury) :
# repérées segment par segment quand le titre « Introduction » n'a pas permis de les couper.
LIMINAIRE = re.compile(
    r"je d[ée]die|nous d[ée]dions|d[ée]dicace|remerciements?\b|nous remercions|je remercie|\bdoyen\b|"
    r"ma[iî]tres? de conf[ée]rences|ma[iî]tres? assistants?|professeurs? agr[ée]g[ée]s|chefs? de services?|"
    r"secr[ée]taire principal|par d[ée]lib[ée]ration|aucune approbation|nos ma[iî]tres? et juges|membres? du jury|"
    r"pr[ée]sident du jury|que dieu|allah|à ma (?:m[èe]re|ch[èe]re)|à mon p[èe]re|ann[ée]e (?:universitaire|acad[ée]mique)|"
    r"soutenue? publiquement|liste des (?:tableaux|figures|abr[ée]viations|sigles)|table des mati[èe]res|"
    r"(?:cher|ch[èe]re|honorable|notre) ma[iî]tre|profonde gratitude|veuillez (?:accepter|trouver|recevoir)|"
    r"accept(?:é|er|ant) de (?:juger|diriger|pr[ée]sider|si[ée]ger)|(?:trouvez|recevez) ici|mes sinc[èe]res|"
    r"ce modeste travail|cet humble travail|je d[ée]die ce travail|[àa] mes (?:fr[èe]res|s[œo]eurs|parents|amis)|"
    r"(?:ce|mon|notre) travail est d[ée]di[ée]|chers? parents|tr[èe]s mis[ée]ricordieux|in m[ée]mori[au]m|"
    r"bon dieu|vos pri[èe]res|que la paix et la b[ée]n[ée]diction|puisse dieu|"
    r"[àa] ma (?:s[œo]eur|femme|tante|grand-m[èe]re)|[àa] mes (?:enfants|tantes|oncles|cousins)|"
    r"t'est (?:sp[ée]cialement )?d[ée]di[ée]|toute ma reconnaissance|je promets et je jure|parjure|"
    r"sinc[èe]res remerciements|nous vous remercions|tu as [ée]t[ée] (?:un|une|mon|ma)|mes amiti[ée]s|"
    r"le jour o[uù] tu liras|[àa] mes camarades|[àa] son excellence", re.IGNORECASE)

# Numéros à 8 chiffres (Niger) : reconnus seulement après « tél », « contacter au »… (sinon : années, effectifs)
TELEPHONE_EN_CONTEXTE = re.compile(
    r"(?:t[ée]l(?:[ée]phone)?|cell?|portable|mobile|whatsapp|contact(?:er|ez)?|joindre|appel(?:er|ez))\b\W{0,4}"
    r"(?:au\s+|nous\s+au\s+)?(?:\+?227[\s.]?)?\d{2}(?:[\s.]?\d{2}){3}"
    r"(?:\s*[/,-]\s*(?:\+?227[\s.]?)?\d{2}(?:[\s.]?\d{2}){3})*", re.IGNORECASE)


def est_liminaire(texte: str, seuil: int = 2) -> bool:
    """Deux marqueurs ou plus : dédicace, remerciements, liste des enseignants… (noms propres, pas de prose argumentative)."""
    return len(LIMINAIRE.findall(texte)) >= seuil


CARACTERES_ATTENDUS = set("€œŒ°«»’…–\u2014")


def qualite_texte(texte: str) -> str | None:
    """Raison pour laquelle un segment est inexploitable, ou None s'il est correct.

    Certains PDF « natifs » contiennent une couche texte issue d'un OCR de mauvaise qualité réalisé lors de la
    numérisation (caractères asiatiques, mots collés), d'autres une mise en page en colonnes que l'extraction
    entremêle. Garder ces segments apprendrait au détecteur que « texte corrompu = humain ».
    """
    from .langue import MOTS_FR

    mots = re.findall(r"\w+", texte.lower())
    if not mots:
        return "vide"
    etranges = sum(1 for c in texte if ord(c) > 0x2FF and not "\u2010" <= c <= "\u206f" and c not in CARACTERES_ATTENDUS)
    if etranges / len(texte) > 0.005:
        return "caractères parasites (OCR défectueux)"
    if sum(len(m) > 18 for m in mots) / len(mots) > 0.02:
        return "mots collés (OCR défectueux)"
    if sum(m in MOTS_FR for m in mots) / len(mots) < 0.15:
        return "pas de prose (références, journal système…)"
    paragraphes = [p for p in texte.split("\n\n") if p.strip()]
    if len(paragraphes) >= 10 and sum(len(p.split()) <= 2 for p in paragraphes) / len(paragraphes) > 0.15:
        return "fragments (colonnes ou tableau)"
    return None


def _sans_citation(m: re.Match) -> str:
    """(Dupont, 2019), (Diallo et al., 2021 ; Moussa, 2019) → supprimée ; (entre 2010 et 2015) → conservée."""
    contenu = m.group(1).strip()
    if contenu[:1].isupper() and FIN_ANNEE.search(contenu) and len(contenu.split()) <= 25:
        return ""
    return m.group(0)


SYMBOLES_MATH = set("=∑∏∫∈∉∣⊤′≤≥±×÷√∞∂∇→←⇒≈≠∝αβγδεθλμπσφχψω")


def est_formule(ligne: str) -> bool:
    """Ligne issue d'une formule ou d'un tableau : symboles mathématiques ou majorité de « mots » d'une ou deux lettres."""
    if ligne.count("|") >= 2 or ligne.count("\t") >= 2:   # ligne de tableau (Markdown, texte tabulé)
        return True
    if sum(c in SYMBOLES_MATH for c in ligne) >= 2:
        return True
    jetons = ligne.split()
    if len(jetons) < 4:
        return False
    courts = sum(len(re.sub(r"[^\wÀ-ÿ]", "", j)) <= 2 for j in jetons)
    return courts / len(jetons) > 0.6


def _supprimer_titres(texte: str) -> str:
    """Retire les titres de section : ligne courte, sans ponctuation finale, qui ouvre un nouveau bloc de texte.

    Les textes IA sont générés sans titre : les garder dans les textes humains serait un raccourci pour le modèle.
    """
    lignes = texte.split("\n")
    garder = []
    for i, l in enumerate(lignes):
        s = l.strip()
        precedente = lignes[i - 1].strip() if i else ""
        suivante = next((x.strip() for x in lignes[i + 1:] if x.strip()), "")
        titre = (bool(s) and len(s.split()) <= 8 and not re.search(r"[.,;:!?»)]$", s)
                 and (s[0].isupper() or s[0].isdigit() or s[0] == "#")
                 and (not precedente or re.search(r"[.:!?»]$", precedente) is not None)
                 and (suivante[:1].isupper() or suivante[:1].isdigit()))
        if not titre:
            garder.append(l)
    return "\n".join(garder)


def _recoller_lignes(texte: str) -> str:
    """Recolle les mots coupés en fin de ligne et les lignes d'un même paragraphe."""
    texte = re.sub(r"([a-zà-ÿ])-\n\s*([a-zà-ÿ])", r"\1\2", texte)            # « déve-\nloppement »
    texte = re.sub(r"\n{2,}", "\n\n", texte)
    paragraphes = []
    for p in texte.split("\n\n"):
        lignes = [l.strip() for l in p.splitlines() if l.strip()]
        paragraphes.append(" ".join(lignes))
    return "\n\n".join(paragraphes)


def est_prose(paragraphe: str) -> bool:
    mots = len(paragraphe.split())
    fins = len(re.findall(r"[.!?;»](?:\s|$)", paragraphe))   # « ; » termine les éléments de liste rédigés
    return mots < 30 or fins >= mots / 60


def _part_lettres(texte: str) -> float:
    s = re.sub(r"\s", "", texte)
    return sum(c.isalpha() for c in s) / len(s) if s else 0.0


# Caractères remplacés avant toute autre normalisation (écrits en échappements : plusieurs sont invisibles)
REMPLACEMENTS = {
    "\u00a0": " ", "\u202f": " ", "\u2009": " ",             # espaces insécables et fines
    "\u2019": "'", "\u2018": "'", "\u201c": "« ", "\u201d": " »",
    "\u2026": "...", "\u00ad": "",                            # points de suspension, trait d'union conditionnel
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st",  # ligatures PDF
}


def normaliser(texte: str) -> str:
    """Normalisation commune aux textes humains et IA."""
    texte = unicodedata.normalize("NFC", texte)
    for ancien, nouveau in REMPLACEMENTS.items():
        texte = texte.replace(ancien, nouveau)
    texte = re.sub(r"\*\*|__|`|^#{1,6}\s*", "", texte, flags=re.MULTILINE)  # Markdown
    texte = re.sub(r"^\s*(?:[-*+•▪◦●]|\d+[.)])\s+", "", texte, flags=re.MULTILINE)  # puces (« + » : puce lue par OCR)
    texte = re.sub(r"[ \t]+", " ", texte)
    texte = re.sub(r" +([,.])", r"\1", texte)
    texte = re.sub(r"\s*\n\s*\n\s*", "\n\n", texte)
    texte = re.sub(r"(?<!\n)\n(?!\n)", " ", texte)
    return texte.strip()


def uniformiser_tirets(texte: str) -> str:
    """Remplace les tirets de ponctuation (cadratin, demi-cadratin, trait d'union entre espaces) par une virgule,
    et le demi-cadratin d'un intervalle (« 1990–2000 ») par un trait d'union. Appliqué aux deux classes à l'export :
    sur le corpus de l'UAM, ces tirets étaient environ dix fois plus fréquents dans les textes humains.
    Les traits d'union des mots composés (« peut-être ») ne changent pas."""
    texte = re.sub(r"(?<=\w)[\u2013\u2014](?=\w)", lambda m: "-" if m.string[m.start() - 1].isdigit() else ", ", texte)
    texte = re.sub(r"^[ \t]*[\u2013\u2014-][ \t]+", "", texte, flags=re.MULTILINE)          # tiret de dialogue ou de liste
    texte = re.sub(r"[ \t]*[\u2013\u2014][ \t]*|[ \t]+-[ \t]+", ", ", texte)
    texte = re.sub(r",\s*(?=[,.;:!?)»])", "", texte)                                       # « , . » ou « , , »
    texte = re.sub(r"\(\s*,\s*", "(", texte)
    texte = re.sub(r"«\s*,\s*", "« ", texte)
    texte = re.sub(r"(^|\n),\s*", r"\1", texte)
    return re.sub(r"[ \t]{2,}", " ", texte)


PREAMBULES = re.compile(r"^\s*(voici|bien sûr|certainement|d'accord|ci-dessous)[^\n]{0,160}?:\s*\n+", re.IGNORECASE)


def nettoyer_sortie_ia(texte: str) -> str:
    """Retire ce que les LLM ajoutent autour du texte demandé (préambule, titre, guillemets englobants)."""
    texte = PREAMBULES.sub("", texte.strip())
    lignes = texte.split("\n")
    if lignes and len(lignes[0].split()) <= 12 and not lignes[0].rstrip().endswith((".", "!", "?")) and len(lignes) > 1:
        texte = "\n".join(lignes[1:])          # titre isolé en première ligne
    texte = texte.strip().strip('"«»').strip()
    return normaliser(texte)
