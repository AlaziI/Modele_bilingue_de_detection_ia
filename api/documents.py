"""Extraction du texte d'un document déposé dans l'interface (PDF, Word, OpenDocument, RTF, texte).

S'appuie sur le paquet detector.textes (src/detector/textes) : pdftotext pour les PDF,
python-docx pour .docx, LibreOffice pour .doc / .odt / .rtf, puis le même nettoyage que pour le corpus
(en-têtes et pieds de page répétés, numéros de page, lignes coupées, pages liminaires, bibliographie).

Le fichier est écrit dans un dossier temporaire le temps de la lecture, puis supprimé : rien n'est conservé.
Chaque étape est chronométrée : l'interface anime l'extraction avec les durées réelles.
"""
import sys
import tempfile
import time
from pathlib import Path

from .config import MAX_CARACTERES, MAX_TEXTES_LOT, ROOT

sys.path.insert(0, str(ROOT / "src"))
from detector.textes.decoupage import compter_mots, decouper  # noqa: E402
from detector.textes.extraction import extraire  # noqa: E402
from detector.textes.langue import detecter_langue  # noqa: E402
from detector.textes.nettoyage import nettoyer_document, normaliser  # noqa: E402

FORMATS = {
    ".txt": "Texte", ".md": "Texte (Markdown)", ".pdf": "PDF", ".docx": "Word", ".doc": "Word 97-2003",
    ".odt": "OpenDocument", ".rtf": "RTF",
}
OUTILS = {".pdf": "pdftotext (Poppler)", ".docx": "python-docx", ".doc": "LibreOffice", ".odt": "LibreOffice",
          ".rtf": "LibreOffice", ".txt": "lecture directe", ".md": "lecture directe"}
MOTS_SECTION = (250, 450)        # sections d'un document long : la longueur fiable du modèle est 200 mots


class DocumentInvalide(ValueError):
    pass


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


def extraire_document(nom: str, contenu: bytes) -> dict:
    ext = Path(nom).suffix.lower()
    if ext not in FORMATS:
        raise DocumentInvalide(f"Format non pris en charge ({ext or 'sans extension'}). "
                               f"Formats acceptés : {', '.join(sorted(FORMATS))}.")
    if not contenu:
        raise DocumentInvalide("Le fichier est vide.")
    etapes = [{"id": "reception", "titre": "Réception du fichier",
               "detail": f"{FORMATS[ext]} · {len(contenu) / 1024:.0f} Ko", "duree_ms": 0.0}]

    # 1. Lecture du format
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        chemin = Path(tmp) / f"document{ext}"     # nom neutre : le nom d'origine n'est jamais utilisé comme chemin
        chemin.write_bytes(contenu)
        ext_lu = extraire(chemin, ocr=False)
    if ext_lu.methode in ("erreur", "non lu"):
        raise DocumentInvalide(" ".join(ext_lu.avertissements) or "Lecture impossible.")
    if ext_lu.methode == "scanné":
        raise DocumentInvalide("Ce PDF est une image scannée : il ne contient pas de texte lisible. "
                               "Utilisez une version numérique du document.")
    brut = ext_lu.texte
    n_brut = compter_mots(brut)
    pages = len(ext_lu.pages)
    etapes.append({"id": "lecture", "titre": "Lecture du format",
                   "detail": f"{OUTILS[ext]} · {pages} page{'s' if pages > 1 else ''} · {n_brut:,} mots bruts".replace(",", " "),
                   "duree_ms": _ms(t0)})
    if n_brut == 0:
        raise DocumentInvalide("Aucun texte n'a été trouvé dans ce document.")

    # 2. Nettoyage (identique au corpus) ; repli sur le texte brut normalisé s'il ne reste presque rien
    t0 = time.perf_counter()
    texte = nettoyer_document(ext_lu.pages, couper_bibliographie=True, couper_annexes=True,
                              supprimer_citations=False, couper_pages_liminaires=True)
    if compter_mots(texte) < min(50, n_brut):
        texte = normaliser(brut).strip()
    n_mots = compter_mots(texte)
    retires = max(n_brut - n_mots, 0)
    etapes.append({"id": "nettoyage", "titre": "Nettoyage",
                   "detail": f"en-têtes, numéros de page, sommaire, bibliographie · {retires:,} mots retirés".replace(",", " "),
                   "duree_ms": _ms(t0)})

    # 3. Langue et découpage en sections (documents longs)
    t0 = time.perf_counter()
    langue = detecter_langue(texte)
    sections = []
    if len(texte) > MAX_CARACTERES or n_mots > 1200:
        sections = decouper(texte, *MOTS_SECTION)
        if len(sections) > MAX_TEXTES_LOT:   # échantillon régulier sur tout le document
            pas = len(sections) / MAX_TEXTES_LOT
            sections = [sections[int(i * pas)] for i in range(MAX_TEXTES_LOT)]
    etapes.append({"id": "preparation", "titre": "Langue et découpage",
                   "detail": {"fr": "français", "en": "anglais"}.get(langue, "langue non reconnue")
                             + (f" · {len(sections)} sections" if sections else " · un seul bloc"),
                   "duree_ms": _ms(t0)})

    return {"nom": nom, "format": FORMATS[ext], "pages": pages, "n_mots_brut": n_brut, "n_mots": n_mots,
            "langue": langue, "texte": texte[:MAX_CARACTERES] if not sections else texte,
            "tronque": not sections and len(texte) > MAX_CARACTERES,
            "sections": sections, "avertissements": [a for a in ext_lu.avertissements if "Diaporama" not in a],
            "etapes": etapes}
