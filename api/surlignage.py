"""Document d'origine avec les sections jugées IA surlignées en rose (« Inclure les détails » du rapport).

Le document est rendu dans son format d'origine chaque fois que c'est possible, sans toucher à son contenu :
- Word (.docx) : seul le surlignage des passages concernés change (le reste de la mise en forme est conservé) ;
- PDF : des annotations de surlignage sont posées au-dessus du texte ; le contenu des pages n'est pas modifié ;
- .doc, .odt, .rtf : LibreOffice convertit le document en .docx, qui est surligné puis reconverti dans son format
  d'origine (repli sur le .docx si la reconversion échoue) ;
- texte (.txt, .md) ou texte collé : un fichier texte ne peut pas porter de couleur ; le texte est recopié tel
  quel, ligne par ligne, dans un document Word (.docx) où les sections sont surlignées.

Les sections analysées viennent du texte NETTOYÉ (en-têtes, numéros de page, bibliographie retirés, lignes
recollées) : on ne peut donc pas les chercher telles quelles dans le document. Chaque section est retrouvée
mot à mot : les deux textes sont réduits à leurs mots (minuscules, ligatures et caractères de compatibilité
normalisés), puis la section est placée là où le plus de suites de 4 mots coïncident (« vote » par décalage), puis suivie suite par suite.
Les éléments retirés au nettoyage, à l'intérieur d'une section, sont surlignés avec elle.

Comme pour /extraire, le fichier n'est écrit que dans un dossier temporaire, supprimé aussitôt.
"""
import io
import os
import re
import signal
import shutil
import subprocess
import tempfile
import unicodedata
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

K = 4                      # longueur des suites de mots comparées
FREQUENCE_MAX = 200        # suite trop fréquente dans le document (texte répétitif) : pas un indice de position
COUVERTURE_MIN = 0.25      # part minimale des suites de la section retrouvées pour la déclarer localisée
SAUT = 80                  # mots retirés au plus, d'un seul tenant, par le nettoyage à l'intérieur d'une section
MOT = re.compile(r"[\w\u00ad]+")
CONVERSION_LO = {".odt": "odt", ".doc": "doc:MS Word 97", ".rtf": "rtf"}
TYPES_MIME = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".doc": "application/msword",
    ".odt": "application/vnd.oasis.opendocument.text",
    ".rtf": "application/rtf",
}
# Rose clair des sections surlignées (#FFC7CE), le même dans tous les formats ; en PDF, appliqué en mode
# « produit » (Multiply) : le texte noir reste noir et lisible
ROSE_WORD = "FFC7CE"
ROSE_PDF = "1 0.78 0.808"
FORMATS = {".pdf", ".docx", ".doc", ".odt", ".rtf", ".txt", ".md"}


class SurlignageImpossible(ValueError):
    pass


@dataclass
class Section:
    texte: str
    probabilite: float | None = None


@dataclass
class Surligne:
    contenu: bytes
    extension: str           # extension du fichier rendu (celle d'origine, sauf texte → .docx)
    trouvees: int            # sections retrouvées dans le document
    total: int
    note: str = ""           # explication quand le format de sortie diffère de celui d'origine


# ---------------------------------------------------------------------------------------------------------
# Localisation des sections dans le document
# ---------------------------------------------------------------------------------------------------------

def normaliser_mot(mot: str) -> str:
    return unicodedata.normalize("NFKC", mot.replace("\u00ad", "")).lower()


def mots(texte: str) -> list[tuple[str, int, int]]:
    """Mots du texte : (forme normalisée, début, fin) ; les positions sont celles du texte d'origine."""
    resultat = []
    for m in MOT.finditer(texte):
        forme = normaliser_mot(m.group())
        if forme:
            resultat.append((forme, m.start(), m.end()))
    return resultat


class Localisateur:
    """Retrouve des passages (sections nettoyées) dans la suite des mots d'un document."""

    def __init__(self, mots_document: list[str]):
        self.n = len(mots_document)
        self.index = defaultdict(list)
        for i in range(self.n - K + 1):
            self.index[tuple(mots_document[i:i + K])].append(i)

    def localiser(self, texte: str) -> tuple[int, int] | None:
        """(premier mot, dernier mot + 1) du passage dans le document, ou None s'il n'est pas retrouvé."""
        s = [f for f, _, _ in mots(texte)]
        n_suites = len(s) - K + 1
        if n_suites < 1:
            return None
        coups = defaultdict(list)   # position dans la section → positions dans le document
        for j in range(n_suites):
            positions = self.index.get(tuple(s[j:j + K]), ())
            if positions and len(positions) <= FREQUENCE_MAX:
                coups[j].extend(positions)
        if not coups:
            return None
        # Ancre : le décalage (position dans le document − position dans la section) le plus fréquent.
        d0 = Counter(p - j for j, ps in coups.items() for p in ps).most_common(1)[0][0]
        ancres = sorted(j for j, ps in coups.items() if j + d0 in ps)
        ancre = ancres[len(ancres) // 2]
        # Puis on suit la section dans les deux sens, suite par suite. Le nettoyage a retiré des mots (en-têtes,
        # numéros de page, titres, URL) : en avançant, le décalage peut augmenter d'un coup (SAUT mots au plus),
        # jamais diminuer de plus de quelques mots. Parmi les positions possibles, la plus proche du décalage courant.
        retenus = {ancre: ancre + d0}
        for sens in (1, -1):
            d = d0
            for j in range(ancre + sens, n_suites if sens > 0 else -1, sens):
                bas, haut = (d - 3, d + SAUT) if sens > 0 else (d - SAUT, d + 3)
                possibles = sorted((p - j for p in coups.get(j, ()) if bas <= p - j <= haut), key=lambda x: abs(x - d))
                for d2 in possibles:
                    # Un nouveau décalage doit être confirmé par les suites voisines (sinon : une expression
                    # fréquente retrouvée ailleurs dans le document)
                    voisines = range(j + sens, j + 5 * sens, sens)
                    if abs(d2 - d) <= 3 or sum(jj + d2 in coups.get(jj, ()) for jj in voisines) >= 2:
                        d = d2
                        retenus[j] = j + d
                        break
        if len(retenus) < max(1, COUVERTURE_MIN * n_suites):
            return None
        j1, j2 = min(retenus), max(retenus)
        debut = max(retenus[j1] - j1, 0)
        fin = min(retenus[j2] + len(s) - j2, self.n)
        return (debut, fin) if fin > debut else None


def localiser_sections(mots_document: list[str], sections: list[Section]) -> list[tuple[int, int, Section]]:
    loc = Localisateur(mots_document)
    plages = []
    for section in sections:
        plage = loc.localiser(section.texte)
        if plage:
            plages.append((*plage, section))
    return plages


def _fusionner(intervalles: list[tuple[int, int]]) -> list[tuple[int, int]]:
    resultat = []
    for a, b in sorted(intervalles):
        if resultat and a <= resultat[-1][1]:
            resultat[-1] = (resultat[-1][0], max(resultat[-1][1], b))
        else:
            resultat.append((a, b))
    return resultat


# ---------------------------------------------------------------------------------------------------------
# Word (.docx)
# ---------------------------------------------------------------------------------------------------------

def _paragraphes_docx(document) -> list[tuple[str, list[tuple[object, int, int]]]]:
    """Pour chaque paragraphe (corps, tableaux, zones de texte) : (texte, [(élément w:r, début, fin)])."""
    from docx.oxml.ns import qn
    from docx.text.run import Run

    W_P, W_R = qn("w:p"), qn("w:r")
    paragraphes = []
    for p in document.element.body.iter(W_P):
        runs, texte = [], ""
        for r in p.iter(W_R):
            parent = r.getparent()
            while parent is not None and parent.tag != W_P:   # w:r d'une zone de texte imbriquée : pas ce paragraphe
                parent = parent.getparent()
            if parent is not p:
                continue
            t = Run(r, None).text
            runs.append((r, len(texte), len(texte) + len(t)))
            texte += t
        paragraphes.append((texte, runs))
    return paragraphes


def _decoupable(r) -> bool:
    """Le run ne contient que du texte (pas de champ, d'image, de note…) : on peut le couper en morceaux."""
    from docx.oxml.ns import qn

    simples = {qn("w:rPr"), qn("w:t"), qn("w:tab"), qn("w:cr")}
    for enfant in r:
        if enfant.tag == qn("w:br"):
            if enfant.get(qn("w:type")) not in (None, "textWrapping"):
                return False
        elif enfant.tag not in simples:
            return False
    return True


def _surligner_run(r, morceaux: list[tuple[int, int]], longueur: int) -> None:
    """Surligne les plages `morceaux` (positions dans le texte du run) en coupant le run si nécessaire."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.text.run import Run

    def rose(element):
        """Fond rose clair (trame du caractère) : la palette de surlignage de Word n'a pas de rose clair."""
        rpr = element.get_or_add_rPr()
        for ancien in rpr.findall(qn("w:shd")) + rpr.findall(qn("w:highlight")):   # sinon il masquerait le rose
            rpr.remove(ancien)
        shd = OxmlElement("w:shd")
        for nom, valeur in (("w:val", "clear"), ("w:color", "auto"), ("w:fill", ROSE_WORD)):
            shd.set(qn(nom), valeur)
        rpr.insert_element_before(shd, *(f"w:{t}" for t in (
            "fitText", "vertAlign", "rtl", "cs", "em", "lang", "eastAsianLayout", "specVanish", "oMath")))

    if morceaux == [(0, longueur)] or not _decoupable(r):
        rose(r)
        return
    texte = Run(r, None).text
    bornes, pos = [], 0
    for a, b in morceaux:
        if a > pos:
            bornes.append((pos, a, False))
        bornes.append((a, b, True))
        pos = b
    if pos < longueur:
        bornes.append((pos, longueur, False))
    for a, b, surligne in bornes:
        copie = deepcopy(r)
        Run(copie, None).text = texte[a:b]
        if surligne:
            rose(copie)
        r.addprevious(copie)
    r.getparent().remove(r)


def surligner_docx(contenu: bytes, sections: list[Section]) -> tuple[bytes, int]:
    import docx

    try:
        document = docx.Document(io.BytesIO(contenu))
    except Exception as e:
        raise SurlignageImpossible(f"Document Word illisible : {e}")
    paragraphes = _paragraphes_docx(document)
    jetons = []   # (forme, n° de paragraphe, début, fin)
    for i, (texte, _) in enumerate(paragraphes):
        jetons.extend((f, i, a, b) for f, a, b in mots(texte))
    plages = localiser_sections([j[0] for j in jetons], sections)

    # Plages de caractères à surligner, paragraphe par paragraphe (tout le texte entre le premier et le dernier mot)
    a_surligner = defaultdict(list)
    for debut, fin, _ in plages:
        _, p1, c1, _ = jetons[debut]
        _, p2, _, c2 = jetons[fin - 1]
        # Ponctuation collée au premier et au dernier mot (« ( », « . », « » ») : surlignée avec eux
        while c1 > 0 and not paragraphes[p1][0][c1 - 1].isspace():
            c1 -= 1
        while c2 < len(paragraphes[p2][0]) and not paragraphes[p2][0][c2].isspace():
            c2 += 1
        for p in range(p1, p2 + 1):
            a_surligner[p].append((c1 if p == p1 else 0, c2 if p == p2 else len(paragraphes[p][0])))

    for p, intervalles in a_surligner.items():
        intervalles = _fusionner(intervalles)
        for r, debut, fin in paragraphes[p][1]:
            morceaux = [(max(a, debut) - debut, min(b, fin) - debut) for a, b in intervalles if a < fin and b > debut]
            if morceaux:
                _surligner_run(r, morceaux, fin - debut)

    sortie = io.BytesIO()
    document.save(sortie)
    return sortie.getvalue(), len(plages)


def texte_vers_docx(texte: str) -> bytes:
    """Recopie un texte brut dans un document Word, une ligne par paragraphe, sans rien changer au texte."""
    import docx

    document = docx.Document()
    for ligne in texte.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        document.add_paragraph(ligne)
    sortie = io.BytesIO()
    document.save(sortie)
    return sortie.getvalue()


def lire_texte(contenu: bytes) -> str:
    for codage in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return contenu.decode(codage)
        except UnicodeDecodeError:
            continue
    return contenu.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------------------------------------
# PDF : annotations de surlignage
# ---------------------------------------------------------------------------------------------------------

def _mots_pdf(chemin: Path) -> list[dict]:
    """Mots de chaque page avec leur boîte (pdftotext -bbox-layout : origine en haut à gauche, en points)."""
    from lxml import etree

    if not shutil.which("pdftotext"):
        raise SurlignageImpossible("Le surlignage des PDF nécessite pdftotext (sudo apt install poppler-utils).")
    sortie = chemin.with_suffix(".html")
    proc = subprocess.run(["pdftotext", "-bbox-layout", "-enc", "UTF-8", str(chemin), str(sortie)],
                          capture_output=True, timeout=600)
    if proc.returncode != 0 or not sortie.exists():
        raise SurlignageImpossible("Lecture des positions du texte impossible (PDF protégé ou endommagé ?).")
    arbre = etree.parse(str(sortie), etree.XMLParser(recover=True, huge_tree=True))
    local = lambda e: etree.QName(e).localname  # noqa: E731
    pages = []
    for page in arbre.iter("{*}page"):
        lignes = []
        for ligne in page.iter("{*}line"):
            mots_ligne = [(w.text or "", *(float(w.get(c)) for c in ("xMin", "yMin", "xMax", "yMax")))
                          for w in ligne if local(w) == "word"]
            if mots_ligne:
                lignes.append(mots_ligne)
        pages.append({"largeur": float(page.get("width")), "hauteur": float(page.get("height")), "lignes": lignes})
    return pages


def _vers_pdf(page, x: float, y: float) -> tuple[float, float]:
    """Point affiché (origine en haut à gauche, rotation de la page appliquée) → espace utilisateur du PDF."""
    boite = page.cropbox
    g, b, d, h = float(boite.left), float(boite.bottom), float(boite.right), float(boite.top)
    rotation = (page.get("/Rotate", 0) or 0) % 360
    if rotation == 90:
        return g + y, b + x
    if rotation == 180:
        return d - x, b + y
    if rotation == 270:
        return d - y, h - x
    return g + x, h - y


def _annotation(writer, quads: list[tuple[float, float, float, float]], commentaire: str):
    """Annotation /Highlight rose, avec son apparence (affichée à l'identique par tous les lecteurs)."""
    from pypdf.generic import (ArrayObject, DecodedStreamObject, DictionaryObject, FloatObject, NameObject,
                               NumberObject, TextStringObject)

    x0 = min(q[0] for q in quads) - 1
    y0 = min(q[1] for q in quads) - 1
    x1 = max(q[2] for q in quads) + 1
    y1 = max(q[3] for q in quads) + 1
    rect = ArrayObject([FloatObject(round(v, 2)) for v in (x0, y0, x1, y1)])
    points = []
    for a, b, c, d in quads:   # haut-gauche, haut-droite, bas-gauche, bas-droite
        points += [a, d, c, d, a, b, c, b]

    apparence = DecodedStreamObject()
    apparence.set_data((f"q /GS0 gs {ROSE_PDF} rg " + " ".join(
        f"{a:.2f} {b:.2f} {c - a:.2f} {d - b:.2f} re" for a, b, c, d in quads) + " f Q").encode())
    apparence.update({
        NameObject("/Type"): NameObject("/XObject"),
        NameObject("/Subtype"): NameObject("/Form"),
        NameObject("/BBox"): rect,
        NameObject("/Resources"): DictionaryObject({NameObject("/ExtGState"): DictionaryObject({
            NameObject("/GS0"): DictionaryObject({NameObject("/Type"): NameObject("/ExtGState"),
                                                  NameObject("/BM"): NameObject("/Multiply")})})}),
    })
    return DictionaryObject({
        NameObject("/Type"): NameObject("/Annot"),
        NameObject("/Subtype"): NameObject("/Highlight"),
        NameObject("/Rect"): rect,
        NameObject("/QuadPoints"): ArrayObject([FloatObject(round(v, 2)) for v in points]),
        NameObject("/C"): ArrayObject([FloatObject(float(v)) for v in ROSE_PDF.split()]),
        NameObject("/F"): NumberObject(4),   # imprimable
        NameObject("/T"): TextStringObject("Détecteur de textes générés par IA"),
        NameObject("/Contents"): TextStringObject(commentaire),
        NameObject("/AP"): DictionaryObject({NameObject("/N"): writer._add_object(apparence)}),
    })


def surligner_pdf(contenu: bytes, sections: list[Section]) -> tuple[bytes, int]:
    from pypdf import PdfReader, PdfWriter

    try:
        lecteur = PdfReader(io.BytesIO(contenu))
        if lecteur.is_encrypted and not lecteur.decrypt(""):
            raise SurlignageImpossible("PDF protégé par un mot de passe.")
        writer = PdfWriter(clone_from=lecteur)
    except SurlignageImpossible:
        raise
    except Exception as e:
        raise SurlignageImpossible(f"PDF illisible : {e}")

    with tempfile.TemporaryDirectory() as tmp:
        chemin = Path(tmp) / "document.pdf"
        chemin.write_bytes(contenu)
        pages = _mots_pdf(chemin)

    jetons = []   # (forme, page, ligne, n° du mot dans la ligne)
    for n_page, page in enumerate(pages):
        for n_ligne, ligne in enumerate(page["lignes"]):
            for n_mot, (texte, *_) in enumerate(ligne):
                jetons.extend((f, n_page, n_ligne, n_mot) for f, _, _ in mots(texte))
    plages = localiser_sections([j[0] for j in jetons], sections)

    for numero, (debut, fin, section) in enumerate(plages, 1):
        # Mots couverts, regroupés par ligne : un rectangle par ligne, du premier au dernier mot surligné
        par_ligne = defaultdict(list)
        for _, n_page, n_ligne, n_mot in jetons[debut:fin]:
            par_ligne[(n_page, n_ligne)].append(n_mot)
        par_page = defaultdict(list)
        for (n_page, n_ligne), indices in par_ligne.items():
            if n_page >= len(writer.pages):
                continue
            ligne = pages[n_page]["lignes"][n_ligne]
            boites = [ligne[i][1:] for i in range(min(indices), max(indices) + 1)]
            coins = [_vers_pdf(writer.pages[n_page], x, y)
                     for x, y in ((min(b[0] for b in boites), min(b[1] for b in boites)),
                                  (max(b[2] for b in boites), max(b[3] for b in boites)))]
            xs, ys = [c[0] for c in coins], [c[1] for c in coins]
            par_page[n_page].append((min(xs), min(ys), max(xs), max(ys)))
        commentaire = "Section jugée générée par IA" + (
            f" (probabilité {section.probabilite * 100:.0f} %)".replace(".", ",") if section.probabilite is not None else "")
        for n_page, quads in sorted(par_page.items()):
            writer.add_annotation(n_page, _annotation(writer, quads, commentaire))

    sortie = io.BytesIO()
    writer.write(sortie)
    return sortie.getvalue(), len(plages)


# ---------------------------------------------------------------------------------------------------------
# .doc, .odt, .rtf : aller-retour par LibreOffice
# ---------------------------------------------------------------------------------------------------------

def _libreoffice(source: Path, cible: str, dossier: Path) -> Path | None:
    lo = shutil.which("soffice") or shutil.which("libreoffice")
    if not lo:
        return None
    # Profil dédié (pas de conflit avec une session ouverte) ; groupe de processus à part pour tout arrêter
    proc = subprocess.Popen([lo, f"-env:UserInstallation=file://{dossier}/profil", "--headless", "--convert-to", cible,
                             "--outdir", str(dossier), str(source)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        proc.wait(timeout=300)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        return None
    sortie = dossier / f"{source.stem}.{cible.split(':')[0]}"
    return sortie if sortie.exists() else None


def surligner_par_libreoffice(contenu: bytes, ext: str, sections: list[Section]) -> Surligne:
    if not (shutil.which("soffice") or shutil.which("libreoffice")):
        raise SurlignageImpossible("Le surlignage de ce format nécessite LibreOffice "
                                   "(sudo apt install libreoffice-writer-nogui).")
    with tempfile.TemporaryDirectory() as tmp:
        dossier = Path(tmp)
        (dossier / "aller").mkdir()
        (dossier / "retour").mkdir()
        source = dossier / f"document{ext}"
        source.write_bytes(contenu)
        en_docx = _libreoffice(source, "docx", dossier / "aller")
        if en_docx is None:
            raise SurlignageImpossible("Conversion LibreOffice impossible (fichier protégé ou endommagé ?).")
        surligne, trouvees = surligner_docx(en_docx.read_bytes(), sections)
        intermediaire = dossier / "retour" / "document.docx"
        intermediaire.write_bytes(surligne)
        retour = _libreoffice(intermediaire, CONVERSION_LO[ext], dossier / "retour")
        if retour is None:
            return Surligne(surligne, ".docx", trouvees, len(sections),
                            f"La reconversion en {ext} a échoué : le document surligné est fourni au format Word (.docx).")
        return Surligne(retour.read_bytes(), ext, trouvees, len(sections))


# ---------------------------------------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------------------------------------

def _avec_extension(resultat: tuple[bytes, int], ext: str) -> tuple[bytes, str, int]:
    return resultat[0], ext, resultat[1]


def surligner_document(nom: str, contenu: bytes, sections: list[Section]) -> Surligne:
    ext = Path(nom).suffix.lower()
    if ext not in FORMATS:
        raise SurlignageImpossible(f"Format non pris en charge ({ext or 'sans extension'}).")
    if not contenu:
        raise SurlignageImpossible("Le fichier est vide.")
    if ext == ".pdf":
        return Surligne(*_avec_extension(surligner_pdf(contenu, sections), ".pdf"), len(sections))
    if ext == ".docx":
        return Surligne(*_avec_extension(surligner_docx(contenu, sections), ".docx"), len(sections))
    if ext in CONVERSION_LO:
        return surligner_par_libreoffice(contenu, ext, sections)
    surligne, trouvees = surligner_docx(texte_vers_docx(lire_texte(contenu)), sections)
    return Surligne(surligne, ".docx", trouvees, len(sections),
                    "Un fichier texte ne peut pas contenir de surlignage : le texte est recopié tel quel dans un "
                    "document Word (.docx).")
