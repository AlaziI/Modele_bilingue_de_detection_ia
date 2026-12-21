"""Extraction du texte de documents hétérogènes : PDF natif ou scanné (OCR), Word (docx et ancien doc),
PowerPoint (pptx et ancien ppt), RTF, OpenDocument, texte, images.

Chaque extraction renvoie le texte page par page : le nettoyage s'en sert pour repérer les en-têtes et
pieds de page répétés.
"""
import os
import re
import shutil
import signal
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

EXTENSIONS_IMAGES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
EXTENSIONS_ANCIENNES = {".doc", ".ppt", ".rtf", ".odt"}   # lues via LibreOffice (ou antiword pour .doc)
EXTENSIONS = {".pdf", ".docx", ".pptx", ".txt", ".md"} | EXTENSIONS_ANCIENNES | EXTENSIONS_IMAGES

# Familles proposées dans l'interface (on peut exclure, par exemple, les images d'un corpus)
FAMILLES = {
    "PDF": {".pdf"},
    "Word (.docx)": {".docx"},
    "Word ancien (.doc), RTF, OpenDocument": {".doc", ".rtf", ".odt"},
    "PowerPoint (.pptx, .ppt)": {".pptx", ".ppt"},
    "Texte (.txt, .md)": {".txt", ".md"},
    "Images (OCR)": EXTENSIONS_IMAGES,
}
# Champs automatiques des diaporamas convertis par LibreOffice (numéro de diapo, date, pied de page)
BALISES_DIAPO = re.compile(r"<(?:number|date/time|footer|header)>", re.I)
CARACTERES_MIN_PAGE = 40   # en dessous, une page PDF est considérée comme scannée → OCR


@dataclass
class Extraction:
    fichier: str
    pages: list[str] = field(default_factory=list)
    methode: str = ""                       # natif | ocr | mixte | docx | pptx | txt | image
    avertissements: list[str] = field(default_factory=list)

    @property
    def texte(self) -> str:
        return "\n\n".join(p for p in self.pages if p.strip())


@lru_cache(maxsize=1)
def etat_ocr() -> tuple[bool, str]:
    """(disponible, message) : Tesseract et sa langue française sont-ils installés ?"""
    if not shutil.which("tesseract"):
        return False, "Tesseract n'est pas installé (sudo apt install tesseract-ocr tesseract-ocr-fra)."
    try:
        import pytesseract
        langues = pytesseract.get_languages(config="")
    except Exception as e:  # pragma: no cover - dépend de l'installation système
        return False, f"Tesseract inutilisable : {e}"
    if "fra" not in langues:
        return False, "Le modèle français de Tesseract manque (sudo apt install tesseract-ocr-fra)."
    return True, "OCR disponible (Tesseract, français)."


def outil_libreoffice() -> str | None:
    return shutil.which("soffice") or shutil.which("libreoffice")


def etat_formats() -> dict[str, tuple[bool, str]]:
    """Pour chaque format nécessitant un outil système : (lisible, message)."""
    lo, aw = outil_libreoffice(), shutil.which("antiword")
    conseil = "installez LibreOffice : sudo apt install libreoffice-writer-nogui libreoffice-impress-nogui"
    return {
        ".doc": (bool(lo or aw), "LibreOffice" if lo else "antiword" if aw else
                 f"non lu, {conseil} (ou, plus léger pour .doc seulement : sudo apt install antiword)"),
        ".ppt": (bool(lo), "LibreOffice" if lo else f"non lu, {conseil}"),
        ".rtf": (bool(lo), "LibreOffice" if lo else f"non lu, {conseil}"),
        ".odt": (bool(lo), "LibreOffice" if lo else f"non lu, {conseil}"),
    }


def compter_par_extension(dossier: Path) -> dict[str, int]:
    from collections import Counter
    return dict(Counter(p.suffix.lower() for p in lister_fichiers(dossier)))


def lister_fichiers(dossier: Path, extensions: set[str] | None = None) -> list[Path]:
    """Tous les fichiers pris en charge du dossier et de ses sous-dossiers, quelle que soit la profondeur.

    Les dossiers et fichiers cachés (.git, .cache…) et les fichiers temporaires d'Office (~$…) sont ignorés ;
    les liens symboliques vers des dossiers ne sont pas suivis (pas de boucle infinie).
    """
    trouves = []
    for racine, sous_dossiers, fichiers in os.walk(dossier, followlinks=False):
        sous_dossiers[:] = sorted(d for d in sous_dossiers if not d.startswith("."))   # élagage en place
        for nom in fichiers:
            chemin = Path(racine) / nom
            if Path(nom).suffix.lower() in (extensions or EXTENSIONS) and not nom.startswith((".", "~$")) and chemin.is_file():
                trouves.append(chemin)
    return sorted(trouves)


def infos_dossier(chemin_relatif: str) -> dict:
    """Traçabilité de l'arborescence : « master_2/chimie/memoire.pdf » → dossier, parent, niveaux, profondeur."""
    dossiers = Path(chemin_relatif).parent.parts
    return {
        "source_dir": "/".join(dossiers) or ".",
        "parent_dir": dossiers[-1] if dossiers else ".",
        "dir_level_1": dossiers[0] if len(dossiers) > 0 else "",
        "dir_level_2": dossiers[1] if len(dossiers) > 1 else "",
        "dir_depth": len(dossiers),
    }


def extraire(chemin: Path, langue_ocr: str = "fra", dpi: int = 300, ocr: bool = True) -> Extraction:
    """ocr=False : les PDF scannés sont ignorés (leurs erreurs de reconnaissance seraient un raccourci pour le
    détecteur, puisque les textes IA n'en ont pas) ; seules les pages au texte natif sont gardées."""
    chemin = Path(chemin)
    ext = chemin.suffix.lower()
    try:
        if ext == ".pdf":
            return _pdf(chemin, langue_ocr, dpi, ocr)
        if ext == ".docx":
            return _docx(chemin)
        if ext == ".pptx":
            return _pptx(chemin)
        if ext in {".txt", ".md"}:
            return Extraction(chemin.name, [_lire_texte(chemin)], "txt")
        if ext in EXTENSIONS_ANCIENNES:
            return _ancien_format(chemin)
        if ext in EXTENSIONS_IMAGES:
            return _image(chemin, langue_ocr)
        return Extraction(chemin.name, [], "", [f"Format non pris en charge : {ext}"])
    except Exception as e:
        return Extraction(chemin.name, [], "erreur", [f"Lecture impossible : {type(e).__name__} : {e}"])


def _lire_texte(chemin: Path) -> str:
    brut = chemin.read_bytes()
    for codage in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return brut.decode(codage)
        except UnicodeDecodeError:
            continue
    return brut.decode("utf-8", errors="replace")


def _pages_pdf(chemin: Path) -> list[str]:
    """Texte natif de chaque page.

    pdftotext (Poppler) est utilisé en priorité : sur les mémoires testés, pypdf insérait des espaces au milieu
    des mots (« utili sateur », « micr omessages »), un artefact qui aurait permis au détecteur de reconnaître
    les textes humains à leur forme. pypdf ne sert qu'en secours si Poppler n'est pas installé.
    """
    if shutil.which("pdftotext"):
        import subprocess

        sortie = subprocess.run(["pdftotext", "-enc", "UTF-8", str(chemin), "-"],
                                capture_output=True, text=True, timeout=600)
        if sortie.returncode == 0:
            pages = sortie.stdout.split("\f")
            return pages[:-1] if pages and not pages[-1].strip() else pages
    from pypdf import PdfReader

    return [(p.extract_text() or "") for p in PdfReader(str(chemin)).pages]


def _pdf(chemin: Path, langue_ocr: str, dpi: int, ocr: bool = True) -> Extraction:
    pages = _pages_pdf(chemin)
    a_ocr = [i for i, t in enumerate(pages) if len(t.strip()) < CARACTERES_MIN_PAGE]
    ext = Extraction(chemin.name, pages, "natif")
    if not a_ocr:
        return ext
    if not ocr:
        if len(a_ocr) > len(pages) / 2:
            return Extraction(chemin.name, [], "scanné", ["PDF scanné ignoré (OCR désactivé)."])
        ext.avertissements.append(f"{len(a_ocr)} page(s) scannée(s) ignorée(s) (OCR désactivé).")
        return ext

    ok, message = etat_ocr()
    if not ok:
        ext.avertissements.append(f"{len(a_ocr)} page(s) scannée(s) non lues : {message}")
        return ext
    from concurrent.futures import ThreadPoolExecutor

    from pdf2image import convert_from_path
    import pytesseract

    def lire_page(i: int) -> str:
        image = convert_from_path(str(chemin), dpi=dpi, first_page=i + 1, last_page=i + 1)[0]
        return pytesseract.image_to_string(image, lang=langue_ocr)

    # Une page par cœur, chaque Tesseract limité à un fil : plus rapide que les fils internes de Tesseract
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    with ThreadPoolExecutor(max_workers=min(len(a_ocr), os.cpu_count() or 2)) as pool:
        for i, texte in zip(a_ocr, pool.map(lire_page, a_ocr)):
            ext.pages[i] = texte
    ext.methode = "ocr" if len(a_ocr) == len(pages) else "mixte"
    ext.avertissements.append(f"{len(a_ocr)} page(s) lue(s) par OCR : vérifiez la qualité du texte.")
    return ext


def _docx(chemin: Path) -> Extraction:
    import docx

    document = docx.Document(str(chemin))
    # Les en-têtes et pieds de page sont dans des sections à part : ils ne sont pas lus ici.
    paragraphes = [p.text for p in document.paragraphs]
    return Extraction(chemin.name, ["\n\n".join(paragraphes)], "docx")


def _pptx(chemin: Path) -> Extraction:
    from pptx import Presentation

    diapos = []
    for diapo in Presentation(str(chemin)).slides:
        blocs = [BALISES_DIAPO.sub("", forme.text_frame.text) for forme in diapo.shapes if forme.has_text_frame]
        blocs = [b for b in blocs if b.strip()]
        diapos.append("\n\n".join(blocs))
    ext = Extraction(chemin.name, diapos, "pptx")
    ext.avertissements.append("Diaporama : texte souvent fragmentaire (listes à puces) ; peu de segments attendus.")
    return ext


def _ancien_format(chemin: Path) -> Extraction:
    """.doc, .ppt, .rtf, .odt : conversion par LibreOffice (sans interface), ou antiword pour .doc."""
    import subprocess
    import tempfile

    ext = chemin.suffix.lower()
    lo = outil_libreoffice()
    if lo:
        cible = "pptx" if ext == ".ppt" else "txt:Text (encoded):UTF8"
        with tempfile.TemporaryDirectory() as tmp:
            # Profil LibreOffice dédié : évite les conflits avec une session LibreOffice ouverte
            # Groupe de processus à part : en cas de dépassement, on arrête aussi soffice.bin (sinon il reste orphelin)
            proc = subprocess.Popen([lo, f"-env:UserInstallation=file://{tmp}/profil", "--headless", "--convert-to", cible,
                                     "--outdir", tmp, str(chemin)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    start_new_session=True)
            try:
                proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                return Extraction(chemin.name, [], "erreur", ["Conversion LibreOffice trop longue (plus de 5 minutes)."])
            sortie = Path(tmp) / (chemin.stem + (".pptx" if ext == ".ppt" else ".txt"))
            if not sortie.exists():
                return Extraction(chemin.name, [], "erreur", ["Conversion LibreOffice impossible (fichier protégé ou endommagé ?)"])
            if ext == ".ppt":
                resultat = _pptx(sortie)
                resultat.fichier = chemin.name
                return resultat
            return Extraction(chemin.name, [_lire_texte(sortie)], ext.lstrip("."))
    if ext == ".doc" and shutil.which("antiword"):
        sortie = subprocess.run(["antiword", "-m", "UTF-8.txt", "-w", "0", str(chemin)],
                                capture_output=True, text=True, timeout=120)
        if sortie.returncode == 0:
            return Extraction(chemin.name, [sortie.stdout], "doc")
        return Extraction(chemin.name, [], "erreur", [f"antiword : {sortie.stderr.strip()[:150]}"])
    return Extraction(chemin.name, [], "non lu", [f"Format {ext} : {etat_formats()[ext][1]}"])


def _image(chemin: Path, langue_ocr: str) -> Extraction:
    ok, message = etat_ocr()
    if not ok:
        return Extraction(chemin.name, [], "image", [message])
    import pytesseract
    from PIL import Image

    with Image.open(chemin) as image:
        texte = pytesseract.image_to_string(image, lang=langue_ocr)
    return Extraction(chemin.name, [texte], "image", ["Image lue par OCR : vérifiez la qualité du texte."])
