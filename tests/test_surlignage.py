"""Document surligné (« Inclure les détails » du rapport) : les sections jugées IA sont retrouvées dans le
document d'origine et surlignées en rose, sans rien changer d'autre. Ces tests n'ont pas besoin des modèles."""
import io
import json
import shutil

import pytest

from api.surlignage import Localisateur, Section, SurlignageImpossible, mots, surligner_document

SUJETS = ["la gestion de l'eau", "les marchés de Niamey", "la saison des pluies", "l'énergie solaire",
          "la santé maternelle", "les cultures de mil", "le transport urbain", "l'école primaire"]
VERBES = ["transforme", "influence", "fragilise", "renforce", "accompagne", "précède"]


def phrase(i: int) -> str:
    """Phrases toutes différentes (un texte répétitif ne permettrait pas de situer une section)."""
    return (f"Dans l'enquête numéro {i}, {SUJETS[i % 8]} {VERBES[i % 6]} durablement {SUJETS[(i * 3 + 1) % 8]} "
            f"selon les {i + 2} témoins interrogés pendant l'année {1990 + i}.")


def paragraphe(debut: int, n: int = 6) -> str:
    return " ".join(phrase(i) for i in range(debut, debut + n))


PARAGRAPHES = [paragraphe(k * 6) for k in range(8)]


# ---------- Localisation ----------

def test_localisation_malgre_le_nettoyage():
    """Section nettoyée (en-tête, numéro de page et mot coupé retirés, lignes recollées) retrouvée dans le brut."""
    brut = (PARAGRAPHES[0] + "\nMémoire de Master 2 - UAM\n12\n" + PARAGRAPHES[1].replace("durablement", "dura-\nblement", 1)
            + "\n" + PARAGRAPHES[2])
    formes = [f for f, _, _ in mots(brut)]
    loc = Localisateur(formes)
    debut, fin = loc.localiser(PARAGRAPHES[1])
    attendu = [f for f, _, _ in mots(PARAGRAPHES[1])]
    assert formes[debut:debut + 3] == attendu[:3] and formes[fin - 3:fin] == attendu[-3:]
    debut, fin = loc.localiser(PARAGRAPHES[0] + "\n\n" + PARAGRAPHES[1])
    assert debut == 0 and formes[fin - 3:fin] == attendu[-3:]
    assert "uam" in formes[debut:fin]   # l'en-tête retiré au nettoyage, au milieu de la section, est surligné avec elle
    assert loc.localiser("Un passage qui ne figure nulle part dans ce document de test.") is None


def test_normalisation_des_mots():
    assert [f for f, _, _ in mots("Ef\ufb01cace dé\u00advelop­pement")] == ["efficace", "développement"]


# ---------- Word ----------

def _docx(paragraphes, gras_au_milieu=False):
    import docx

    d = docx.Document()
    for i, p in enumerate(paragraphes):
        par = d.add_paragraph()
        if gras_au_milieu and i == 2:   # le paragraphe 2 est réparti sur 3 runs, celui du milieu en gras
            tiers = len(p) // 3
            par.add_run(p[:tiers])
            par.add_run(p[tiers:2 * tiers]).bold = True
            par.add_run(p[2 * tiers:])
        else:
            par.add_run(p)
    tampon = io.BytesIO()
    d.save(tampon)
    return tampon.getvalue()


def _rose(run):
    """Fond rose clair (#FFC7CE) posé par le surlignage."""
    from docx.oxml.ns import qn

    shd = run._r.rPr.find(qn("w:shd")) if run._r.rPr is not None else None
    return shd is not None and (shd.get(qn("w:fill")) or "").upper() == "FFC7CE"


def _runs(contenu):
    """[(texte du paragraphe surligné, texte non surligné, runs en gras)] par paragraphe."""
    import docx

    d = docx.Document(io.BytesIO(contenu))
    res = []
    for p in d.paragraphs:
        rose = "".join(r.text for r in p.runs if _rose(r))
        autre = "".join(r.text for r in p.runs if not _rose(r))
        res.append((rose, autre, "".join(r.text for r in p.runs if r.bold)))
    return res


def test_docx_seules_les_sections_ia_sont_surlignees():
    contenu = _docx(PARAGRAPHES, gras_au_milieu=True)
    sections = [Section(PARAGRAPHES[2] + "\n\n" + PARAGRAPHES[3], 0.91), Section(PARAGRAPHES[6], 0.8)]
    res = surligner_document("memoire.docx", contenu, sections)
    assert (res.extension, res.trouvees, res.total, res.note) == (".docx", 2, 2, "")
    runs = _runs(res.contenu)
    assert [p[0] == PARAGRAPHES[i] for i, p in enumerate(runs)] == [i in (2, 3, 6) for i in range(8)]
    assert all(p[1] == "" for i, p in enumerate(runs) if i in (2, 3, 6))
    assert [j + a for j, a, _ in runs] == PARAGRAPHES
    # contenu identique, mise en forme d'origine conservée (le gras du paragraphe 2)
    import docx
    assert [p.text for p in docx.Document(io.BytesIO(res.contenu)).paragraphs] == PARAGRAPHES
    tiers = len(PARAGRAPHES[2]) // 3
    assert runs[2][2] == PARAGRAPHES[2][tiers:2 * tiers]


def test_docx_section_en_milieu_de_paragraphe():
    """Section qui commence au milieu d'un paragraphe : le run est coupé, seule la partie concernée est rose."""
    long_par = PARAGRAPHES[0] + " " + PARAGRAPHES[1]
    res = surligner_document("a.docx", _docx([long_par, PARAGRAPHES[2]]), [Section(PARAGRAPHES[1])])
    rose, autre, _ = _runs(res.contenu)[0]
    assert rose.strip() == PARAGRAPHES[1] and autre.strip() == PARAGRAPHES[0]


def test_docx_sans_section_inchange():
    import docx
    res = surligner_document("a.docx", _docx(PARAGRAPHES), [])
    assert res.trouvees == 0 and all(j == "" for j, _, _ in _runs(res.contenu))
    assert [p.text for p in docx.Document(io.BytesIO(res.contenu)).paragraphs] == PARAGRAPHES


def test_docx_avec_le_vrai_pipeline_d_extraction():
    """Sections produites par /extraire (nettoyage et découpage réels) puis retrouvées dans le document."""
    from api.documents import extraire_document

    paragraphes = [paragraphe(k * 5, 5) for k in range(40)]   # environ 2 400 mots : découpé en sections
    contenu = _docx(paragraphes)
    doc = extraire_document("long.docx", contenu)
    assert len(doc["sections"]) >= 4
    choisies = [doc["sections"][1], doc["sections"][3]]
    res = surligner_document("long.docx", contenu, [Section(s) for s in choisies])
    assert res.trouvees == 2
    rose = " ".join(j for j, _, _ in _runs(res.contenu) if j)
    for s in choisies:
        assert s.split()[0] in rose and all(m in rose for m in s.split()[:20])
    assert [f for f, _, _ in mots(rose)] == [f for f, _, _ in mots(choisies[0] + " " + choisies[1])]


# ---------- Texte ----------

def test_texte_rendu_en_word_a_l_identique():
    import docx
    texte = "Titre\n\n" + PARAGRAPHES[0] + "\n" + PARAGRAPHES[1] + "\n\tFin."
    res = surligner_document("essai.txt", texte.encode("utf-8"), [Section(PARAGRAPHES[1])])
    assert res.extension == ".docx" and res.trouvees == 1 and "Word" in res.note
    assert "\n".join(p.text for p in docx.Document(io.BytesIO(res.contenu)).paragraphs) == texte
    assert [j for j, _, _ in _runs(res.contenu)] == ["", "", "", PARAGRAPHES[1], ""]


# ---------- PDF ----------

def _pdf(lignes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8.3, 11.7))
    for i, l in enumerate(lignes):
        fig.text(0.05, 0.95 - i * 0.03, l, fontsize=7)   # chaque ligne tient dans la page
    tampon = io.BytesIO()
    fig.savefig(tampon, format="pdf")
    plt.close(fig)
    return tampon.getvalue()


@pytest.mark.skipif(not shutil.which("pdftotext"), reason="pdftotext (poppler-utils) absent")
def test_pdf_annotations_de_surlignage():
    from pypdf import PdfReader

    lignes = [phrase(i) for i in range(30)]
    contenu = _pdf(lignes)
    section = " ".join(lignes[10:16])
    res = surligner_document("doc.pdf", contenu, [Section(section, 0.87)])
    assert res.extension == ".pdf" and res.trouvees == 1
    avant, apres = PdfReader(io.BytesIO(contenu)), PdfReader(io.BytesIO(res.contenu))
    assert apres.pages[0].extract_text() == avant.pages[0].extract_text()   # contenu des pages inchangé
    annots = [a.get_object() for a in apres.pages[0]["/Annots"]]
    assert len(annots) == 1 and annots[0]["/Subtype"] == "/Highlight"
    a = annots[0]
    assert len(a["/QuadPoints"]) == 6 * 8   # un rectangle par ligne surlignée
    assert "87 %" in a["/Contents"] and "/N" in a["/AP"]
    assert [round(float(v), 2) for v in a["/C"]] == [1.0, 0.78, 0.81]   # rose clair
    assert b"1 0.78 0.808 rg" in a["/AP"]["/N"].get_object().get_data()
    # les rectangles sont dans la page, sur les lignes 10 à 15 (la ligne i est à 0,95 − 0,03 i de la hauteur)
    hauteur = float(apres.pages[0].mediabox.height)
    ys = sorted({round(float(v), 1) for v in a["/QuadPoints"][1::2]}, reverse=True)
    assert hauteur * (0.95 - 0.03 * 9) > ys[0] and ys[-1] > hauteur * (0.95 - 0.03 * 17)


# ---------- Anciens formats (LibreOffice) ----------

LIBREOFFICE = shutil.which("soffice") or shutil.which("libreoffice")


def _convertir(source, cible, dossier):
    import subprocess

    subprocess.run([LIBREOFFICE, f"-env:UserInstallation=file://{dossier}/profil", "--headless", "--convert-to", cible,
                    "--outdir", str(dossier), str(source)], check=True, capture_output=True, timeout=300)
    return dossier / f"{source.stem}.{cible.split(':')[0]}"


@pytest.mark.skipif(not LIBREOFFICE, reason="LibreOffice absent")
@pytest.mark.parametrize("ext,filtre", [(".odt", "odt"), (".doc", "doc:MS Word 97"), (".rtf", "rtf")])
def test_ancien_format_rendu_dans_son_format(tmp_path, ext, filtre):
    source = tmp_path / "memoire.docx"
    source.write_bytes(_docx(PARAGRAPHES[:4]))
    original = _convertir(source, filtre, tmp_path)
    res = surligner_document(f"memoire{ext}", original.read_bytes(), [Section(PARAGRAPHES[1])])
    assert res.extension == ext and res.trouvees == 1 and res.note == ""
    if ext == ".odt":   # surlignage OpenDocument : style de caractères à fond rose
        assert _texte_rose_odt(res.contenu) == PARAGRAPHES[1]
        return
    # .doc et .rtf relus par LibreOffice : même texte, seul le paragraphe 1 est surligné
    (tmp_path / "retour").mkdir()
    rendu = tmp_path / "retour" / f"rendu{ext}"
    rendu.write_bytes(res.contenu)
    runs = _runs(_convertir(rendu, "docx", tmp_path / "retour").read_bytes())
    runs = [r for r in runs if r[0] or r[1]]
    assert [j + a for j, a, _ in runs] == PARAGRAPHES[:4]
    assert [j for j, _, _ in runs] == ["", PARAGRAPHES[1], "", ""]


def _texte_rose_odt(contenu):
    import zipfile

    from lxml import etree

    ns = {"style": "urn:oasis:names:tc:opendocument:xmlns:style:1.0",
          "fo": "urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0",
          "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0"}
    with zipfile.ZipFile(io.BytesIO(contenu)) as z:
        arbre = etree.fromstring(z.read("content.xml"))
    roses = {s.get(f"{{{ns['style']}}}name") for s in arbre.iterfind(".//style:style", ns)
              if any(p.get(f"{{{ns['fo']}}}background-color", "").lower() == "#ffc7ce"
                     for p in s.iterfind("style:text-properties", ns))}
    return "".join("".join(s.itertext()) for s in arbre.iterfind(".//text:span", ns)
                   if s.get(f"{{{ns['text']}}}style-name") in roses)


# ---------- Erreurs ----------

@pytest.mark.parametrize("nom,contenu", [("image.png", b"\x89PNG"), ("vide.docx", b""), ("faux.docx", b"pas un docx")])
def test_refus(nom, contenu):
    with pytest.raises(SurlignageImpossible):
        surligner_document(nom, contenu, [Section(PARAGRAPHES[0])])


# ---------- Point d'accès /surligner ----------

@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from api.main import app
    with TestClient(app) as c:
        yield c


def test_point_d_acces_surligner(client):
    sections = json.dumps([{"texte": PARAGRAPHES[2], "probabilite": 0.9}])
    for chemin in ("/surligner", "/api/surligner"):
        r = client.post(chemin, files={"fichier": ("Mémoire final.docx", _docx(PARAGRAPHES))}, data={"sections": sections})
        assert r.status_code == 200, r.text
        assert r.headers["content-type"].startswith("application/vnd.openxmlformats")
        assert "filename*=UTF-8''M%C3%A9moire%20final_surligne.docx" in r.headers["content-disposition"]
        assert (r.headers["x-sections-trouvees"], r.headers["x-sections-total"]) == ("1", "1")
        assert _runs(r.content)[2][0] == PARAGRAPHES[2]


def test_point_d_acces_texte_colle(client):
    r = client.post("/surligner", files={"fichier": ("texte.txt", PARAGRAPHES[0].encode())},
                    data={"sections": json.dumps([{"texte": PARAGRAPHES[0]}])})
    assert r.status_code == 200 and r.headers["x-note-format"]
    assert _runs(r.content)[0][0] == PARAGRAPHES[0]


@pytest.mark.parametrize("sections", ["pas du json", json.dumps([{"texte": ""}]), json.dumps([{"texte": "x", "probabilite": 2}]),
                                      json.dumps([{"texte": "x"}] * 101)])
def test_point_d_acces_sections_invalides(client, sections):
    r = client.post("/surligner", files={"fichier": ("a.docx", _docx(PARAGRAPHES))}, data={"sections": sections})
    assert r.status_code == 422


def test_point_d_acces_format_refuse(client):
    r = client.post("/surligner", files={"fichier": ("a.png", b"\x89PNG")}, data={"sections": "[]"})
    assert r.status_code == 422 and "Format" in r.json()["detail"]
