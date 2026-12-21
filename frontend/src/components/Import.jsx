import { useRef, useState } from "react";
import { extraireDocument } from "../api.js";
import { FORMATS_ACCEPTES, FORMATS_LISIBLES, TAILLE_MAX_FICHIER, estDocument, nombre } from "../outils.js";
import Icone from "./Icone.jsx";

const PAS_MS = 380;   // rythme d'affichage des étapes : lisible, sans ralentir inutilement
const attendre = (ms) => new Promise((r) => setTimeout(r, ms));

// Étapes affichées avant la réponse du serveur (titres connus d'avance) ; les détails et durées réels
// remplacent ces libellés dès que l'API a répondu.
const ETAPES_SERVEUR = [
  ["reception", "Réception du fichier", "contrôle du format"],
  ["lecture", "Lecture du format", "pdftotext · python-docx · LibreOffice"],
  ["nettoyage", "Nettoyage", "en-têtes, numéros de page, sommaire, bibliographie"],
  ["preparation", "Langue et découpage", "détection de la langue, sections"],
];

/**
 * Import d'un document : envoi (progression réelle), extraction côté API, puis affichage des étapes
 * avec leurs mesures réelles. `importer(fichier)` renvoie le document une fois l'animation terminée.
 */
export function useImport() {
  const [etat, setEtat] = useState(null);   // { nom, taille, progression, phase, revele, etapes, doc, erreur }

  async function importer(fichier) {
    if (!estDocument(fichier)) {
      setEtat({ nom: fichier.name, phase: "erreur", erreur: `Format non pris en charge. Formats acceptés : ${FORMATS_LISIBLES}.` });
      return null;
    }
    if (fichier.size > TAILLE_MAX_FICHIER) {
      setEtat({ nom: fichier.name, phase: "erreur", erreur: "Fichier trop volumineux (10 Mo au maximum)." });
      return null;
    }
    setEtat({ nom: fichier.name, taille: fichier.size, progression: 0, phase: "envoi", revele: 0, etapes: null });
    try {
      const doc = await extraireDocument(fichier, (p) =>
        setEtat((e) => e && { ...e, progression: p, phase: p >= 1 ? "serveur" : "envoi" }));
      setEtat((e) => ({ ...e, progression: 1, phase: "revelation", etapes: doc.etapes, revele: 0 }));
      for (let i = 1; i <= doc.etapes.length; i++) {
        await attendre(PAS_MS);
        setEtat((e) => ({ ...e, revele: i }));
      }
      await attendre(PAS_MS);
      setEtat((e) => ({ ...e, phase: "fini", doc }));
      return doc;
    } catch (err) {
      setEtat((e) => ({ ...e, phase: "erreur", erreur: err.message }));
      return null;
    }
  }

  return { etat, importer, effacer: () => setEtat(null), enCours: !!etat && !["fini", "erreur"].includes(etat.phase) };
}

/** Bouton « Importer un fichier » (sélecteur de fichier caché). */
export function BoutonImport({ onFichier, disabled, libelle = "Importer" }) {
  const ref = useRef(null);
  return (
    <>
      <button className="discret" onClick={() => ref.current?.click()} disabled={disabled}
              title={`Formats acceptés : ${FORMATS_LISIBLES}`}>
        <Icone nom="fichier" taille={16} /> {libelle}
      </button>
      <input ref={ref} type="file" accept={FORMATS_ACCEPTES} hidden
             onChange={(e) => { const [f] = e.target.files; e.target.value = ""; if (f) onFichier(f); }} />
    </>
  );
}

/** Carte animée de l'extraction : barre d'envoi puis étapes du serveur révélées une à une. */
export function ExtractionAnimee({ etat, onFermer }) {
  if (!etat) return null;
  if (etat.phase === "erreur") {
    return (
      <div className="carte extraction erreur-import" role="alert">
        <Icone nom="alerte" taille={20} />
        <div><strong>Import impossible : {etat.nom}</strong><p>{etat.erreur}</p></div>
        <button className="icone-seule" onClick={onFermer} aria-label="Fermer"><Icone nom="fermer" /></button>
      </div>
    );
  }
  const envoi = etat.phase === "envoi";
  const lent = /\.(doc|odt|rtf)$/i.test(etat.nom);   // conversion par LibreOffice : plusieurs secondes
  const etapes = etat.etapes ?? ETAPES_SERVEUR.map(([id, titre, detail]) => ({
    id, titre, duree_ms: null,
    detail: id === "lecture" && lent ? "conversion par LibreOffice, jusqu'à 30 s pour un ancien format…" : detail,
  }));
  const statut = (i) => {
    if (envoi) return "";
    if (etat.phase === "serveur") return i === 1 ? "encours" : i < 1 ? "fait" : "";
    return i < etat.revele ? "fait" : i === etat.revele ? "encours" : "";
  };
  return (
    <div className="carte extraction" aria-busy={etat.phase !== "fini"} aria-live="polite">
      <div className="extraction-entete">
        <span className="fichier-icone"><Icone nom="fichier" taille={22} /></span>
        <div className="extraction-nom">
          <strong>{etat.nom}</strong>
          <small>{etat.taille ? `${nombre(Math.round(etat.taille / 1024))} Ko` : ""}</small>
        </div>
        <span className="mono pourcent-envoi">{Math.round((etat.progression ?? 0) * 100)} %</span>
      </div>
      <div className="barre-envoi" aria-hidden="true">
        <span style={{ width: `${(etat.progression ?? 0) * 100}%` }} className={envoi ? "" : "termine"} />
      </div>
      <ol className="pipeline-etapes extraction-etapes">
        <li className={envoi ? "encours" : "fait"}>
          <span className="puce-etape">{envoi ? 0 : <Icone nom="ok" taille={12} />}</span>
          <span><strong>Envoi au serveur local</strong><small>{envoi ? "transfert vers le serveur local…" : "reçu, le fichier n'est pas conservé"}</small></span>
        </li>
        {etapes.map((e, i) => (
          <li key={e.id} className={statut(i)}>
            <span className="puce-etape">{statut(i) === "fait" ? <Icone nom="ok" taille={12} /> : i + 1}</span>
            <span>
              <strong>{e.titre}</strong>
              <small>{e.detail}{statut(i) === "fait" && e.duree_ms !== null ? ` · ${e.duree_ms.toLocaleString("fr-FR")} ms` : ""}</small>
            </span>
          </li>
        ))}
      </ol>
    </div>
  );
}

/** Pastille récapitulative du document chargé. */
export function BadgeDocument({ doc, onRetirer }) {
  const retires = doc.n_mots_brut - doc.n_mots;
  return (
    <div className="badge-document">
      <Icone nom="fichier" taille={16} />
      <span className="badge-document-nom" title={doc.nom}>{doc.nom}</span>
      <span className="pastille">{doc.format}</span>
      <span className="pastille">{doc.pages} p.</span>
      <span className="pastille">{nombre(doc.n_mots)} mots</span>
      {retires > 0 && <span className="pastille discret" title="Mots retirés au nettoyage (en-têtes, sommaire, bibliographie…)">−{nombre(retires)} nettoyés</span>}
      {doc.sections.length > 0 && <span className="pastille accent">{doc.sections.length} sections</span>}
      {onRetirer && <button className="lien" onClick={onRetirer}>retirer</button>}
    </div>
  );
}
