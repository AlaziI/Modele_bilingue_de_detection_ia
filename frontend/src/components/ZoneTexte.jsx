import { useState } from "react";
import { MAX_CARACTERES, avertissementLangue, compterMots, detecterLangue, etatLongueur, lireFichiers } from "../outils.js";
import Icone from "./Icone.jsx";

// Zone de saisie : compteur de mots avec jauge vers la longueur recommandée,
// dépôt d'un document par glisser-déposer (PDF, Word… via `onFichier`, sinon .txt lu localement),
// Ctrl+Entrée pour valider.
export default function ZoneTexte({ valeur, onChange, onValider, regles, placeholder, lignes = 14, id, enAnalyse = false,
                                    onFichier, masquerTropLong = false }) {
  const [survol, setSurvol] = useState(false);
  const n = compterMots(valeur);
  const cible = regles?.mots_fiable ?? 200;
  const { etat, message } = etatLongueur(n, regles);
  const tropLong = valeur.length > MAX_CARACTERES && !masquerTropLong;
  const langue = n >= 20 ? detecterLangue(valeur) : null;   // on attend quelques mots avant de juger
  const avertissement = langue && avertissementLangue(langue, regles);

  async function deposer(e) {
    e.preventDefault();
    setSurvol(false);
    if (onFichier) {
      const [f] = e.dataTransfer.files;
      if (f) onFichier(f);
      return;
    }
    const [f] = await lireFichiers(e.dataTransfer.files);
    if (f) onChange(f.texte);
  }

  return (
    <div className={`zone-texte ${survol ? "survol" : ""} ${enAnalyse ? "en-analyse" : ""}`}
         onDragOver={(e) => { e.preventDefault(); setSurvol(true); }}
         onDragLeave={() => setSurvol(false)} onDrop={deposer}>
      <textarea id={id} value={valeur} rows={lignes} placeholder={placeholder} spellCheck={false}
                onChange={(e) => onChange(e.target.value)}
                onKeyDown={(e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") onValider?.(); }} />
      {enAnalyse && <div className="balayage" aria-hidden="true" />}
      {survol && <div className="depot"><Icone nom="fichier" taille={28} />{onFichier ? "Déposez un document (PDF, Word, texte…)" : "Déposez un fichier .txt"}</div>}
      <div className="longueur">
        <div className="longueur-barre" aria-hidden="true">
          <span className={etat} style={{ width: `${Math.min(100, (n / cible) * 100)}%` }} />
        </div>
        <div className={`longueur-texte ${tropLong ? "erreur" : etat}`} aria-live="polite">
          <strong>{n.toLocaleString("fr-FR")} mot{n > 1 ? "s" : ""}</strong>
          <span>{tropLong ? `Texte trop long : ${MAX_CARACTERES.toLocaleString("fr-FR")} caractères au maximum.` : message}</span>
        </div>
        {avertissement && (
          <p className="alerte-langue petite"><Icone nom="alerte" taille={15} /><span>{avertissement}</span></p>
        )}
        {langue === "fr" && !avertissement && (
          <p className="note-langue petite"><Icone nom="info" taille={15} />
            <span>Texte en français : il sera analysé par le <strong>détecteur français</strong>, entraîné sur des travaux de l'Université Abdou Moumouni.</span></p>
        )}
      </div>
    </div>
  );
}
