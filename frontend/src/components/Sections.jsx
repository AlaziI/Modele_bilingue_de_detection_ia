import { useState } from "react";
import { analyserLot } from "../api.js";
import { avertissementLangue, nombre, pourcent } from "../outils.js";
import Icone from "./Icone.jsx";
import Jauge from "./Jauge.jsx";
import { BoutonRapport } from "./Rapport.jsx";
import Resultat from "./Resultat.jsx";

/**
 * Analyse d'un document long (mémoire, rapport) section par section : le modèle est fiable sur des
 * textes de 200 à 400 mots ; un document entier est donc découpé (côté API) puis analysé par lot.
 * La frise colore chaque section selon sa probabilité ; un clic affiche son détail.
 */
export default function Sections({ doc, regles }) {
  const [res, setRes] = useState(null);
  const [chargement, setChargement] = useState(false);
  const [erreur, setErreur] = useState(null);
  const [choix, setChoix] = useState(null);
  // Langue du document entier : une section dont la langue n'est pas reconnue est confiée à son détecteur
  const langueDocument = ["fr", "en"].includes(doc.langue) ? doc.langue : null;
  // Seuil du détecteur de la langue du document (chaque section garde le seuil de son propre détecteur)
  const seuil = (res?.resultats?.find((r) => r.langue === langueDocument) ?? res?.resultats?.[0])?.seuil
    ?? regles?.seuil ?? 0.5;
  const avertissement = avertissementLangue(doc.langue, regles);
  const n = doc.sections.length;

  async function lancer() {
    setChargement(true);
    setErreur(null);
    setChoix(null);
    try {
      const r = await analyserLot(doc.sections, langueDocument);
      setRes(r);
    } catch (e) {
      setErreur(e.message);
    } finally {
      setChargement(false);
    }
  }

  const valides = res?.resultats.map((r, i) => ({ ...r, i })).filter((r) => r.probabilite_ia !== null) ?? [];
  const mots = valides.reduce((s, r) => s + r.n_mots, 0);
  const moyenne = mots ? valides.reduce((s, r) => s + r.probabilite_ia * r.n_mots, 0) / mots : null;
  const nIA = valides.filter((r) => r.label === "IA").length;
  const motsIA = valides.filter((r) => r.label === "IA").reduce((s, r) => s + r.n_mots, 0);
  const sel = choix !== null ? res.resultats[choix] : null;

  return (
    <div className="carte sections">
      <div className="sections-entete">
        <div>
          <h3><Icone nom="lot" taille={18} /> Document long : analyse par sections</h3>
          <p className="note">
            Le texte ({nombre(doc.n_mots)} mots) dépasse la longueur d'une analyse unique. Il a été découpé en{" "}
            <strong>{n} sections</strong> de 250 à 450 mots, la longueur sur laquelle le modèle est le plus fiable.
          </p>
        </div>
        <div className="sections-actions">
          <button className="principal" onClick={lancer} disabled={chargement}>
            <Icone nom="analyser" taille={17} /> {chargement ? "Analyse…" : res ? "Relancer" : `Analyser les ${n} sections`}
          </button>
          {res && !chargement && <BoutonRapport source={doc} fichier={doc.fichier} sections={doc.sections} resultats={res.resultats}
                                                 langueDocument={langueDocument} />}
        </div>
      </div>
      {erreur && <p className="erreur" role="alert"><Icone nom="alerte" taille={16} /> {erreur}</p>}

      {(chargement || res) && (
        <div className="frise" role="list" aria-label="Sections du document">
          {doc.sections.map((s, i) => {
            const r = res?.resultats[i];
            const p = r?.probabilite_ia;
            const cls = chargement ? "attente" : p === null || p === undefined ? "neutre" : p >= (r.seuil ?? seuil) ? "ia" : "humain";
            return (
              <button key={i} role="listitem" className={`frise-bloc ${cls} ${choix === i ? "choisi" : ""}`}
                      style={{ "--delai": `${Math.min(i * 25, 1500)}ms`, "--p": p ?? 0, flexGrow: s.split(/\s+/).length }}
                      disabled={chargement} onClick={() => setChoix(i === choix ? null : i)}
                      title={r ? `Section ${i + 1} : ${p === null ? "trop courte" : pourcent(p, 1)}` : `Section ${i + 1}`}
                      aria-label={`Section ${i + 1}${p != null ? ` : ${pourcent(p, 0)} IA` : ""}`} />
            );
          })}
        </div>
      )}
      {res && <div className="echelle-legende"><span>Début du document</span><span>Fin</span></div>}

      {res && moyenne !== null && (
        <div className="sections-synthese">
          <Jauge probabilite={moyenne} seuil={seuil} taille={150} />
          <div className="resume-lot">
            <div className="chiffre"><strong>{n}</strong><span>sections</span></div>
            <div className="chiffre ia"><strong>{nIA}</strong><span>probablement IA</span></div>
            <div className="chiffre humain"><strong>{valides.length - nIA}</strong><span>probablement humaines</span></div>
            <div className="chiffre"><strong>{pourcent(mots ? motsIA / mots : 0)}</strong><span>du texte jugé IA</span></div>
          </div>
          <p className="note">
            La jauge donne la probabilité moyenne, pondérée par la longueur des sections. Cliquez sur une section
            de la frise pour voir son détail. {avertissement && <strong>{avertissement}</strong>}
          </p>
        </div>
      )}

      {sel && (
        <div className="section-detail">
          <h4>Section {choix + 1} sur {n}</h4>
          <blockquote>{doc.sections[choix]}</blockquote>   {/* section entière, sans coupure */}
          <Resultat resultat={sel} texte={doc.sections[choix]} seuil={seuil} mots_fiable={regles?.mots_fiable}
                    langueDocument={langueDocument} compact />
        </div>
      )}
    </div>
  );
}
