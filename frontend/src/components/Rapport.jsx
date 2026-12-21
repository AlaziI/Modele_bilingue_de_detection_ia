import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { analyser, surlignerDocument } from "../api.js";
import { NOMS_LANGUES, avertissementResultat, estRepliDocument, nombre, pourcent, telechargerBlob } from "../outils.js";
import Icone from "./Icone.jsx";

// Rapport d'analyse imprimable : le navigateur l'enregistre en PDF (« Enregistrer au format PDF »).
// Rien n'est envoyé ailleurs : le rapport est construit dans la page, à partir des résultats déjà obtenus
// (plus l'explication des sections les plus suspectes, demandée à l'API locale).
const NB_EXPLIQUEES = 3;

export function BoutonRapport({ source, sections, resultats, langueDocument = null, fichier = null }) {
  const [rapport, setRapport] = useState(null);
  const [preparation, setPreparation] = useState(false);
  const [details, setDetails] = useState(false);    // « Inclure les détails » : document soumis surligné
  const [message, setMessage] = useState(null);     // { texte, erreur } : résultat du surlignage

  async function preparer() {
    setPreparation(true);
    setMessage(null);
    try {
      if (details) await telechargerSurligne();
      const suspectes = resultats.map((r, i) => ({ ...r, i }))
        .filter((r) => r.probabilite_ia !== null && r.label === "IA")
        .sort((a, b) => b.probabilite_ia - a.probabilite_ia).slice(0, NB_EXPLIQUEES);
      const explications = {};
      for (const s of suspectes) {
        // même détecteur que pour le verdict de la section
        try { explications[s.i] = (await analyser(sections[s.i], true, false, s.langue)).explication; } catch { /* rapport sans explication */ }
      }
      setRapport({ source, sections, resultats, explications, langueDocument, date: new Date() });
    } finally {
      setPreparation(false);
    }
  }

  // Document soumis, sections jugées IA surlignées en jaune ; un texte collé est envoyé comme fichier texte.
  async function telechargerSurligne() {
    const ia = resultats.map((r, i) => ({ texte: sections[i], probabilite: r.probabilite_ia, label: r.label }))
      .filter((s) => s.probabilite !== null && s.label === "IA")
      .map(({ texte, probabilite }) => ({ texte, probabilite }));
    const original = fichier ?? new File([sections.join("\n\n")], "texte_saisi.txt", { type: "text/plain" });
    try {
      const r = await surlignerDocument(original, ia);
      telechargerBlob(r.blob, r.nom);
      const reperes = r.total === 0 ? "aucune section n'a été jugée générée par IA, rien n'est surligné."
        : r.trouvees === r.total ? `${r.total} section${r.total > 1 ? "s" : ""} jugée${r.total > 1 ? "s" : ""} IA surlignée${r.total > 1 ? "s" : ""}.`
        : `${r.trouvees} section${r.trouvees > 1 ? "s" : ""} surlignée${r.trouvees > 1 ? "s" : ""} sur ${r.total} jugées IA `
          + "(les autres n'ont pas pu être situées dans le document).";
      setMessage({ texte: `${r.nom} téléchargé : ${reperes}${r.note ? ` ${r.note}` : ""}` });
    } catch (e) {
      setMessage({ texte: `Document surligné indisponible : ${e.message}`, erreur: true });
    }
  }

  // Impression une fois le rapport affiché dans le document ; le titre devient le nom proposé pour le PDF
  useEffect(() => {
    if (!rapport) return;
    const titre = document.title;
    document.title = `Rapport_detection_IA_${(rapport.source.nom || "texte").replace(/\.[^.]+$/, "").replace(/[^\p{L}\p{N}_-]+/gu, "_")}`;
    const fin = () => { document.title = titre; setRapport(null); };
    window.addEventListener("afterprint", fin, { once: true });
    const t = setTimeout(() => window.print(), 150);
    return () => { clearTimeout(t); window.removeEventListener("afterprint", fin); document.title = titre; };
  }, [rapport]);

  return (
    <div className="rapport-groupe">
      <div className="rapport-boutons">
        <label className="case-details"
               title="Télécharge aussi le document soumis, avec le même contenu et dans son format d'origine si possible, où les sections jugées IA sont surlignées en jaune">
          <input type="checkbox" checked={details} onChange={(e) => setDetails(e.target.checked)} disabled={preparation} />
          Inclure les détails
        </label>
        <button className="discret bouton-rapport" onClick={preparer} disabled={preparation}
                title={details ? "Télécharge le document surligné, puis ouvre l'impression du rapport : choisissez « Enregistrer au format PDF »"
                  : "Ouvre l'impression : choisissez « Enregistrer au format PDF »"}>
          <Icone nom="fichier" taille={16} /> {preparation ? "Préparation…" : "Rapport PDF"}
        </button>
      </div>
      {message && (
        <p className={`note message-details ${message.erreur ? "erreur" : ""}`} role={message.erreur ? "alert" : "status"}>
          <Icone nom={message.erreur ? "alerte" : "telecharger"} taille={14} /> {message.texte}
        </p>
      )}
      {rapport && createPortal(<RapportImprimable {...rapport} />, document.body)}
    </div>
  );
}

/** « 3 », « 3 et 7 », « 2, 5 et 9 » : numéros de sections (à partir de 1). */
function listeSections(indices) {
  const n = indices.map((i) => i + 1);
  return n.length > 1 ? `${n.slice(0, -1).join(", ")} et ${n.at(-1)}` : `${n[0]}`;
}

/** Détecteur(s) réellement utilisés : chaque section a pu être confiée à un détecteur différent. */
function detecteursUtilises(resultats) {
  const parLangue = {};
  for (const r of resultats) {
    if (!r.langue) continue;
    parLangue[r.langue] ??= { n: 0, seuil: r.seuil };
    parLangue[r.langue].n++;
  }
  const langues = Object.keys(parLangue);
  if (langues.length === 0) return "-";
  if (langues.length === 1) {
    return `Détecteur ${NOMS_LANGUES[langues[0]]} · seuil de décision ${pourcent(parLangue[langues[0]].seuil ?? 0.5)}`;
  }
  return langues.sort((a, b) => parLangue[b].n - parLangue[a].n)
    .map((l) => `Détecteur ${NOMS_LANGUES[l]} pour ${parLangue[l].n} section${parLangue[l].n > 1 ? "s" : ""}`
      + ` (seuil ${pourcent(parLangue[l].seuil ?? 0.5)})`)
    .join(" · ");
}

function RapportImprimable({ source, sections, resultats, explications, langueDocument, date }) {
  const valides = resultats.map((r, i) => ({ ...r, i })).filter((r) => r.probabilite_ia !== null);
  const mots = valides.reduce((s, r) => s + r.n_mots, 0);
  const moyenne = mots ? valides.reduce((s, r) => s + r.probabilite_ia * r.n_mots, 0) / mots : null;
  const ia = valides.filter((r) => r.label === "IA");
  const motsIA = ia.reduce((s, r) => s + r.n_mots, 0);
  const detecteur = detecteursUtilises(valides.length ? valides : resultats);
  const peuFiables = valides.filter((r) => !r.fiable).length;
  // Sections analysées par un détecteur qui n'est pas celui de leur langue : verdict non significatif
  const horsLangue = valides.filter((r) => avertissementResultat(r, langueDocument)).map((r) => r.i);
  // Sections de langue non reconnue confiées au détecteur de la langue du document : simple information
  const replis = valides.filter((r) => estRepliDocument(r, langueDocument)).map((r) => r.i);
  const pluriel = (liste) => liste.length > 1;

  return (
    <div className="rapport-impression" aria-hidden="true">
      <header className="rp-entete">
        <img src="/logo-uam.png" alt="" />
        <div>
          <p className="rp-etab">Université Abdou Moumouni de Niamey</p>
          <h1>Rapport d'analyse : détection de textes générés par IA</h1>
          <p className="rp-date">Établi le {date.toLocaleDateString("fr-FR")} à {date.toLocaleTimeString("fr-FR", { hour: "2-digit", minute: "2-digit" })}</p>
        </div>
      </header>

      <section>
        <h2>Document analysé</h2>
        <table className="rp-infos"><tbody>
          <tr><th>Nom</th><td>{source.nom || "Texte saisi"}</td></tr>
          {source.format && <tr><th>Format</th><td>{source.format}{source.pages ? ` · ${source.pages} page${source.pages > 1 ? "s" : ""}` : ""}</td></tr>}
          <tr><th>Volume analysé</th><td>{nombre(mots)} mots en {resultats.length} section{resultats.length > 1 ? "s" : ""}</td></tr>
          <tr><th>Détecteur utilisé</th><td>{detecteur}</td></tr>
        </tbody></table>
      </section>

      <section>
        <h2>Synthèse</h2>
        <div className="rp-synthese">
          <div><strong>{moyenne === null ? "-" : pourcent(moyenne)}</strong><span>probabilité IA moyenne (pondérée par la longueur)</span></div>
          <div><strong>{ia.length} / {valides.length}</strong><span>sections jugées générées par IA</span></div>
          <div><strong>{pourcent(mots ? motsIA / mots : 0)}</strong><span>du texte dans des sections jugées IA</span></div>
        </div>
        {resultats.length > 1 && (
          <>
            <div className="rp-frise">
              {resultats.map((r, i) => (
                <span key={i} className={r.probabilite_ia === null ? "neutre" : r.label === "IA" ? "ia" : "humain"}
                      style={{ flexGrow: r.n_mots || 1 }}>{i + 1}</span>
              ))}
            </div>
            <p className="rp-legende">Frise des sections, du début à la fin du document : rouge = jugée IA, vert = jugée humaine, gris = trop courte.</p>
          </>
        )}
        {(peuFiables > 0 || horsLangue.length > 0) && (
          <p className="rp-alerte">
            {peuFiables > 0 && `${peuFiables} section${peuFiables > 1 ? "s" : ""} de moins de 200 mots : résultat peu fiable. `}
            {horsLangue.length > 0 && `Section${pluriel(horsLangue) ? "s" : ""} ${listeSections(horsLangue)} : la langue `
              + `reconnue ne correspond pas à celle du détecteur, résultat non significatif pour ${pluriel(horsLangue) ? "ces sections" : "cette section"}.`}
          </p>
        )}
        {replis.length > 0 && (
          <p className="rp-legende">
            Section{pluriel(replis) ? "s" : ""} {listeSections(replis)} : langue non reconnue (tableaux, chiffres,
            citations…), {pluriel(replis) ? "analysées" : "analysée"} par le détecteur {NOMS_LANGUES[langueDocument]},
            celui de la langue du document.
          </p>
        )}
      </section>

      <section>
        <h2>Résultats par section</h2>
        <table className="rp-sections">
          <thead><tr><th>N°</th><th>Mots</th><th>P(IA)</th><th>Verdict</th><th>Début de la section</th></tr></thead>
          <tbody>
            {resultats.map((r, i) => (
              <tr key={i} className={r.label === "IA" ? "ia" : ""}>
                <td>{i + 1}</td>
                <td>{r.n_mots}</td>
                <td>{r.probabilite_ia === null ? "-" : pourcent(r.probabilite_ia, 1)}</td>
                <td>{r.label}{r.probabilite_ia !== null && !r.fiable ? " (peu fiable)" : ""}
                  {r.probabilite_ia !== null && avertissementResultat(r, langueDocument) ? " (langue : non significatif)" : ""}
                  {r.probabilite_ia !== null && estRepliDocument(r, langueDocument) ? " (langue non reconnue)" : ""}</td>
                <td className="rp-extrait">{sections[i].slice(0, 160).replace(/\s+/g, " ")}…</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      {Object.keys(explications).length > 0 && (
        <section>
          <h2>Sections les plus suspectes : expressions déterminantes</h2>
          {Object.entries(explications).map(([i, ex]) => ex && (
            <div key={i} className="rp-explication">
              <h3>Section {+i + 1} : P(IA) {pourcent(resultats[i].probabilite_ia, 1)}</h3>
              <p><b>Vers IA :</b> {ex.vers_ia.slice(0, 8).map((n) => `« ${n.ngramme} »`).join(", ") || "-"}</p>
              <p><b>Vers humain :</b> {ex.vers_humain.slice(0, 6).map((n) => `« ${n.ngramme} »`).join(", ") || "-"}</p>
            </div>
          ))}
        </section>
      )}

      <section className="rp-avertissement">
        <h2>Comment lire ce rapport</h2>
        <p>Le score est une <b>probabilité estimée</b> par un ensemble de quatre modèles d'apprentissage automatique
          (Naive Bayes, régression logistique, LightGBM, CatBoost) combinés par stacking, appliqués aux suites de mots du
          texte. Il constitue un <b>indice</b>, jamais une preuve : sur des mémoires jamais vus, le détecteur français
          classe à tort comme générés environ 1 texte humain sur 10 et manque une partie des textes réécrits fidèlement
          par une IA. Ce rapport ne doit pas suffire à mettre en cause un étudiant ; il sert à ouvrir un échange (brouillons,
          maîtrise du sujet).</p>
        <p className="rp-pied">Outil de recherche : Mémoire de Master 2 Informatique Fondamentale et Appliquée, Université
          Abdou Moumouni de Niamey. Aucun texte analysé n'est conservé.</p>
      </section>
    </div>
  );
}
