import { useMemo, useState } from "react";
import { analyserLot } from "../api.js";
import { extraireDocument } from "../api.js";
import { FORMATS_ACCEPTES, FORMATS_LISIBLES, NOMS_LANGUES, avertissementResultat, classeLabel, estDocument, pourcent, telechargerCSV } from "../outils.js";
import Icone from "./Icone.jsx";

const SEPARATEUR = /^\s*-{3,}\s*$/m;   // une ligne « --- » sépare deux textes
const MAX = 100;
const FILTRES = [["tous", "Tous"], ["IA", "IA"], ["Humain", "Humain"], ["Trop court", "Trop courts"]];

// Analyse de plusieurs textes : collés (séparés par ---) ou extraits de documents (PDF, Word, texte).
// Un document long est découpé en sections par l'API ; chaque section devient une ligne du lot.
export default function Lot({ regles }) {
  const [saisie, setSaisie] = useState("");
  const [fichiers, setFichiers] = useState([]);   // [{ nom, texte }]
  const [survol, setSurvol] = useState(false);
  const [imports, setImports] = useState([]);     // [{ nom, etat: "attente" | "encours" | "ok" | "erreur", detail }]
  const [resultats, setResultats] = useState(null);
  const [chargement, setChargement] = useState(false);
  const [erreur, setErreur] = useState(null);
  const [filtre, setFiltre] = useState("tous");
  const [tri, setTri] = useState({ col: "ordre", sens: 1 });

  const textesSaisis = saisie.split(SEPARATEUR).map((t) => t.trim()).filter(Boolean)
    .map((texte, i) => ({ nom: `Texte ${i + 1}`, texte }));
  const textes = [...textesSaisis, ...fichiers];

  async function ajouter(liste) {
    const docs = [...liste];
    const suivi = docs.map((f) => ({ nom: f.name, etat: estDocument(f) ? "attente" : "erreur",
                                      detail: estDocument(f) ? "" : "format non pris en charge" }));
    setImports(suivi);
    const maj = (i, v) => setImports((s) => s.map((x, j) => (j === i ? { ...x, ...v } : x)));
    for (const [i, f] of docs.entries()) {   // un document après l'autre : le serveur reste disponible
      if (!estDocument(f)) continue;
      maj(i, { etat: "encours", detail: "extraction…" });
      try {
        const d = await extraireDocument(f);
        const morceaux = d.sections.length
          ? d.sections.map((texte, k) => ({ nom: `${d.nom} §${k + 1}`, texte }))
          : [{ nom: d.nom, texte: d.texte }];
        setFichiers((fs) => [...fs, ...morceaux]);
        maj(i, { etat: "ok", detail: `${d.format} · ${d.n_mots.toLocaleString("fr-FR")} mots` +
                 (d.sections.length ? ` · ${d.sections.length} sections` : "") });
      } catch (e) {
        maj(i, { etat: "erreur", detail: e.message });
      }
    }
  }

  async function lancer() {
    setChargement(true);
    setErreur(null);
    try {
      const r = await analyserLot(textes.map((t) => t.texte));
      setResultats({ lignes: r.resultats.map((res, i) => ({ ...textes[i], ...res, ordre: i })), duree: r.duree_ms });
      setFiltre("tous");
    } catch (e) {
      setErreur(e.message);
    } finally {
      setChargement(false);
    }
  }

  const lignes = useMemo(() => {
    if (!resultats) return [];
    const val = (l) => (tri.col === "p" ? l.probabilite_ia ?? -1 : tri.col === "mots" ? l.n_mots : tri.col === "nom" ? l.nom : l.ordre);
    return resultats.lignes
      .filter((l) => filtre === "tous" || l.label === filtre)
      .sort((a, b) => (val(a) > val(b) ? 1 : val(a) < val(b) ? -1 : 0) * tri.sens);
  }, [resultats, filtre, tri]);

  const compte = (lab) => resultats?.lignes.filter((l) => l.label === lab).length ?? 0;
  const trier = (col) => setTri((t) => ({ col, sens: t.col === col ? -t.sens : col === "p" ? -1 : 1 }));
  const fleche = (col) => (tri.col === col ? (tri.sens > 0 ? " ↑" : " ↓") : "");

  function exporter() {
    telechargerCSV(resultats.lignes.map((l) => ({
      nom: l.nom, langue: l.langue_detectee, detecteur: l.langue, n_mots: l.n_mots, probabilite_ia: l.probabilite_ia ?? "",
      label: l.label, fiable: l.fiable && !avertissementResultat(l),
      mnb: l.modeles?.mnb ?? "", sgd: l.modeles?.sgd ?? "", lgb: l.modeles?.lgb ?? "", cat: l.modeles?.cat ?? "",
    })), "analyses_detecteur_ia.csv");
  }

  return (
    <section>
      <div className="deux-colonnes lot-saisie">
        <div className="carte">
          <label htmlFor="lot" className="titre-zone">Textes collés, séparés par une ligne <code>---</code></label>
          <textarea id="lot" rows={9} value={saisie} onChange={(e) => setSaisie(e.target.value)}
                    placeholder={"Premier texte…\n---\nDeuxième texte…"} spellCheck={false} />
        </div>
        <label className={`carte zone-fichiers ${survol ? "survol" : ""}`}
               onDragOver={(e) => { e.preventDefault(); setSurvol(true); }} onDragLeave={() => setSurvol(false)}
               onDrop={(e) => { e.preventDefault(); setSurvol(false); ajouter(e.dataTransfer.files); }}>
          <Icone nom="fichier" taille={30} />
          <strong>Déposez des documents</strong>
          <span>{FORMATS_LISIBLES}, ou cliquez pour les choisir</span>
          <input type="file" accept={FORMATS_ACCEPTES} multiple hidden
                 onChange={(e) => { ajouter(e.target.files); e.target.value = ""; }} />
          {fichiers.length > 0 && (
            <span className="fichiers-ajoutes">
              {fichiers.length} fichier{fichiers.length > 1 ? "s" : ""} ajouté{fichiers.length > 1 ? "s" : ""}
              <button className="lien" onClick={(e) => { e.preventDefault(); setFichiers([]); setImports([]); }}>retirer</button>
            </span>
          )}
          {imports.length > 0 && (
            <ul className="suivi-imports" onClick={(e) => e.preventDefault()}>
              {imports.map((x, i) => (
                <li key={i} className={x.etat}>
                  <span className="puce-etape">{x.etat === "ok" ? <Icone nom="ok" taille={11} /> : x.etat === "erreur" ? "!" : i + 1}</span>
                  <span className="suivi-nom" title={x.nom}>{x.nom}</span>
                  <small>{x.detail}</small>
                </li>
              ))}
            </ul>
          )}
        </label>
      </div>
      <div className="actions centre">
        <button className="principal" onClick={lancer} disabled={chargement || textes.length === 0 || textes.length > MAX}>
          <Icone nom="lot" taille={17} />
          {chargement ? "Analyse…" : `Analyser ${textes.length} texte${textes.length > 1 ? "s" : ""}`}
        </button>
        {textes.length > MAX && <span className="erreur">Au plus {MAX} textes par lot.</span>}
      </div>
      {erreur && <p className="erreur" role="alert"><Icone nom="alerte" taille={16} /> {erreur}</p>}

      {resultats && (
        <div className="carte">
          <div className="resume-lot">
            <div className="chiffre"><strong>{resultats.lignes.length}</strong><span>textes</span></div>
            <div className="chiffre ia"><strong>{compte("IA")}</strong><span>probablement IA</span></div>
            <div className="chiffre humain"><strong>{compte("Humain")}</strong><span>probablement humains</span></div>
            <div className="chiffre neutre"><strong>{compte("Trop court")}</strong><span>trop courts</span></div>
            <div className="chiffre"><strong>{Math.round(resultats.duree)} ms</strong><span>de calcul</span></div>
          </div>
          <div className="actions entre">
            <div className="bascule" role="group" aria-label="Filtrer les résultats">
              {FILTRES.map(([id, titre]) => (
                <button key={id} aria-pressed={filtre === id} className={filtre === id ? "actif" : ""} onClick={() => setFiltre(id)}>{titre}</button>
              ))}
            </div>
            <button className="discret" onClick={exporter}><Icone nom="telecharger" taille={16} /> Exporter en CSV</button>
          </div>
          <div className="tableau-defilant">
            <table>
              <thead>
                <tr>
                  <th><button className="tri" onClick={() => trier("nom")}>Texte{fleche("nom")}</button></th>
                  <th>Début</th>
                  <th><button className="tri" onClick={() => trier("mots")}>Mots{fleche("mots")}</button></th>
                  <th><button className="tri" onClick={() => trier("p")}>P(IA){fleche("p")}</button></th>
                  <th>Verdict</th>
                </tr>
              </thead>
              <tbody>
                {lignes.map((l) => (
                  <tr key={l.ordre}>
                    <td className="nom">{l.nom}</td>
                    <td className="extrait">{l.texte.slice(0, 90)}…</td>
                    <td>{l.n_mots}</td>
                    <td className="proba">
                      {l.probabilite_ia === null ? "-" : (
                        <span className="mini-barre"><span className={l.label === "IA" ? "ia" : "humain"} style={{ width: `${Math.max(l.probabilite_ia * 100, 2)}%` }} /></span>
                      )}
                      {l.probabilite_ia !== null && pourcent(l.probabilite_ia, 1)}
                    </td>
                    <td>
                      <span className={`badge ${classeLabel(l.label)}`}>{l.label}</span>
                      <span className="tag-langue" title={`Analysé par le détecteur ${NOMS_LANGUES[l.langue]}`}>{l.langue.toUpperCase()}</span>
                      {l.probabilite_ia !== null && avertissementResultat(l) && (
                        <span className="non-fiable" title={avertissementResultat(l)}>
                          <Icone nom="alerte" taille={14} titre="Langue non prise en charge" /> langue
                        </span>
                      )}
                      {l.probabilite_ia !== null && !l.fiable && (
                        <span className="non-fiable" title={`Moins de ${regles?.mots_fiable ?? 200} mots : résultat peu fiable`}>
                          <Icone nom="alerte" taille={14} titre="Résultat peu fiable" />
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {lignes.length === 0 && <p className="note centre">Aucun texte dans cette catégorie.</p>}
          </div>
        </div>
      )}
    </section>
  );
}
