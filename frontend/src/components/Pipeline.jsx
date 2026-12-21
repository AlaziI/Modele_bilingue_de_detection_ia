import { useEffect, useState } from "react";
import { NOMS_MODELES, nombre, pourcent } from "../outils.js";
import Icone from "./Icone.jsx";

const PAS_MS = 340;
const MODELES = ["mnb", "sgd", "lgb", "cat"];

// Étapes du pipeline, dans l'ordre d'exécution du détecteur (src/detector/predictor.py)
const ETAPES = [
  { id: "tokenisation", titre: "Tokenisation BPE", attente: "découpage en sous-mots (30 522 en anglais, 8 000 en français)" },
  { id: "vectorisation", titre: "N-grammes 3–5 + TF-IDF", attente: "hachage dans 2 097 152 dimensions" },
  { id: "modeles", titre: "4 modèles en parallèle", attente: "Naive Bayes · Régression logistique · LightGBM · CatBoost" },
  { id: "stacking", titre: "Stacking", attente: "combinaison pondérée des 4 avis" },
  { id: "verdict", titre: "Verdict", attente: "comparaison au seuil de décision" },
];

/**
 * Animation de l'analyse. Pendant la requête, la première étape tourne ; dès que l'API a répondu,
 * les étapes se révèlent une à une avec les valeurs RÉELLES mesurées par le serveur (tokens, n-grammes,
 * probabilité de chaque modèle, contributions au stacking), puis `onFini` affiche le résultat.
 */
export default function PipelineAnime({ reponse, seuil = 0.5, onFini }) {
  const [revele, setRevele] = useState(0);
  const details = reponse?.details;

  useEffect(() => {
    if (!reponse) return;
    if (!details) { onFini?.(); return; }          // texte trop court : rien à animer
    let i = 0;
    const t = setInterval(() => {
      i += 1;
      setRevele(i);
      if (i > ETAPES.length) { clearInterval(t); onFini?.(); }
    }, PAS_MS);
    return () => clearInterval(t);
  }, [reponse]);  // eslint-disable-line react-hooks/exhaustive-deps

  const etape = (id) => details?.etapes.find((e) => e.id === id);
  const duree = (ids) => ids.reduce((s, id) => s + (etape(id)?.duree_ms ?? 0), 0);
  const statut = (i) => (!details ? (i === 0 ? "encours" : "") : i < revele ? "fait" : i === revele ? "encours" : "");
  const p = reponse?.probabilite_ia;

  const contenu = {
    tokenisation: details && <>{nombre(details.n_tokens)} tokens</>,
    vectorisation: details && <>{nombre(details.n_ngrammes)} n-grammes → {nombre(details.dimensions_actives)} dimensions actives sur {nombre(details.dimensions_totales)}</>,
    modeles: details && (
      <span className="pipeline-modeles">
        {MODELES.map((m, k) => {
          const pm = reponse.modeles[m];
          return (
            <span key={m} className="pipeline-modele" style={{ "--delai": `${k * 70}ms` }}>
              <span className="pipeline-modele-nom">{NOMS_MODELES[m]}</span>
              <span className="barre petite"><span className={`barre-valeur ${pm >= 0.5 ? "ia" : "humain"}`}
                    style={{ width: statut(2) === "" ? 0 : `${Math.max(pm * 100, 1.5)}%` }} /><span className="barre-milieu" /></span>
              <span className="mono">{pourcent(pm, 1)}</span>
            </span>
          );
        })}
      </span>
    ),
    stacking: details && (
      <span className="pipeline-contributions">
        {MODELES.map((m) => {
          const c = details.contributions[m];
          const max = Math.max(...MODELES.map((x) => Math.abs(details.contributions[x])), 1e-9);
          return (
            <span key={m} className="contribution" title={`${NOMS_MODELES[m]} : poids × logit = ${c.toFixed(2)}`}>
              <span className="contribution-nom">{NOMS_MODELES[m].split(" ")[0]}</span>
              <span className="contribution-axe">
                <span className={c >= 0 ? "ia" : "humain"}
                      style={{ width: statut(3) === "" ? 0 : `${(Math.abs(c) / max) * 50}%`, [c >= 0 ? "left" : "right"]: "50%" }} />
              </span>
            </span>
          );
        })}
        <small className="mono">P(IA) = {pourcent(p, 1)}</small>
      </span>
    ),
    verdict: details && (
      <span className={`pipeline-verdict ${p >= seuil ? "ia" : "humain"}`}>
        {pourcent(p, 1)} {p >= seuil ? "≥" : "<"} seuil {pourcent(seuil)} → {reponse.label === "IA" ? "probablement IA" : "probablement humain"}
      </span>
    ),
  };
  const durees = {
    tokenisation: duree(["tokenisation"]), vectorisation: duree(["vectorisation"]),
    modeles: duree(MODELES), stacking: duree(["stacking"]),
  };

  return (
    <div className="carte chargement pipeline-anime" aria-busy={revele <= ETAPES.length} aria-label="Analyse en cours">
      <div className="anneau" aria-hidden="true"><span /></div>
      <ol className="pipeline-etapes">
        {ETAPES.map((e, i) => (
          <li key={e.id} className={statut(i)}>
            <span className="puce-etape">{statut(i) === "fait" ? <Icone nom="ok" taille={12} /> : i + 1}</span>
            <span className="pipeline-corps">
              <strong>{e.titre}{statut(i) === "fait" && durees[e.id] !== undefined && <em className="mono"> {durees[e.id].toFixed(1)} ms</em>}</strong>
              <small>{statut(i) && details ? contenu[e.id] : e.attente}</small>
            </span>
          </li>
        ))}
      </ol>
    </div>
  );
}

/** Récapitulatif repliable des étapes, affiché sous le résultat. */
export function ResumePipeline({ details }) {
  if (!details) return null;
  const total = details.etapes.reduce((s, e) => s + e.duree_ms, 0);
  return (
    <details className="resume-pipeline">
      <summary>Étapes de l'analyse <span className="mono">({total.toFixed(1)} ms de calcul)</span></summary>
      <ul>
        {details.etapes.map((e) => (
          <li key={e.id}>
            <span>{e.titre}</span><small>{e.detail}</small>
            <span className="mono">{e.duree_ms.toFixed(1)} ms</span>
          </li>
        ))}
      </ul>
    </details>
  );
}
