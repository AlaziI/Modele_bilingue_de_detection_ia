import { useEffect, useState } from "react";
import Icone from "./Icone.jsx";
import Jauge from "./Jauge.jsx";
import { NOMS_LANGUES, NOMS_MODELES, accord, avertissementResultat, classeLabel, confiance, estRepliDocument, pourcent, segmenter } from "../outils.js";

// Carte de résultat : verdict, jauge, avis des 4 modèles et, si disponible, explication.
// langueDocument : pour une section de document, langue du document entier (voir estRepliDocument)
export default function Resultat({ resultat, texte, seuil: seuilParDefaut, mots_fiable = 200, langueDocument = null, compact = false }) {
  const { label, probabilite_ia: p, fiable, n_mots, modeles, explication, langue } = resultat;
  const seuil = resultat.seuil ?? seuilParDefaut;   // chaque détecteur (anglais, français) a son propre seuil

  if (p === null) {
    return (
      <div className="carte resultat neutre">
        <div className="verdict">
          <span className="verdict-icone neutre"><Icone nom="alerte" taille={22} /></span>
          <div>
            <p className="verdict-titre">Texte trop court</p>
            <p className="verdict-detail">{n_mots} mots : pas assez d'indices pour que le modèle se prononce.</p>
          </div>
        </div>
      </div>
    );
  }

  const cls = classeLabel(label);
  const conf = confiance(p, seuil);
  const avertissement = avertissementResultat(resultat, langueDocument);
  const repli = estRepliDocument(resultat, langueDocument);
  const { n, total } = accord(modeles, label);

  return (
    <div className={`carte resultat ${cls}`}>
      {avertissement && (
        <p className="alerte-langue" role="alert">
          <Icone nom="alerte" taille={18} />
          <span><strong>Résultat non significatif.</strong> {avertissement}</span>
        </p>
      )}
      <div className="verdict">
        <Jauge probabilite={p} seuil={seuil} taille={compact ? 150 : 176} />
        <div className="verdict-texte">
          <span className={`verdict-etiquette ${cls}`}>
            <Icone nom={label === "IA" ? "ia" : "humain"} taille={16} />
            {label === "IA" ? "Probablement généré par IA" : "Probablement écrit par un humain"}
          </span>
          <div className="pastilles">
            <span className={`pastille conf-${conf.niveau}`}>{conf.texte}</span>
            <span className="pastille" title="Avis de chaque modèle au seuil de 50 %">
              {n}/{total} modèles d'accord
            </span>
            <span className="pastille">{n_mots} mots</span>
            {langue && (
              <span className="pastille" title={langue === "fr"
                ? "Détecteur entraîné sur des travaux universitaires de l'Université Abdou Moumouni (phase 13)"
                : "Détecteur entraîné sur des essais d'élèves en anglais (corpus DAIGT v2)"}>
                Détecteur {NOMS_LANGUES[langue]}
              </span>
            )}
          </div>
          {repli && (
            <p className="avertissement">
              <Icone nom="alerte" taille={15} />
              <span>Langue de cette section non reconnue (tableaux, chiffres, citations…) : elle a été analysée par le
                détecteur {NOMS_LANGUES[langue]}, celui de la langue du document.</span>
            </p>
          )}
          {!fiable && (
            <p className="avertissement">
              <Icone nom="alerte" taille={15} />
              <span>Texte de moins de {mots_fiable} mots : le modèle se trompe nettement plus souvent sur les textes courts.</span>
            </p>
          )}
        </div>
      </div>

      <details className="section-modeles" open={!compact}>
        <summary>Avis des 4 modèles</summary>
        <ul className="modeles">
          {Object.entries(modeles).map(([cle, pm]) => (
            <li key={cle}>
              <span className="modele-nom">{NOMS_MODELES[cle]}</span>
              <span className="barre" role="img" aria-label={`${NOMS_MODELES[cle]} : ${pourcent(pm, 1)}`}>
                <span className={`barre-valeur ${pm >= 0.5 ? "ia" : "humain"}`} style={{ width: `${Math.max(pm * 100, 1.5)}%` }} />
                <span className="barre-milieu" />
              </span>
              <span className="modele-valeur">{pourcent(pm, 1)}</span>
            </li>
          ))}
        </ul>
        <p className="note">
          La décision finale combine ces avis par <em>stacking</em> : une régression logistique apprise sur des
          données de validation, qui corrige aussi l'échelle de chaque modèle. Seuil de décision : {pourcent(seuil)}.
        </p>
      </details>

      {explication && !compact && <Explication texte={texte} explication={explication} />}
    </div>
  );
}

function Explication({ texte, explication }) {
  const [vue, setVue] = useState("texte");
  const segments = segmenter(texte, explication);
  const nSurlignes = segments.filter((s) => s.type).length;

  return (
    <section className="explication" aria-label="Explication de la décision">
      <div className="explication-entete">
        <h3>Pourquoi ce résultat ?</h3>
        <div className="bascule" role="tablist" aria-label="Vue de l'explication">
          {[["texte", "Texte surligné"], ["liste", "Expressions"]].map(([id, titre]) => (
            <button key={id} role="tab" aria-selected={vue === id} className={vue === id ? "actif" : ""}
                    onClick={() => setVue(id)}>{titre}</button>
          ))}
        </div>
      </div>
      <p className="note">
        Expressions du texte qui ont le plus pesé dans le modèle linéaire (régression logistique) :{" "}
        <mark className="ia">vers IA</mark> et <mark className="humain">vers humain</mark>.
        Les trois autres modèles ne sont pas expliqués.
      </p>

      {vue === "texte" ? (
        <div className="texte-surligne" tabIndex={0}>
          {nSurlignes === 0 && <p className="note">Aucune expression explicative à surligner dans ce texte.</p>}
          {segments.map((s, i) =>
            s.type
              ? <mark key={i} className={s.type} title={`${s.type === "ia" ? "Vers IA" : "Vers humain"} (contribution ${s.contribution.toFixed(4)})`}>{s.texte}</mark>
              : <span key={i}>{s.texte}</span>
          )}
        </div>
      ) : (
        <div className="explication-listes">
          {[["vers_ia", "ia", "Vers IA"], ["vers_humain", "humain", "Vers humain"]].map(([cle, cls, titre]) => {
            const max = Math.max(...explication[cle].map((x) => Math.abs(x.contribution)), 1e-9);
            return (
              <div key={cle}>
                <h4 className={cls}><Icone nom={cls === "ia" ? "ia" : "humain"} taille={15} /> {titre}</h4>
                <ol>
                  {explication[cle].map((x) => (
                    <li key={x.ngramme}>
                      <code className={cls}>{x.ngramme}</code>
                      <span className={`poids ${cls}`} style={{ width: `${(Math.abs(x.contribution) / max) * 100}%` }} />
                    </li>
                  ))}
                </ol>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}

/** Contenu de la colonne de résultat avant la première analyse. */
export function Guide({ regles }) {
  const seuil = regles?.seuil ?? 0.5;
  return (
    <div className="carte guide">
      <h3>Comment lire le résultat</h3>
      <ol className="etapes">
        <li><strong>Collez un texte</strong> d'au moins {regles?.mots_fiable ?? 200} mots, <strong>importez un document</strong>{" "}
          (PDF, Word, OpenDocument, RTF, texte) ou essayez un exemple. Un document long est analysé section par section.
          {regles?.modeles?.fr
            ? " La langue est reconnue automatiquement : un texte français est confié au détecteur français, entraîné sur des travaux de l'Université Abdou Moumouni, un texte anglais au détecteur anglais."
            : " Le texte doit être rédigé en anglais : c'est la langue des essais sur lesquels le modèle a été entraîné."}</li>
        <li><strong>La jauge</strong> donne la probabilité que le texte soit généré par une IA ; le trait marque le seuil de décision ({regles?.modeles?.fr
          ? `${pourcent(regles.modeles.en?.seuil ?? seuil)} en anglais, ${pourcent(regles.modeles.fr.seuil)} en français`
          : pourcent(seuil)}).</li>
        <li><strong>Les 4 modèles</strong> donnent chacun leur avis ; leur accord renforce la confiance.</li>
        <li><strong>« Pourquoi ? »</strong> surligne les expressions qui ont orienté la décision.</li>
      </ol>
      <p className="note"><Icone nom="info" taille={14} /> Un score est un indice, jamais une preuve.</p>
    </div>
  );
}

/** Pendant l'analyse : les étapes du pipeline défilent (animation indicative, pas une mesure de progression). */
const ETAPES = [
  ["Tokenisation BPE", "sous-mots appris sur le corpus"],
  ["N-grammes 3–5 + TF-IDF", "2 097 152 dimensions"],
  ["4 modèles", "Naive Bayes · Régression logistique · LightGBM · CatBoost"],
  ["Stacking", "combinaison et calibration"],
];

export function Chargement() {
  const [etape, setEtape] = useState(0);
  useEffect(() => {
    const t = setInterval(() => setEtape((e) => Math.min(e + 1, ETAPES.length - 1)), 260);
    return () => clearInterval(t);
  }, []);
  return (
    <div className="carte chargement" aria-busy="true" aria-label="Analyse en cours">
      <div className="anneau" aria-hidden="true"><span /></div>
      <ol className="pipeline-etapes">
        {ETAPES.map(([titre, detail], i) => (
          <li key={titre} className={i < etape ? "fait" : i === etape ? "encours" : ""}>
            <span className="puce-etape">{i < etape ? <Icone nom="ok" taille={12} /> : i + 1}</span>
            <span><strong>{titre}</strong><small>{detail}</small></span>
          </li>
        ))}
      </ol>
    </div>
  );
}
