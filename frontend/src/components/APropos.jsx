import { useEffect, useRef } from "react";
import Icone from "./Icone.jsx";
import { nombre, pourcent } from "../outils.js";

// Panneau « À propos du modèle » : fonctionnement, performances mesurées et limites de chaque détecteur.
export default function APropos({ ouvert, onFermer, infos }) {
  const ref = useRef(null);
  useEffect(() => {
    const d = ref.current;
    if (ouvert && !d.open) d.showModal();
    if (!ouvert && d.open) d.close();
  }, [ouvert]);

  const en = infos?.modeles?.en ?? infos;
  const fr = infos?.modeles?.fr;
  return (
    <dialog ref={ref} className="apropos" onClose={onFermer} onClick={(e) => e.target === ref.current && onFermer()}>
      <div className="apropos-contenu">
        <div className="apropos-entete">
          <h2>À propos du modèle</h2>
          <button className="icone-seule" onClick={onFermer} aria-label="Fermer"><Icone nom="fermer" /></button>
        </div>

        <h3>Fonctionnement</h3>
        <ol className="etapes">
          {fr && <li>La <strong>langue</strong> du texte est reconnue d'après ses mots-outils : un texte français est confié au détecteur français, tout autre texte au détecteur anglais.</li>}
          <li>Le texte est découpé en <strong>tokens</strong> par un segmenteur BPE (<em>tokenizer</em>) appris sur le corpus de chaque langue.</li>
          <li>Il est représenté par ses <strong>suites de 3 à 5 tokens</strong>, pondérées par TF-IDF.</li>
          <li><strong>Quatre modèles</strong> (Naive Bayes, régression logistique, LightGBM, CatBoost) estiment chacun la probabilité IA.</li>
          <li>Une <strong>régression logistique (stacking)</strong> combine leurs avis ; au-delà du seuil du détecteur, le texte est classé IA.</li>
        </ol>

        <h3>Performances mesurées</h3>
        <Performances titre="Détecteur anglais" corpus="Essais d'élèves, corpus DAIGT v2" modele={en} />
        {fr && <Performances titre="Détecteur français" corpus={`Travaux de l'Université Abdou Moumouni${fr.corpus ? ` (${fr.corpus.replace(/^UAM, /, "")})` : ""}`} modele={fr} />}

        <h3>Limites à connaître</h3>
        <ul className="limites">
          <li>Le détecteur anglais a été entraîné sur des <strong>essais d'élèves</strong> (15 sujets) : rien ne garantit ses performances sur d'autres genres.</li>
          {fr
            ? <li>Le détecteur français a été entraîné sur des <strong>mémoires et thèses de l'UAM</strong> (médecine surtout), réécrits par deux IA (Claude, Llama) : ses performances sur d'autres IA ou d'autres disciplines restent à mesurer.</li>
            : <li>Seul le <strong>détecteur anglais</strong> est chargé : le verdict sur un texte d'une autre langue n'est pas significatif.</li>}
          <li><strong>Générateurs inconnus</strong> : lorsque Llama est absent de l'entraînement, seuls 70 % de ses textes sont détectés (détecteur anglais).</li>
          <li><strong>Textes courts</strong> : sous {en?.mots_fiable ?? 200} mots, les erreurs augmentent nettement (10 % d'humains classés IA à 100 mots).</li>
          <li><strong>Textes mélangés</strong> : un texte écrit à moitié par une IA n'est détecté que 7 fois sur 10.</li>
          <li>Une <strong>paraphrase par une autre IA</strong> n'a pas été testée et peut tromper le détecteur.</li>
        </ul>
        <p className="encadre">
          <Icone nom="info" taille={16} />
          <span>Un score est un <strong>indice</strong>, jamais une preuve : il ne doit pas suffire
          à accuser quelqu'un. Aucun texte analysé n'est conservé.</span>
        </p>
      </div>
    </dialog>
  );
}

function Performances({ titre, corpus, modele }) {
  const t = modele?.performances_test;
  if (!t) return null;
  return (
    <div className="performances">
      <p className="performances-titre"><strong>{titre}</strong> <span>· {corpus} · seuil {pourcent(modele.seuil)}</span></p>
      <div className="resume-lot">
        <div className="chiffre"><strong>{nombre(t.n)}</strong><span>textes de test</span></div>
        <div className="chiffre"><strong>{t.roc_auc.toFixed(4).replace(".", ",")}</strong><span>ROC-AUC</span></div>
        <div className="chiffre"><strong>{t.f1.toFixed(3).replace(".", ",")}</strong><span>F1</span></div>
        {t.fp != null && <div className="chiffre"><strong>{t.fp}</strong><span>humains classés IA</span></div>}
        {t.fn != null && <div className="chiffre"><strong>{t.fn}</strong><span>textes IA manqués</span></div>}
      </div>
    </div>
  );
}
